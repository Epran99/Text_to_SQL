"""
Group B SFT on SynSQL-Think-916k (sampled 200K subset).

Mirrors the recipe from SLM-SQL (Sheng & Xu, arXiv 2507.22478):
    1. SFT on SynSQL-Think-916K  <-- this script (Stage 1 of SLM-SQL = our Stage 2)
    2. GRPO on BIRD train         <-- run_grpo_sql.py (already exists for phi3/qwen3)
    3. CSC inference using released CscSQL-Merge-Qwen2.5-Coder-3B-Instruct

Differences vs the paper:
  * 200K random subset of the 916K (Option B in our scoping) to fit the L4 cluster's
    12h walltime per submission. Ablations in the paper suggest log-scaling, so 200K
    captures roughly 75-80% of the full-916K lift on BIRD dev.
  * 2 epochs (paper used more; rapidly diminishing returns past this).
  * Same QLoRA r=32 / alpha=64 / all-linear setup as the existing BIRD SFT pipeline,
    for direct comparability against bird-lora-{id} adapters.

Adapters output to src/models/synsql-lora-{id}/  (NOT bird-lora-, to preserve the
existing artifacts side-by-side for ablation).

The HF datasets viewer for cycloneboy/SynsQL-Think-916k is currently broken, so
we accept several plausible field-name conventions (chat messages / prompt+completion
/ instruction+output / db_id+question+sql+cot) and log the actual columns on first
load for verification.

Usage:
    python scripts/run_synsql_sft.py --single phi3
    python scripts/run_synsql_sft.py --only tinyllama,gemma,phi3
    python scripts/run_synsql_sft.py                  # all six sequentially
"""

from __future__ import annotations

import argparse
import gc
import sys
from pathlib import Path

import torch
from datasets import Dataset, load_dataset  # noqa: F401  (load_dataset retained for future flexibility)
from loguru import logger
from peft import LoraConfig, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import SFTConfig, SFTTrainer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


# Group B: the 6 instruct SLMs from the project. Base models live in
# run_instruction_tuning.py; LLMs (mistral, llama, qwencoder7) are evaluated
# separately. Gemma's max_length bumped to 4096 vs the BIRD pipeline's 2048
# because SynSQL prompts are noticeably longer (embedded schema + CoT trace).
MODELS = [
    # Group B: instruct SLMs trained from raw HF base (no Stage 1).
    {"id": "tinyllama", "hf_id": "TinyLlama/TinyLlama-1.1B-Chat-v1.0", "batch_size": 2, "max_length": 4096},
    {"id": "qwen15",    "hf_id": "Qwen/Qwen2.5-1.5B-Instruct",          "batch_size": 2, "max_length": 4096},
    {"id": "smollm2",   "hf_id": "HuggingFaceTB/SmolLM2-1.7B-Instruct", "batch_size": 2, "max_length": 4096},
    {"id": "gemma",     "hf_id": "google/gemma-2b-it",                  "batch_size": 1, "max_length": 4096},
    {"id": "qwen3",     "hf_id": "Qwen/Qwen2.5-3B-Instruct",            "batch_size": 1, "max_length": 4096},
    {"id": "phi3",      "hf_id": "microsoft/phi-3-mini-4k-instruct",    "batch_size": 1, "max_length": 4096},
    # Group A: base models, used only in --start_from_adapter mode (chains off
    # Stage 1 instruct-lora-{id}/). 2048 ctx cap will truncate ~10-15% of long
    # SynSQL examples; completion-only loss still trains on the visible portion.
    {"id": "gptneo",    "hf_id": "EleutherAI/gpt-neo-1.3B",             "batch_size": 1, "max_length": 2048},
    {"id": "phi15",     "hf_id": "microsoft/phi-1_5",                   "batch_size": 1, "max_length": 2048},
    {"id": "pythia",    "hf_id": "EleutherAI/pythia-2.8b",              "batch_size": 1, "max_length": 2048},
]

RESPONSE_MARKER = "\n### Response:\n"


# ---------------------------------------------------------------------------
# Dataset normalization
# ---------------------------------------------------------------------------

def _coerce_example(ex: dict) -> tuple[str, str]:
    """Normalize an arbitrary row into (prompt, completion). Tolerant of several
    possible field conventions in case the dataset's exact layout differs from
    what we expect."""

    # SynSQL-Think-916k / SynSQL-2.5M format: pre-formatted prompt + response.
    # The output_seq already starts with "<think> ... </think>" followed by the
    # SQL answer, so we don't wrap or reformat anything -- just hand both
    # strings through verbatim. Verified on this dataset 2026-05-13.
    if "input_seq" in ex and "output_seq" in ex:
        return str(ex["input_seq"]).strip(), str(ex["output_seq"]).strip()

    # Chat-style (very common for instruction-tuning datasets)
    if "messages" in ex and isinstance(ex["messages"], list):
        sys_user_parts, assistant = [], None
        for m in ex["messages"]:
            role = m.get("role", "")
            content = (m.get("content") or "").strip()
            if role in ("system", "user") and content:
                sys_user_parts.append(content)
            elif role == "assistant" and assistant is None:
                assistant = content
        return "\n\n".join(sys_user_parts), (assistant or "")

    # Direct prompt/completion
    if "prompt" in ex and ("completion" in ex or "response" in ex):
        return (str(ex["prompt"]).strip(),
                str(ex.get("completion") or ex.get("response")).strip())

    # Alpaca-style
    if "instruction" in ex and ("output" in ex or "response" in ex):
        prompt = str(ex["instruction"]).strip()
        inp = ex.get("input") or ex.get("context")
        if inp:
            prompt = prompt + "\n\n" + str(inp).strip()
        completion = str(ex.get("output") or ex.get("response")).strip()
        return prompt, completion

    # Custom SQL fields: build a paper-style prompt with <think>/<answer> response.
    if "question" in ex:
        db_id = ex.get("db_id") or ex.get("database_id") or ""
        schema = ex.get("schema") or ex.get("ddl") or ex.get("create_table") or ex.get("tables") or ""
        evidence = ex.get("evidence") or ex.get("hint") or ""
        question = str(ex["question"]).strip()
        sql = ex.get("sql") or ex.get("query") or ex.get("gold_sql") or ex.get("answer") or ex.get("output") or ""
        cot = ex.get("cot") or ex.get("chain_of_thought") or ex.get("reasoning") or ex.get("thinking") or ex.get("think") or ""

        lines = ["You are a SQL expert."]
        if schema:
            lines.append(
                f" Given the database '{db_id}' and schema:" if db_id
                else " Given the schema:"
            )
            lines.append(str(schema).strip())
        if evidence:
            lines.append(f"Evidence: {str(evidence).strip()}")
        lines.append("")
        lines.append(f"Question: {question}")
        prompt = "\n".join(lines)

        completion_parts = []
        if cot:
            completion_parts.append(f"<think>\n{str(cot).strip()}\n</think>")
        completion_parts.append(f"<answer>\n{str(sql).strip()}\n</answer>")
        completion = "\n".join(completion_parts)
        return prompt, completion

    raise ValueError(f"Unrecognized example structure: keys={list(ex.keys())[:10]}")


def build_dataset(repo_id: str, data_file: str, subset_size: int,
                  eval_frac: float, seed: int):
    """Load the SynSQL-Think dataset, reservoir-sample a subset, emit 'text' rows.

    Three issues to dodge with this dataset:
      1. The repo's dataset_infos.json is malformed (also breaks the HF viewer)
         -> we use hf_hub_download to bypass repo-level metadata parsing.
      2. The file is 6.5 GB packaged as a single JSON array. pyarrow's JSON
         reader has an int32 block_size limit (~2.1 GB) so load_dataset("json",
         ...) overflows with `value too large to convert to int32_t`.
      3. Loading the whole file into Python with stdlib json.load() would peak
         at ~15 GB RAM, tight inside the 24 G SLURM allocation.

    Solution: stream the file with ijson and reservoir-sample target_n rows in
    a single pass. Peak RAM ~= target_n * avg_row_size ~= 1.5 GB for 200 K rows.

    Both JSON-array and JSONL inputs are supported (detected by first non-ws byte).
    """
    import json as stdjson
    import random as _random
    from huggingface_hub import hf_hub_download

    logger.info(f"Resolving {repo_id}::{data_file} via hf_hub_download (~6.5 GB on first call)...")
    local_path = hf_hub_download(
        repo_id=repo_id,
        filename=data_file,
        repo_type="dataset",
    )
    logger.info(f"Local path: {local_path}")

    # Detect array vs JSONL by peeking at first non-whitespace byte.
    with open(local_path, "rb") as f:
        head = f.read(2048)
    stripped = head.lstrip()
    is_array = stripped.startswith(b"[")
    fmt = "JSON array" if is_array else "JSONL"
    logger.info(f"Detected {fmt} format. Streaming with reservoir sampling.")

    if is_array:
        try:
            import ijson  # type: ignore
        except ImportError as e:
            raise RuntimeError(
                "ijson is required to stream a JSON-array file safely. "
                "Run `pip install ijson` in the venv. "
                "The job scripts now pip-install it on each submission as a guard."
            ) from e

    target_n = subset_size if subset_size > 0 else 10**9
    reservoir: list[dict] = []
    n_seen = 0
    first_logged = False
    rng = _random.Random(seed)

    def _consume(ex: dict):
        nonlocal n_seen, first_logged
        if not first_logged:
            logger.info(f"Columns: {list(ex.keys())}")
            for k, v in ex.items():
                sample = str(v).replace("\n", " ")
                sample = sample[:200] + ("..." if len(str(v)) > 200 else "")
                logger.info(f"  {k}: {sample}")
            first_logged = True

        n_seen += 1
        if len(reservoir) < target_n:
            reservoir.append(ex)
        else:
            # Algorithm R reservoir sampling: each new item replaces a random
            # reservoir slot with probability target_n / n_seen.
            j = rng.randrange(n_seen)
            if j < target_n:
                reservoir[j] = ex

    if is_array:
        with open(local_path, "rb") as f:
            for ex in ijson.items(f, "item"):
                _consume(ex)
                if n_seen % 100_000 == 0:
                    logger.info(f"  scanned {n_seen:,} rows...")
    else:
        with open(local_path, "r") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                _consume(stdjson.loads(line))
                if n_seen % 100_000 == 0:
                    logger.info(f"  scanned {n_seen:,} rows...")

    logger.info(f"Reservoir-sampled {len(reservoir):,} from {n_seen:,} total (seed={seed})")

    # Train/eval split out of the reservoir.
    rng.shuffle(reservoir)
    n_eval = max(500, int(len(reservoir) * eval_frac))
    eval_rows = reservoir[:n_eval]
    train_rows = reservoir[n_eval:]
    del reservoir

    train_ds = Dataset.from_list(train_rows)
    eval_ds = Dataset.from_list(eval_rows)
    del train_rows, eval_rows

    def _to_text(ex):
        prompt, completion = _coerce_example(ex)
        return {"text": prompt + RESPONSE_MARKER + completion}

    train_ds = train_ds.map(_to_text, remove_columns=train_ds.column_names,
                             desc="Formatting train")
    eval_ds = eval_ds.map(_to_text, remove_columns=eval_ds.column_names,
                           desc="Formatting eval")

    logger.info(f"Built train={len(train_ds)}  eval={len(eval_ds)}")
    # Sanity check: log the first formatted training row.
    logger.info("Example formatted training row:")
    logger.info(train_ds[0]["text"][:1000] + (" ..." if len(train_ds[0]["text"]) > 1000 else ""))

    return train_ds, eval_ds


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def fine_tune_one(model_cfg: dict, train_ds, eval_ds, args):
    model_id = model_cfg["hf_id"]
    output_dir = f"{args.output_root}/synsql-lora-{model_cfg['id']}{args.output_suffix}"
    logger.info(f"=== SynSQL SFT: {model_id} -> {output_dir} ===")

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    model = AutoModelForCausalLM.from_pretrained(
        model_id, quantization_config=bnb_config, device_map="auto",
    )
    model = prepare_model_for_kbit_training(model)

    # Two model-construction modes (mirrors run_finetuning_all.py):
    #   (1) Fresh start: create a new LoraConfig, SFTTrainer wraps internally.
    #   (2) Chain mode: load an existing adapter (e.g. Stage 1 instruct-lora-{id}/)
    #       as TRAINABLE, pass peft_config=None so SFTTrainer doesn't re-wrap.
    start_adapter = getattr(args, "start_from_adapter", None)
    if start_adapter:
        if not Path(start_adapter).exists():
            raise FileNotFoundError(
                f"--start_from_adapter path not found: {start_adapter}"
            )
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, start_adapter, is_trainable=True)
        peft_config = None
        logger.info(
            f"Chain mode: loaded existing adapter from {start_adapter} as trainable. "
            f"LoRA rank/alpha inherited from the adapter's saved config "
            f"(--lora_r {args.lora_r} is ignored in this mode)."
        )
    else:
        peft_config = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_r * 2,
            lora_dropout=0.05,
            target_modules="all-linear",
            bias="none",
            task_type="CAUSAL_LM",
        )

    effective_max_len = min(args.max_length, model_cfg.get("max_length", args.max_length))

    # Step-level saves (every 500 steps) so walltime kills are recoverable.
    # Eval at epoch boundaries only -- on SynSQL the prompts are long (max
    # 4096) so eval is too expensive to do frequently. We drop
    # load_best_model_at_end and just take the final checkpoint; overfitting
    # in 2 epochs on 200K examples is unlikely with QLoRA r=32.
    sft_args = SFTConfig(
        output_dir=output_dir,
        per_device_train_batch_size=model_cfg["batch_size"],
        per_device_eval_batch_size=model_cfg["batch_size"],
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        max_grad_norm=1.0,
        logging_steps=20,
        num_train_epochs=args.epochs,
        save_strategy="steps",
        save_steps=args.save_steps,
        eval_strategy="epoch",
        save_total_limit=4,
        bf16=True,
        fp16=False,
        optim="paged_adamw_8bit",
        report_to="none",
        dataset_text_field="text",
        max_length=effective_max_len,
        completion_only_loss=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        seed=args.seed,
    )

    trainer = SFTTrainer(
        model=model,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        args=sft_args,
        peft_config=peft_config,
        processing_class=tokenizer,
    )

    resume_arg = False
    if getattr(args, "resume", False):
        ckpts = sorted(
            Path(output_dir).glob("checkpoint-*"),
            key=lambda p: int(p.name.split("-")[-1]) if p.name.split("-")[-1].isdigit() else -1,
        )
        if ckpts:
            resume_arg = str(ckpts[-1])
            logger.info(f"Resuming from checkpoint: {resume_arg}")
        else:
            logger.warning(f"--resume set but no checkpoint found under {output_dir}; starting fresh.")

    trainer.train(resume_from_checkpoint=resume_arg)
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)
    logger.info(f"Saved SynSQL SFT adapter to {output_dir}")

    del trainer, model, tokenizer
    gc.collect()
    torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# CLI / dispatch
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset_repo", default="cycloneboy/SynsQL-Think-916k")
    p.add_argument("--data_file", default="train_synsql_think.json",
                   help="Specific JSON file inside the repo to load. The repo also "
                        "ships train_bird_think.json and train_spider_think.json which "
                        "we deliberately ignore here.")
    p.add_argument("--subset_size", type=int, default=200_000,
                   help="Sample size from the 916K full set (Option B = 200K). "
                        "Set to 0 to use the entire 916K (Option A).")
    p.add_argument("--eval_frac", type=float, default=0.005,
                   help="Held-out eval slice from the sampled subset.")
    p.add_argument("--output_root", default="src/models")
    p.add_argument("--grad_accum", type=int, default=8)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--lr", type=float, default=1e-4,
                   help="Match the existing BIRD SFT lr for comparability.")
    p.add_argument("--max_length", type=int, default=4096)
    p.add_argument("--lora_r", type=int, default=32,
                   help="Match the existing BIRD SFT rank for comparability.")
    p.add_argument("--save_steps", type=int, default=500,
                   help="Checkpoint every N steps so walltime kills lose at most one save interval.")
    p.add_argument("--eval_steps", type=int, default=2500,
                   help="Kept for CLI compatibility; eval_strategy is 'epoch' so this is unused.")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--only", default=None,
                   help="Comma-separated model ids (default: all six).")
    p.add_argument("--single", default=None,
                   help="Internal: train exactly one model id in this process.")
    p.add_argument("--resume", action="store_true",
                   help="Resume from latest checkpoint in output_dir, if any.")
    p.add_argument("--start_from_adapter", type=str, default=None,
                   help="Path to an existing LoRA adapter to load as the TRAINABLE "
                        "starting point (e.g. src/models/instruct-lora-gptneo/ for "
                        "Group A's Stage 1 -> Stage 2 SynSQL chain). LoRA rank/alpha "
                        "are inherited from the saved adapter (--lora_r ignored).")
    p.add_argument("--output_suffix", type=str, default="",
                   help="Suffix appended to synsql-lora-{id}{suffix} output dir. "
                        "Use '-from-instruct' for the Group A chain track.")
    return p.parse_args()


def main():
    args = parse_args()

    if args.single:
        cfg = next((m for m in MODELS if m["id"] == args.single), None)
        if cfg is None:
            raise SystemExit(f"Unknown model id: {args.single}")
        train_ds, eval_ds = build_dataset(
            args.dataset_repo, args.data_file, args.subset_size,
            args.eval_frac, args.seed,
        )
        fine_tune_one(cfg, train_ds, eval_ds, args)
        logger.info(f"[single] Done: {args.single}")
        return

    # Subprocess dispatcher: a CUDA assert / ECC fault in one model cannot
    # poison the next. Mirrors run_finetuning_all.py.
    import subprocess

    selected = MODELS
    if args.only:
        ids = {m.strip() for m in args.only.split(",")}
        selected = [m for m in MODELS if m["id"] in ids]

    base_cmd = [
        sys.executable, __file__,
        "--dataset_repo", args.dataset_repo,
        "--data_file", args.data_file,
        "--subset_size", str(args.subset_size),
        "--eval_frac", str(args.eval_frac),
        "--output_root", args.output_root,
        "--grad_accum", str(args.grad_accum),
        "--epochs", str(args.epochs),
        "--lr", str(args.lr),
        "--max_length", str(args.max_length),
        "--lora_r", str(args.lora_r),
        "--save_steps", str(args.save_steps),
        "--eval_steps", str(args.eval_steps),
        "--seed", str(args.seed),
        f"--output_suffix={args.output_suffix}",
    ]
    if args.resume:
        base_cmd.append("--resume")
    if args.start_from_adapter:
        base_cmd.extend(["--start_from_adapter", args.start_from_adapter])

    for cfg in selected:
        logger.info(f"=== Spawning subprocess for {cfg['id']} ===")
        rc = subprocess.call(base_cmd + ["--single", cfg["id"]])
        if rc != 0:
            logger.error(f"Subprocess for {cfg['id']} exited rc={rc}; continuing.")

    logger.info("All SynSQL SFT runs complete!")


if __name__ == "__main__":
    main()
