"""
GRPO (Group Relative Policy Optimization) training with SQL execution reward.

Loads a SFT-trained LoRA adapter (e.g. bird-lora-phi3-v2) as the policy
starting point, samples K rollouts per prompt, executes each candidate SQL
against the BIRD training database, and updates the adapter to maximize
expected execution reward.

Usage:
    python scripts/run_grpo_sql.py \
        --model phi3 \
        --sft_adapter src/models/bird-lora-phi3-v2 \
        --output_suffix=-rl \
        --max_examples 1500 \
        --num_generations 4 \
        --num_train_epochs 1
"""

from __future__ import annotations

import argparse
import gc
import inspect
import json
import sqlite3
import sys
from pathlib import Path
from typing import Any

import torch
from datasets import Dataset
from loguru import logger
from peft import LoraConfig, PeftModel, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import GRPOConfig, GRPOTrainer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.schema_linker import (
    build_compact_schema,
    extract_referenced_tables,
    list_db_tables,
    load_column_descriptions,
)
from src.training.sql_reward import sql_execution_reward


# Mirror the SFT model registry. Each model's max_length must respect its
# positional embedding cap (Pythia/Phi-1.5/GPT-Neo cap at 2048).
MODELS = {
    "phi3":      {"hf_id": "microsoft/phi-3-mini-4k-instruct",   "max_length": 4096},
    "qwen3":     {"hf_id": "Qwen/Qwen2.5-3B-Instruct",            "max_length": 4096},
    # Group A base models — used by the "-from-instruct-rl" track (Stage 3 of
    # the Stage 1 -> Stage 2 -> Stage 3 chain). max_length=2048 is the hard cap
    # of their positional embeddings.
    "gptneo":    {"hf_id": "EleutherAI/gpt-neo-1.3B",             "max_length": 2048},
    "phi15":     {"hf_id": "microsoft/phi-1_5",                   "max_length": 2048},
    "pythia":    {"hf_id": "EleutherAI/pythia-2.8b",              "max_length": 2048},
    # Group B remaining models — used by the SynSQL-GRPO track (Stage 3 of the
    # SLM-SQL pipeline: SynSQL-SFT -> GRPO).
    "tinyllama": {"hf_id": "TinyLlama/TinyLlama-1.1B-Chat-v1.0",  "max_length": 2048},
    "qwen15":    {"hf_id": "Qwen/Qwen2.5-1.5B-Instruct",           "max_length": 4096},
    "smollm2":   {"hf_id": "HuggingFaceTB/SmolLM2-1.7B-Instruct",  "max_length": 4096},
    "gemma":     {"hf_id": "google/gemma-2b-it",                   "max_length": 4096},
}

# Two prompt formats supported, switched via --prompt_format:
#   bird:   matches the existing BIRD-SFT pipeline ("You are a SQL expert...SQL:\n")
#   synsql: matches the SynSQL-Think-916k training format ("Task Overview...### Response:\n")
RESPONSE_MARKER = "\nSQL:\n"


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, choices=list(MODELS.keys()))
    p.add_argument("--sft_adapter", required=True,
                   help="Path to the SFT LoRA adapter to start RL from.")
    p.add_argument("--dataset_path", default="data/raw/bird/train/train.json")
    p.add_argument("--db_root",      default="data/raw/bird/train/train_databases")
    p.add_argument("--output_root",  default="src/models")
    p.add_argument("--output_prefix", default="bird-lora-",
                   help="Prefix for the output adapter directory. Use "
                        "'synsql-lora-' for the SLM-SQL Stage 3 track on top of "
                        "SynSQL-SFT'd adapters.")
    p.add_argument("--output_suffix", default="-rl",
                   help="Appended to {output_prefix}{id}{suffix}.")
    p.add_argument("--prompt_format", default="bird", choices=["bird", "synsql"],
                   help="Prompt template to use during RL rollouts. Must match "
                        "the format the SFT adapter was trained on, otherwise "
                        "the model generates out-of-distribution.")
    p.add_argument("--max_examples", type=int, default=1500,
                   help="Cap on training examples (RL is slow; subset is fine).")
    p.add_argument("--num_generations", type=int, default=4,
                   help="K rollouts per prompt for GRPO advantage estimation.")
    p.add_argument("--num_train_epochs", type=int, default=1)
    p.add_argument("--learning_rate", type=float, default=5e-6,
                   help="RL LR is much smaller than SFT (avoid policy collapse).")
    p.add_argument("--per_device_train_batch_size", type=int, default=1)
    p.add_argument("--gradient_accumulation_steps", type=int, default=8)
    p.add_argument("--temperature", type=float, default=0.9)
    p.add_argument("--beta", type=float, default=0.04,
                   help="KL penalty against reference (SFT) policy.")
    p.add_argument("--max_prompt_length", type=int, default=None,
                   help="Token budget for the rollout prompt. Default: 512 (bird) "
                        "/ 1024 (synsql). Truncating the schema starves the reward.")
    p.add_argument("--max_completion_length", type=int, default=None,
                   help="Token budget per rollout completion. Default: 256 (bird) "
                        "/ 768 (synsql). For synsql this MUST be large enough for "
                        "<think>...</think><answer>SQL</answer> to reach <answer>, "
                        "otherwise extract_sql() finds no SQL and reward -> ~0.")
    p.add_argument("--save_steps", type=int, default=100)
    p.add_argument("--logging_steps", type=int, default=5)
    p.add_argument("--reward_timeout_s", type=float, default=5.0)
    p.add_argument("--resume", action="store_true",
                   help="Resume from the latest checkpoint-*/ in output_dir if one "
                        "exists (else start fresh). Lets a long GRPO run span "
                        "several 12h SLURM segments: just re-sbatch the same job. "
                        "Mirrors the --resume flag in run_synsql_sft.py.")
    return p.parse_args()


def _build_prompt(db_id: str, schema: str, evidence: str, question: str,
                  prompt_format: str) -> str:
    """Construct an RL prompt in either the BIRD-SFT or SynSQL training format."""
    if prompt_format == "synsql":
        # Imported lazily so the BIRD-only path doesn't need src.prompts on path.
        from src.prompts.templates import PromptBuilder
        return PromptBuilder.SYNSQL_ZERO_SHOT_TEMPLATE.format(
            schema=schema, question=question,
        )
    # Default BIRD-SFT format
    return (
        f"You are a SQL expert. Given the database '{db_id}' and evidence/schema:\n"
        f"{schema}\n"
        f"{('Evidence: ' + evidence) if evidence else ''}\n\n"
        f"Write a SQL query to answer this question: {question}"
        f"{RESPONSE_MARKER}"
    )


def build_rl_dataset(
    dataset_path: str,
    db_root: str,
    max_examples: int,
    prompt_format: str = "bird",
    tokenizer: Any = None,
    max_prompt_tokens: int | None = None,
) -> Dataset:
    """Build prompts identically to SFT, but ALSO carry gold_sql + db_path
    fields needed by the execution reward.

    If `tokenizer` and `max_prompt_tokens` are given, prompts whose tokenized
    length exceeds the budget are dropped. This is the version-proof guard for
    the positional cap: TRL 1.2.0 removed GRPOConfig.max_prompt_length, so the
    only reliable way to keep prompt+completion under the model's 2048/4096 cap
    is to filter the prompts here. (Schema linking already trims to referenced
    tables, so only a long tail of huge-schema examples gets dropped.)
    """
    with open(dataset_path, "r") as f:
        examples = json.load(f)
    logger.info(f"Loaded {len(examples)} raw BIRD train examples")

    tables_cache: dict[str, list[str]] = {}
    desc_cache: dict[str, dict[str, dict[str, str]]] = {}

    rows = []
    skipped = 0
    too_long = 0
    for ex in examples:
        db_id = ex.get("db_id", "")
        gold = ex.get("SQL", ex.get("query", "")).strip()
        question = ex.get("question", "").strip()
        evidence = ex.get("evidence", "").strip()
        if not gold or not question or not db_id:
            skipped += 1
            continue

        db_dir = Path(db_root) / db_id
        db_path = db_dir / f"{db_id}.sqlite"
        if not db_path.exists():
            skipped += 1
            continue

        if db_id not in tables_cache:
            tables_cache[db_id] = list_db_tables(str(db_path))
            desc_cache[db_id] = load_column_descriptions(str(db_dir))
        all_tables = tables_cache[db_id]
        descriptions = desc_cache[db_id]

        keep = extract_referenced_tables(gold, all_tables)
        schema = build_compact_schema(
            str(db_path), keep_tables=keep, descriptions=descriptions
        )
        if not schema:
            skipped += 1
            continue

        prompt = _build_prompt(db_id, schema, evidence, question, prompt_format)
        if tokenizer is not None and max_prompt_tokens is not None:
            n_tok = len(tokenizer(prompt, add_special_tokens=True).input_ids)
            if n_tok > max_prompt_tokens:
                too_long += 1
                skipped += 1
                continue
        rows.append({
            "prompt": prompt,
            "gold_sql": gold,
            "db_path": str(db_path),
        })
        if len(rows) >= max_examples:
            break

    logger.info(
        f"Built {len(rows)} RL training rows (skipped={skipped}, of which "
        f"prompt>{max_prompt_tokens}tok={too_long})"
    )
    return Dataset.from_list(rows)


def make_reward_fn(timeout_s: float):
    """Closure compatible with TRL GRPOTrainer's reward_funcs signature.

    GRPOTrainer calls reward_func(prompts, completions, **kwargs) where
    `kwargs` contains every extra column from the dataset (gold_sql, db_path).
    """
    def reward_fn(prompts, completions, **kwargs):
        gold_sqls = kwargs.get("gold_sql", [""] * len(completions))
        db_paths = kwargs.get("db_path", [""] * len(completions))
        rewards = [
            sql_execution_reward(c, g, d, timeout_s=timeout_s)
            for c, g, d in zip(completions, gold_sqls, db_paths)
        ]
        return rewards
    return reward_fn


def main():
    args = parse_args()
    cfg = MODELS[args.model]
    output_dir = f"{args.output_root}/{args.output_prefix}{args.model}{args.output_suffix}"
    logger.info(f"=== GRPO {cfg['hf_id']} -> {output_dir} "
                f"(prompt_format={args.prompt_format}) ===")
    logger.info(f"Starting from SFT adapter: {args.sft_adapter}")
    # Require adapter_config.json, not just the dir: the SFT output dir exists
    # (full of checkpoint-*/ subdirs) well before training finishes, and the
    # root adapter_config.json only lands on the final save. Checking just the
    # dir lets a premature submit slip past here and crash cryptically inside
    # PeftModel.from_pretrained. Fail loudly with an actionable message instead.
    adapter_cfg = Path(args.sft_adapter) / "adapter_config.json"
    if not adapter_cfg.exists():
        raise FileNotFoundError(
            f"adapter_config.json not found at {adapter_cfg} -- the SFT adapter "
            f"is missing or training hasn't finished yet (only checkpoint-*/ "
            f"subdirs exist until the final save). Wait for the SFT job to "
            f"complete before launching GRPO."
        )

    # 4-bit base + LoRA on top of SFT adapter (continue training same params).
    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(args.sft_adapter)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        cfg["hf_id"], quantization_config=bnb, device_map="auto",
    )
    model = prepare_model_for_kbit_training(model)
    model = PeftModel.from_pretrained(model, args.sft_adapter, is_trainable=True)
    logger.info("Loaded base + SFT LoRA, set adapter as trainable.")

    # Generation-length budget. The synsql format emits
    # "<think>...</think><answer>SQL</answer>", which needs far more room than a
    # raw-SQL bird completion. TRL's default completion (256) cuts the synsql
    # rollout off before <answer>, so extract_sql() finds no SQL and the reward
    # collapses to ~0 (no learning signal). Use format-aware defaults and clamp
    # so prompt+completion fit the base model's positional cap.
    #
    # NOTE: TRL 1.2.0 removed GRPOConfig.max_prompt_length, so we CANNOT rely on
    # the trainer to truncate the prompt -- an over-long prompt + completion will
    # blow past the 2048/4096 cap (observed 2052 > 2048 on phi-1.5, which slows
    # and corrupts generation). We therefore enforce max_prompt_length as a hard
    # filter in build_rl_dataset (drop prompts over budget) so the constraint
    # holds regardless of TRL version.
    max_prompt_length = args.max_prompt_length
    max_completion_length = args.max_completion_length
    if max_prompt_length is None:
        max_prompt_length = 1024 if args.prompt_format == "synsql" else 512
    if max_completion_length is None:
        max_completion_length = 768 if args.prompt_format == "synsql" else 256
    if max_prompt_length + max_completion_length > cfg["max_length"]:
        max_completion_length = max(256, cfg["max_length"] - max_prompt_length)
        logger.warning(
            f"prompt+completion exceeded ctx cap {cfg['max_length']}; shrank "
            f"max_completion_length to {max_completion_length}"
        )
    logger.info(
        f"Generation budget: max_prompt_length={max_prompt_length} (enforced as "
        f"a dataset filter), max_completion_length={max_completion_length}"
    )

    dataset = build_rl_dataset(
        args.dataset_path, args.db_root, args.max_examples,
        prompt_format=args.prompt_format,
        tokenizer=tokenizer, max_prompt_tokens=max_prompt_length,
    )

    grpo_kwargs = dict(
        output_dir=output_dir,
        num_generations=args.num_generations,
        max_prompt_length=max_prompt_length,
        max_completion_length=max_completion_length,
        per_device_train_batch_size=args.per_device_train_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        num_train_epochs=args.num_train_epochs,
        temperature=args.temperature,
        beta=args.beta,
        logging_steps=args.logging_steps,
        save_steps=args.save_steps,
        save_total_limit=2,
        bf16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        report_to="none",
        remove_unused_columns=False,  # keep gold_sql / db_path for reward fn
    )
    # TRL renamed/moved several GRPOConfig generation params across versions.
    # Pass only what THIS installed version accepts so the script is resilient to
    # version drift. Dropping `max_prompt_length` is EXPECTED on TRL >= 1.2.0
    # (it was removed) and harmless here, because prompt length is already
    # enforced by the build_rl_dataset filter above. Only a dropped
    # `max_completion_length` is dangerous -- that would silently revert to the
    # TRL default (256) and re-break the synsql track -- so flag that loudly.
    _accepted = set(inspect.signature(GRPOConfig.__init__).parameters)
    _dropped = sorted(k for k in grpo_kwargs if k not in _accepted)
    if _dropped:
        import trl as _trl
        logger.info(
            f"GRPOConfig (trl {getattr(_trl, '__version__', '?')}) does not "
            f"accept {_dropped}; dropping (prompt length is enforced via the "
            f"dataset filter, so dropping max_prompt_length is expected)."
        )
        if "max_completion_length" in _dropped:
            logger.warning(
                "max_completion_length was DROPPED -- generation reverts to the "
                "TRL default (256) and the synsql rollout will truncate before "
                "<answer>. The completion budget is NOT enforced for this TRL "
                "version; the generation-length param needs to be remapped."
            )
        for k in _dropped:
            grpo_kwargs.pop(k)
    grpo_cfg = GRPOConfig(**grpo_kwargs)

    trainer = GRPOTrainer(
        model=model,
        args=grpo_cfg,
        train_dataset=dataset,
        reward_funcs=make_reward_fn(args.reward_timeout_s),
        processing_class=tokenizer,
    )

    # Resume chaining: if --resume and a checkpoint exists, continue from the
    # latest one; otherwise start fresh. This lets a full 1500-example run span
    # several 12h SLURM segments -- just re-sbatch the same job and each fresh
    # run picks up where the last was killed. (Same pattern as run_synsql_sft.py.)
    resume_arg: bool | str = False
    if args.resume:
        ckpts = sorted(
            Path(output_dir).glob("checkpoint-*"),
            key=lambda p: int(p.name.split("-")[-1]) if p.name.split("-")[-1].isdigit() else -1,
        )
        if ckpts:
            resume_arg = str(ckpts[-1])
            logger.info(f"Resuming from checkpoint: {resume_arg}")
        else:
            logger.warning(
                f"--resume set but no checkpoint found under {output_dir}; "
                f"starting fresh."
            )

    trainer.train(resume_from_checkpoint=resume_arg)
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)
    logger.info(f"Saved RL-tuned adapter to {output_dir}")

    del trainer, model, tokenizer
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
