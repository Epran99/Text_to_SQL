"""
Stage 1: General instruction tuning for base-only models (gpt-neo, pythia, opt).

These three models ship as pure pretrained LMs with no instruction-following
capability. Going straight from a base model to BIRD SFT (Stage 2) makes the
SFT step do double duty: learn to follow instructions AND learn SQL. By first
teaching general instruction-following on a curated mix, Stage 2 only needs to
specialize for SQL, which empirically gives a higher final BIRD ceiling.

Pipeline placement:
    Stage 1 (this script) -> Stage 2 (run_finetuning_all.py) -> Stage 3 (run_grpo_sql.py)

Best-accuracy settings used here:
    - QLoRA r=128 alpha=256 on all-linear (high capacity for base->instruct).
    - 4-bit nf4 base + bf16 compute, paged_adamw_8bit, grad checkpointing.
    - Mix of Dolly-15K (clean, human), Alpaca-cleaned-52K (broad), and
      CodeAlpaca-20K (code reasoning - directly relevant to SQL transfer).
    - NEFTune embedding noise (alpha=5.0): consistently +1-3 points on
      instruction-following benchmarks, free.
    - cosine LR, warmup 5%, max_grad_norm 1.0.
    - 2% held-out eval split with best-checkpoint selection by eval_loss.
    - completion_only_loss=True so loss is only on the response tokens.

Outputs:
    src/models/instruct-lora-{id}/  (PEFT adapter, ready to merge into base
    before Stage 2 BIRD SFT).

Usage:
    python scripts/run_instruction_tuning.py --single pythia
    python scripts/run_instruction_tuning.py --only gptneo,opt
    python scripts/run_instruction_tuning.py            # all three sequentially
"""

from __future__ import annotations

import argparse
import gc
import sys
from pathlib import Path

import torch
from datasets import Dataset, load_dataset
from loguru import logger
from peft import LoraConfig, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import SFTConfig, SFTTrainer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


# Per-model config. All three have a 2048-token positional cap; max_length=1024
# is plenty for instruction-tuning data (95th-percentile example is < 700 tok)
# and keeps memory comfortable on L4 24GB so we can bump LoRA rank instead.
MODELS = [
    {"id": "gptneo", "hf_id": "EleutherAI/gpt-neo-1.3B", "batch_size": 4, "max_length": 1024},
    {"id": "phi15",  "hf_id": "microsoft/phi-1_5",       "batch_size": 4, "max_length": 1024},
    {"id": "pythia", "hf_id": "EleutherAI/pythia-2.8b",  "batch_size": 4, "max_length": 1024},
]


RESPONSE_MARKER = "\n### Response:\n"


# ---------------------------------------------------------------------------
# Dataset assembly
# ---------------------------------------------------------------------------

def _format_alpaca(instruction: str, input_text: str, response: str) -> dict:
    """Alpaca template with/without ### Input section."""
    instruction = (instruction or "").strip()
    input_text = (input_text or "").strip()
    response = (response or "").strip()
    if not instruction or not response:
        return None  # caller drops

    if input_text:
        prompt = (
            "Below is an instruction that describes a task, paired with an input "
            "that provides further context. Write a response that appropriately "
            "completes the request.\n\n"
            f"### Instruction:\n{instruction}\n\n"
            f"### Input:\n{input_text}"
            f"{RESPONSE_MARKER}"
        )
    else:
        prompt = (
            "Below is an instruction that describes a task. "
            "Write a response that appropriately completes the request.\n\n"
            f"### Instruction:\n{instruction}"
            f"{RESPONSE_MARKER}"
        )
    return {"text": prompt + response}


def _load_dolly() -> list[dict]:
    ds = load_dataset("databricks/databricks-dolly-15k", split="train")
    out = []
    for ex in ds:
        row = _format_alpaca(ex["instruction"], ex.get("context", ""), ex["response"])
        if row:
            out.append(row)
    return out


def _load_alpaca_cleaned() -> list[dict]:
    ds = load_dataset("yahma/alpaca-cleaned", split="train")
    out = []
    for ex in ds:
        row = _format_alpaca(ex["instruction"], ex.get("input", ""), ex["output"])
        if row:
            out.append(row)
    return out


def _load_codealpaca() -> list[dict]:
    ds = load_dataset("sahil2801/CodeAlpaca-20k", split="train")
    out = []
    for ex in ds:
        row = _format_alpaca(ex["instruction"], ex.get("input", ""), ex["output"])
        if row:
            out.append(row)
    return out


def build_dataset(eval_frac: float, seed: int) -> tuple[Dataset, Dataset]:
    logger.info("Loading instruction datasets (will download on first run)...")
    dolly = _load_dolly()
    alpaca = _load_alpaca_cleaned()
    code = _load_codealpaca()
    logger.info(
        f"Dolly={len(dolly)}  Alpaca-cleaned={len(alpaca)}  CodeAlpaca={len(code)}  "
        f"total={len(dolly) + len(alpaca) + len(code)}"
    )

    all_rows = dolly + alpaca + code
    full = Dataset.from_list(all_rows).shuffle(seed=seed)
    n_eval = max(200, int(len(full) * eval_frac))
    eval_ds = full.select(range(n_eval))
    train_ds = full.select(range(n_eval, len(full)))
    logger.info(f"Split: train={len(train_ds)}  eval={len(eval_ds)}")
    return train_ds, eval_ds


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def fine_tune_one(model_cfg: dict, train_ds, eval_ds, args):
    model_id = model_cfg["hf_id"]
    output_dir = f"{args.output_root}/instruct-lora-{model_cfg['id']}"
    logger.info(f"=== Stage 1 instruction tuning: {model_id} -> {output_dir} ===")

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    # gpt-neo and pythia ship without a pad token; opt has one (id 1) so we
    # only fall back to eos when absent.
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"  # right padding for SFT; flip to left for batched inference

    model = AutoModelForCausalLM.from_pretrained(
        model_id, quantization_config=bnb_config, device_map="auto",
    )
    model = prepare_model_for_kbit_training(model)

    peft_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_r * 2,
        lora_dropout=0.05,
        target_modules="all-linear",
        bias="none",
        task_type="CAUSAL_LM",
    )

    effective_max_len = min(args.max_length, model_cfg.get("max_length", args.max_length))

    # Frequent step-level saves (every 500 steps ~= every 30-45 min) so that
    # walltime kills cost at most ~one save interval of compute. eval_steps is
    # a multiple of save_steps so load_best_model_at_end stays valid.
    sft_args = SFTConfig(
        output_dir=output_dir,
        per_device_train_batch_size=model_cfg["batch_size"],
        per_device_eval_batch_size=model_cfg["batch_size"],
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        max_grad_norm=1.0,
        logging_steps=20,
        num_train_epochs=args.epochs,
        save_strategy="steps",
        save_steps=args.save_steps,
        eval_strategy="steps",
        eval_steps=args.eval_steps,
        save_total_limit=4,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        bf16=True,
        fp16=False,
        optim="paged_adamw_8bit",
        report_to="none",
        dataset_text_field="text",
        max_length=effective_max_len,
        completion_only_loss=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        neftune_noise_alpha=args.neftune_alpha,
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

    # Resume from latest checkpoint if --resume and one exists.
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
    logger.info(f"Saved Stage 1 adapter to {output_dir}")

    del trainer, model, tokenizer
    gc.collect()
    torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# CLI / dispatch
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--output_root", default="src/models")
    p.add_argument("--grad_accum", type=int, default=8)
    p.add_argument("--epochs", type=int, default=3,
                   help="3 epochs is the sweet spot for instruction tuning on ~87K examples. "
                        "May exceed 12h walltime on the larger models -- the script saves "
                        "every 500 steps and supports --resume to chain SLURM jobs.")
    p.add_argument("--lr", type=float, default=2e-4,
                   help="QLoRA wants a higher LR than full FT; 2e-4 is a strong default.")
    p.add_argument("--max_length", type=int, default=1024,
                   help="Covers ~99.5% of Dolly/Alpaca/CodeAlpaca without truncation. "
                        "Truncation on the rest is harmless since loss is on completions only.")
    p.add_argument("--lora_r", type=int, default=128,
                   help="High rank chosen for base->instruct transformation. "
                        "Drop to 64 if VRAM is tight.")
    p.add_argument("--neftune_alpha", type=float, default=5.0,
                   help="Embedding noise scale. 5.0 is the value from the NEFTune paper.")
    p.add_argument("--eval_frac", type=float, default=0.02)
    p.add_argument("--save_steps", type=int, default=500,
                   help="Checkpoint cadence. With ~500 steps every 30-45 min, "
                        "a walltime kill costs at most one save interval.")
    p.add_argument("--eval_steps", type=int, default=500,
                   help="HF Trainer requires save_steps to be a multiple of eval_steps "
                        "when load_best_model_at_end=True. We just set them equal -- "
                        "eval set is small (~1700 examples, ~2 min/eval) so the overhead "
                        "is ~32 min over a full run, well worth best-checkpoint selection.")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--only", type=str, default=None,
                   help="Comma-separated model ids (default: all three).")
    p.add_argument("--single", type=str, default=None,
                   help="Internal: train exactly one model id in this process "
                        "(used by the subprocess dispatcher).")
    p.add_argument("--resume", action="store_true",
                   help="Resume from the latest checkpoint in output_dir, if any. "
                        "Safety net for walltime-clipped runs.")
    return p.parse_args()


def main():
    args = parse_args()

    # --single mode: train exactly one model in-process, dataset built once here.
    if args.single:
        cfg = next((m for m in MODELS if m["id"] == args.single), None)
        if cfg is None:
            raise SystemExit(f"Unknown model id: {args.single}")
        train_ds, eval_ds = build_dataset(eval_frac=args.eval_frac, seed=args.seed)
        fine_tune_one(cfg, train_ds, eval_ds, args)
        logger.info(f"[single] Done: {args.single}")
        return

    # Dispatcher mode: subprocess per model so a CUDA assert in one model
    # can't poison the next. Mirrors run_finetuning_all.py.
    import subprocess

    selected = MODELS
    if args.only:
        ids = {m.strip() for m in args.only.split(",")}
        selected = [m for m in MODELS if m["id"] in ids]

    base_cmd = [
        sys.executable, __file__,
        "--output_root", args.output_root,
        "--grad_accum", str(args.grad_accum),
        "--epochs", str(args.epochs),
        "--lr", str(args.lr),
        "--max_length", str(args.max_length),
        "--lora_r", str(args.lora_r),
        "--neftune_alpha", str(args.neftune_alpha),
        "--eval_frac", str(args.eval_frac),
        "--save_steps", str(args.save_steps),
        "--eval_steps", str(args.eval_steps),
        "--seed", str(args.seed),
    ]
    if args.resume:
        base_cmd.append("--resume")
    for cfg in selected:
        logger.info(f"=== Spawning subprocess for {cfg['id']} ===")
        rc = subprocess.call(base_cmd + ["--single", cfg["id"]])
        if rc != 0:
            logger.error(f"Subprocess for {cfg['id']} exited rc={rc}; continuing.")

    logger.info("All Stage 1 instruction-tuning runs complete!")


if __name__ == "__main__":
    main()
