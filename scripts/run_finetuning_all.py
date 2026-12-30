"""
Fine-tune all 7 models sequentially on the BIRD dataset using LoRA.

Key fixes vs prior version:
  * Injects REAL CREATE TABLE schemas (extracted from train_databases/*.sqlite)
    so the training prompt matches the inference prompt.
  * Uses completion-only loss (only the SQL target contributes to the loss).
  * 3 epochs by default; cosine schedule with warmup.
  * max_length raised to 4096 to fit real schemas.
  * LoRA r=32, alpha=64.
"""

import argparse
import gc
import json
import sqlite3
import sys
from pathlib import Path
import torch
from loguru import logger
from datasets import Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.schema_linker import (
    build_compact_schema,
    extract_referenced_tables,
    list_db_tables,
    load_column_descriptions,
)
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)
from peft import LoraConfig, prepare_model_for_kbit_training
from trl import SFTTrainer, SFTConfig


# Per-model max sequence length. GPT-Neo, Phi-1.5, Pythia have a 2048 hard cap on
# their positional embeddings; exceeding it triggers a CUDA index-out-of-bounds.
MODELS = [
    {"id": "tinyllama", "hf_id": "TinyLlama/TinyLlama-1.1B-Chat-v1.0", "batch_size": 2, "max_length": 4096},
    {"id": "gptneo",    "hf_id": "EleutherAI/gpt-neo-1.3B",            "batch_size": 2, "max_length": 2048},
    {"id": "phi15",     "hf_id": "microsoft/phi-1_5",                  "batch_size": 2, "max_length": 2048},
    {"id": "gemma",     "hf_id": "google/gemma-2b-it",                 "batch_size": 1, "max_length": 2048},
    {"id": "pythia",    "hf_id": "EleutherAI/pythia-2.8b",             "batch_size": 1, "max_length": 2048},
    {"id": "phi3",      "hf_id": "microsoft/phi-3-mini-4k-instruct",   "batch_size": 1, "max_length": 4096},
    {"id": "llama",     "hf_id": "meta-llama/Llama-3.1-8B-Instruct",   "batch_size": 1, "max_length": 4096},
    # Modern instruction-tuned SLMs (added for SLM-vs-LLM comparison).
    {"id": "qwen15",    "hf_id": "Qwen/Qwen2.5-1.5B-Instruct",          "batch_size": 2, "max_length": 4096},
    {"id": "qwen3",     "hf_id": "Qwen/Qwen2.5-3B-Instruct",            "batch_size": 1, "max_length": 4096},
    {"id": "smollm2",   "hf_id": "HuggingFaceTB/SmolLM2-1.7B-Instruct", "batch_size": 2, "max_length": 4096},
    {"id": "qwencoder7", "hf_id": "Qwen/Qwen2.5-Coder-7B-Instruct",      "batch_size": 1, "max_length": 4096},
]

RESPONSE_MARKER = "\nSQL:\n"  # Tokens after this are the completion target


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_path", type=str, default="data/raw/bird/train/train.json")
    parser.add_argument("--db_root", type=str, default="data/raw/bird/train/train_databases")
    parser.add_argument("--output_root", type=str, default="src/models")
    parser.add_argument("--grad_accum", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--max_length", type=int, default=4096,
                        help="Default cap; per-model max_length in MODELS overrides this when smaller.")
    parser.add_argument("--lora_r", type=int, default=32)
    parser.add_argument(
        "--output_suffix", type=str, default="",
        help="Appended to bird-lora-{id} output dir, e.g. '-v2'.",
    )
    parser.add_argument(
        "--resume", action="store_true",
        help="Resume training from the latest checkpoint in output_dir, if any.",
    )
    parser.add_argument(
        "--start_from_adapter", type=str, default=None,
        help="Path to an existing LoRA adapter to load as the TRAINABLE starting "
             "point (chains Stage 1 -> Stage 2: BIRD SFT continuing from Stage 1 "
             "instruction-tuned adapter). The LoRA rank/alpha/target_modules are "
             "inherited from the adapter's saved config, so --lora_r is ignored "
             "when this is set. Output dir naming should use --output_suffix to "
             "keep these adapters distinct from raw-base bird-lora-* adapters.",
    )
    parser.add_argument(
        "--only", type=str, default=None,
        help="Comma-separated list of model ids to run (default: all)",
    )
    parser.add_argument(
        "--single", type=str, default=None,
        help="Internal: run exactly one model id in this process (used by subprocess dispatch).",
    )
    parser.add_argument(
        "--no_schema_linking", action="store_true",
        help="Disable gold-SQL schema linking; emit full DDL like the original pipeline.",
    )
    parser.add_argument(
        "--no_descriptions", action="store_true",
        help="Disable column-description injection from database_description CSVs.",
    )
    return parser.parse_args()


def extract_schema(db_path: str) -> str:
    """Extract CREATE TABLE schema from a SQLite database (matches preprocessor)."""
    if not Path(db_path).exists():
        return ""
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    cur.execute("SELECT name FROM sqlite_master WHERE type='table';")
    tables = [r[0] for r in cur.fetchall()]
    parts = []
    for table in tables:
        cur.execute(f"PRAGMA table_info('{table}');")
        cols = cur.fetchall()
        col_strs = []
        for col in cols:
            s = f"{col[1]} {col[2] or 'TEXT'}"
            if col[5]:
                s += " PRIMARY KEY"
            col_strs.append(s)
        cur.execute(f"PRAGMA foreign_key_list('{table}');")
        for fk in cur.fetchall():
            col_strs.append(f"FOREIGN KEY ({fk[3]}) REFERENCES {fk[2]}({fk[4]})")
        parts.append(f"CREATE TABLE {table} (\n  " + ",\n  ".join(col_strs) + "\n);")
    conn.close()
    return "\n\n".join(parts)


def build_dataset(
    dataset_path: str,
    db_root: str,
    use_schema_linking: bool = True,
    use_descriptions: bool = True,
) -> Dataset:
    """Load BIRD train.json and inject schemas (optionally schema-linked)."""
    with open(dataset_path, "r") as f:
        examples = json.load(f)
    logger.info(
        f"Loaded {len(examples)} raw examples "
        f"(schema_linking={use_schema_linking}, descriptions={use_descriptions})"
    )

    # Per-DB caches.
    full_schema_cache: dict[str, str] = {}
    tables_cache: dict[str, list[str]] = {}
    desc_cache: dict[str, dict[str, dict[str, str]]] = {}

    rows = []
    skipped = 0
    linked_ok = 0
    linked_fallback = 0
    for ex in examples:
        db_id = ex.get("db_id", "")
        query = ex.get("SQL", ex.get("query", "")).strip()
        question = ex.get("question", "").strip()
        evidence = ex.get("evidence", "").strip()
        if not query or not question or not db_id:
            skipped += 1
            continue

        db_dir = Path(db_root) / db_id
        db_path = db_dir / f"{db_id}.sqlite"
        if not db_path.exists():
            skipped += 1
            continue

        if db_id not in tables_cache:
            tables_cache[db_id] = list_db_tables(db_path)
            desc_cache[db_id] = (
                load_column_descriptions(db_dir) if use_descriptions else {}
            )
        all_tables = tables_cache[db_id]
        descriptions = desc_cache[db_id]

        if use_schema_linking:
            keep = extract_referenced_tables(query, all_tables)
            if keep:
                linked_ok += 1
            else:
                linked_fallback += 1
            schema = build_compact_schema(
                db_path, keep_tables=keep, descriptions=descriptions
            )
        else:
            if db_id not in full_schema_cache:
                full_schema_cache[db_id] = build_compact_schema(
                    db_path, keep_tables=None, descriptions=descriptions
                )
            schema = full_schema_cache[db_id]

        if not schema:
            skipped += 1
            continue

        prompt = (
            f"You are a SQL expert. Given the database '{db_id}' and evidence/schema:\n"
            f"{schema}\n"
            f"{('Evidence: ' + evidence) if evidence else ''}\n\n"
            f"Write a SQL query to answer this question: {question}"
            f"{RESPONSE_MARKER}"
        )
        rows.append({"text": prompt + query})

    logger.info(
        f"Built {len(rows)} training rows (skipped={skipped}, "
        f"linked_ok={linked_ok}, linked_fallback={linked_fallback})"
    )
    return Dataset.from_list(rows)


def fine_tune_one(model_cfg: dict, dataset, args):
    model_id = model_cfg["hf_id"]
    output_dir = f"{args.output_root}/bird-lora-{model_cfg['id']}{args.output_suffix}"
    logger.info(f"=== Fine-tuning {model_id} -> {output_dir} ===")

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=bnb_config,
        device_map="auto",
    )
    model = prepare_model_for_kbit_training(model)

    # Two ways to build the LoRA-equipped model:
    #   (1) Fresh start: build a new LoraConfig and let SFTTrainer wrap the
    #       base into a PeftModel (default behavior, original pipeline).
    #   (2) Continue from existing adapter: load a previously-trained adapter
    #       (e.g. the Stage 1 instruct-lora-* adapter) as trainable, and tell
    #       SFTTrainer to use the already-wrapped model by passing peft_config=None.
    #       This is the Stage 2 chaining mode for the base-models-via-instruct
    #       experiment (BIRD SFT continuing from Stage 1).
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
            f"Stage 2 chaining mode: loaded existing adapter from {start_adapter} "
            f"as trainable. LoRA rank/alpha inherited from the adapter's saved "
            f"config (--lora_r {args.lora_r} is ignored in this mode)."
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

    training_args = SFTConfig(
        output_dir=output_dir,
        per_device_train_batch_size=model_cfg["batch_size"],
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        logging_steps=10,
        num_train_epochs=args.epochs,
        save_strategy="steps",
        save_steps=500,
        save_total_limit=1,
        fp16=False,
        bf16=True,
        optim="paged_adamw_8bit",
        report_to="none",
        dataset_text_field="text",
        max_length=min(args.max_length, model_cfg.get("max_length", args.max_length)),
        completion_only_loss=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
    )

    trainer = SFTTrainer(
        model=model,
        train_dataset=dataset,
        args=training_args,
        peft_config=peft_config,
        processing_class=tokenizer,
    )

    # Resume from latest checkpoint if requested and one exists.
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
    logger.info(f"Saved adapter to {output_dir}")

    # Free GPU memory before the next model
    del trainer, model, tokenizer
    gc.collect()
    torch.cuda.empty_cache()


def main():
    args = parse_args()

    # --single mode: load dataset and train just this one model in-process.
    if args.single:
        cfg = next((m for m in MODELS if m["id"] == args.single), None)
        if cfg is None:
            raise SystemExit(f"Unknown model id: {args.single}")
        logger.info(f"[single] Loading dataset from {args.dataset_path}")
        dataset = build_dataset(
            args.dataset_path,
            args.db_root,
            use_schema_linking=not args.no_schema_linking,
            use_descriptions=not args.no_descriptions,
        )
        fine_tune_one(cfg, dataset, args)
        logger.info(f"[single] Done: {args.single}")
        return

    # Dispatcher mode: re-launch ourselves as a subprocess per model so a CUDA
    # device-side assert in one model cannot poison the next.
    import subprocess, sys
    selected = MODELS
    if args.only:
        ids = {m.strip() for m in args.only.split(",")}
        selected = [m for m in MODELS if m["id"] in ids]

    base_cmd = [
        sys.executable, __file__,
        "--dataset_path", args.dataset_path,
        "--db_root", args.db_root,
        "--output_root", args.output_root,
        "--grad_accum", str(args.grad_accum),
        "--epochs", str(args.epochs),
        "--lr", str(args.lr),
        "--max_length", str(args.max_length),
        "--lora_r", str(args.lora_r),
        f"--output_suffix={args.output_suffix}",
    ]
    if args.resume:
        base_cmd.append("--resume")
    if args.start_from_adapter:
        base_cmd.extend(["--start_from_adapter", args.start_from_adapter])
    for cfg in selected:
        logger.info(f"=== Spawning subprocess for {cfg['id']} ===")
        cmd = base_cmd + ["--single", cfg["id"]]
        rc = subprocess.call(cmd)
        if rc != 0:
            logger.error(f"Subprocess for {cfg['id']} exited with code {rc}; continuing.")

    logger.info("All fine-tuning runs complete!")


if __name__ == "__main__":
    main()
