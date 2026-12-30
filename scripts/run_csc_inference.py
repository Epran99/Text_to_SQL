"""
CSC (Corrective Self-Consistency) inference for the SLM-SQL pipeline.

This is the final stage of the SLM-SQL replication (Sheng & Xu, arXiv 2507.22478):
    Stage 1  instruction tuning            (Group A only)
    Stage 2  SynSQL-Think-916k SFT         -> synsql-lora-{id}[-from-instruct]
    Stage 3  GRPO RL on BIRD               -> synsql-lora-{id}[-from-instruct]-rl
    Stage 4  CSC inference                 <- THIS SCRIPT

CSC algorithm (faithful to CSC-SQL, Sheng & Xu, arXiv 2505.13271; code at
github.com/CycloneBoy/csc_sql):
    1. Sample N candidates from the GRPO policy (the -rl adapter) at temperature
       T, using the SAME synsql_zero_shot prompt the model was trained/eval'd on.
    2. Execute every candidate; group the VALID ones by their execution result
       set. Majority voting over result sets gives the candidate ranking; take
       the TOP-2 result groups (a representative SQL + its result for each).
    3. Build the CSC "Merge-Revision" prompt: schema + question + the two draft
       SQLs and their execution results. Feed it to a dedicated *merge* model
       (CscSQL-Merge-Qwen2.5-Coder-3B-Instruct, released; no self-training),
       which is a Qwen2.5 chat model -- so the prompt goes through that model's
       chat template with CSC's system prompt.
    4. Sample M revision candidates from the merge model at temperature T, then
       apply self-consistency (majority voting over execution results) again to
       pick the FINAL SQL.
    5. Score the final SQL with the standard set-based execution accuracy.

The merge user-message template below is reconstructed verbatim from CSC's
make_prefix(template_type="think") + CommonUtils.build_merge_generate_prompt
(prompt_mode="merge"). Getting this byte-exact matters: the released merge model
was trained on this exact format; a wrong template makes the corrective step
produce garbage.

DEVIATION (documented): CSC prunes the schema in the merge prompt down to the
tables/columns referenced by the two drafts (build_link_table_from_ddl). We pass
the FULL CREATE TABLE schema instead -- a valid superset that keeps the script
self-contained and avoids a second schema-linking pass. The merge model has an
8192-token window (SLMWrapper clamps to that) and SLMWrapper left-truncates the
input, so a very large BIRD schema can have its head clipped; lower
--merge_max_new_tokens or wire in src.data.schema_linker if that ever bites.

Usage:
    # Group B (synsql-lora-{id}-rl) on BIRD:
    python scripts/run_csc_inference.py --benchmark bird \\
        --model tinyllama-1.1b,qwen2.5-1.5b,smollm2-1.7b,gemma-2b,qwen2.5-3b,phi-3-3.8b
    # Group A (synsql-lora-{id}-from-instruct-rl) on Spider:
    python scripts/run_csc_inference.py --benchmark spider --suffix from-instruct-rl \\
        --model gpt-neo-1.3b,phi-1.5,pythia-2.8b
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
from datetime import datetime
from pathlib import Path

from loguru import logger

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.run_experiment import load_plan, resolve_models, _save_summary_csv
from src.data.loader import BenchmarkLoader
from src.data.preprocessor import DataPreprocessor
from src.evaluation.metrics import compute_metrics
from src.models.slm_wrapper import SLMWrapper
from src.prompts.templates import PromptBuilder
from src.training.sql_reward import _execute, extract_sql
from src.utils.logger import setup_logger

# Same mapping the SynSQL eval uses: base model id -> adapter short name.
LORA_SHORTNAME = {
    # Group B (raw instruct base -> SynSQL SFT -> GRPO):  suffix "-rl"
    "tinyllama-1.1b": "tinyllama",
    "qwen2.5-1.5b":   "qwen15",
    "smollm2-1.7b":   "smollm2",
    "gemma-2b":       "gemma",
    "qwen2.5-3b":     "qwen3",
    "phi-3-3.8b":     "phi3",
    # Group A (instruct-tune -> SynSQL SFT -> GRPO):  suffix "-from-instruct-rl"
    "gpt-neo-1.3b":   "gptneo",
    "phi-1.5":        "phi15",
    "pythia-2.8b":    "pythia",
}

# Positional-embedding caps. 2048-ctx models get a tighter candidate budget so
# prompt+generation fits, matching the Group A SynSQL eval (512 vs 768).
CTX_2048 = {"gptneo", "phi15", "pythia", "tinyllama"}

STRATEGY = "synsql_zero_shot"          # candidate generation prompt (matches SFT/RL)
ADAPTER_ROOT = "src/models"
DEFAULT_MERGE_MODEL = "cycloneboy/CscSQL-Merge-Qwen2.5-Coder-3B-Instruct"

# --- CSC merge step: exact strings lifted from CycloneBoy/csc_sql ------------- #

# infer.py: the system prompt prepended before the merge user-message goes
# through the Qwen2.5 chat template.
MERGE_SYSTEM_PROMPT = (
    "You are a helpful AI Assistant that provides well-reasoned and detailed "
    "responses. You first think about the reasoning process as an internal "
    "monologue and then provide the user with the answer. Respond in the "
    "following format: <think>\n...\n</think>\n<answer>\n...\n</answer>"
)

# infer.py make_prefix(template_type="think"): the Output-Format line. Trailing
# space preserved to match training distribution byte-for-byte.
_MERGE_SQL_OUTPUT_MSG = (
    "Show your work in <think> </think> tags. And return the final SQLite SQL "
    "query that starts with keyword `SELECT` in <answer> </answer> tags, "
    "for example <answer>SELECT AVG(rating_score) FROM movies</answer>. "
)

# Reconstruction of make_prefix("think") + build_merge_generate_prompt("merge").
# Placeholders: schema, question, sql1, res1, sql2, res2, sql_output_msg.
CSC_MERGE_TEMPLATE = """You first thinks about the reasoning process in the mind and then provides the user with the answer.
Task Overview:
You are a data science expert. Below, you are provided with a database schema, a natural language question, some draft SQL and its corresponding execution result. Your task is to understand the schema and generate a valid SQL query to answer the question.

Database Engine:
SQLite

Database Schema:
{schema}
This schema describes the database's structure, including tables, columns, primary keys, foreign keys, and any relevant relationships or constraints.

Question:
{question}

Here are some corresponding draft SQL and execute result:
1. {sql1}
【Execution result】
{res1}

2. {sql2}
【Execution result】
{res2}


Instructions:
- Make sure you only output the information that is asked in the question. If the question asks for a specific column, make sure to only include that column in the SELECT clause, nothing more.
- The generated query should return all of the information asked in the question without any missing or extra information.
- Before generating the final SQL query, please think through the steps of how to write the query.

Output Format:
{sql_output_msg}

Let me solve this step by step."""


# ------------------------------------------------------------------ #
#  Execution-result helpers (mirror CSC's normal_execute_result)
# ------------------------------------------------------------------ #

def _row_sort_key(row):
    """Total, type-safe ordering for one result row.

    DB result rows can contain SQL NULLs (Python ``None``) mixed with str / int /
    float in the same column, and Python 3 refuses to order across those types
    (``None < 'x'`` raises ``TypeError``). Sort each cell by
    ``(is-None, type-name, str-value)`` so the order is total and deterministic
    across runs without ever comparing incompatible types directly.
    """
    cells = row if isinstance(row, (list, tuple)) else (row,)
    return tuple((v is None, type(v).__name__, str(v)) for v in cells)


def _format_execute_result(rows: set | None) -> str:
    """Render an execution result set the way the merge model saw in training.

    CSC's normal_execute_result: keep the first 20 rows (with a note) and cap the
    string repr at 1000 chars. We sort for determinism (set iteration order is
    not stable across runs).
    """
    if rows is None:
        return "Error: SQL did not execute."
    rows_list = sorted(rows, key=_row_sort_key)
    if len(rows_list) > 20:
        head = rows_list[:20]
        head_str = str(head)
        if len(head_str) > 1000:
            head_str = head_str[:1000] + "...]"
        return f"The execution results of the first twenty columns are: {head_str}"
    result_str = str(rows_list)
    if len(result_str) > 1000:
        result_str = result_str[:1000] + "..."
    return result_str


def _rank_groups_by_vote(candidate_sqls: list[str], db_path: str, timeout_s: float):
    """Execute candidates, group valid ones by result set, rank groups by votes.

    Returns a list of group dicts sorted by vote count (desc), ties broken by
    first-seen order:  [{"votes", "sql", "rows"}].  Invalid candidates (no exec)
    are dropped from voting, exactly like CSC's major_voting.
    """
    groups: dict[frozenset, dict] = {}
    order: list[frozenset] = []
    for sql in candidate_sqls:
        sql = (sql or "").strip()
        if not sql:
            continue
        ok, rows = _execute(sql, db_path, timeout_s)
        if not ok or rows is None:
            continue
        key = frozenset(rows)
        if key in groups:
            groups[key]["votes"] += 1
        else:
            groups[key] = {"votes": 1, "sql": sql, "rows": rows}
            order.append(key)
    ranked = sorted(order, key=lambda k: -groups[k]["votes"])
    return [groups[k] for k in ranked]


def _top2_drafts(candidate_sqls: list[str], db_path: str, timeout_s: float):
    """Pick the top-2 result groups -> (sql1, res1_str, sql2, res2_str, n_valid).

    Edge cases:
      - 0 valid candidates: return (None, ...)  -> caller skips merge.
      - 1 distinct group: duplicate it as draft 2 so the merge prompt is still
        well-formed (the merge model can still correct a unanimous-but-wrong
        answer).
    """
    ranked = _rank_groups_by_vote(candidate_sqls, db_path, timeout_s)
    if not ranked:
        return None, None, None, None, 0
    g1 = ranked[0]
    g2 = ranked[1] if len(ranked) > 1 else ranked[0]
    return (
        g1["sql"],
        _format_execute_result(g1["rows"]),
        g2["sql"],
        _format_execute_result(g2["rows"]),
        len(ranked),
    )


def _self_consistency_final(merge_sqls: list[str], db_path: str,
                            fallback_sql: str, timeout_s: float) -> str:
    """Majority-vote the merge candidates by execution result; pick top group.

    Falls back to `fallback_sql` (the top-1 draft) when no merge candidate is
    executable -- never return an empty prediction.
    """
    ranked = _rank_groups_by_vote(merge_sqls, db_path, timeout_s)
    if ranked:
        return ranked[0]["sql"]
    for s in merge_sqls:
        if s and s.strip():
            return s.strip()
    return fallback_sql


# ------------------------------------------------------------------ #
#  Sampling helper
# ------------------------------------------------------------------ #

def _sample_n(model: SLMWrapper, prompts: list[str], n: int, batch_size: int,
              temperature: float, max_new_tokens: int) -> list[list[str]]:
    """Generate `n` samples for each prompt. Returns [len(prompts)][n] of SQL.

    SLMWrapper.generate_batch returns one completion per input string, so we
    replicate each prompt n times and reshape. do_sample is on whenever
    temperature > 0, so the n copies diverge.
    """
    flat = [p for p in prompts for _ in range(n)]
    outs = model.generate_batch(
        flat, batch_size=batch_size, temperature=temperature,
        max_new_tokens=max_new_tokens,
    )
    return [outs[i * n:(i + 1) * n] for i in range(len(prompts))]


def _free(model: SLMWrapper) -> None:
    try:
        del model.model
    except Exception:
        pass
    del model
    gc.collect()
    try:
        import torch
        torch.cuda.empty_cache()
    except Exception:
        pass


# ------------------------------------------------------------------ #
#  Resume checkpointing
# ------------------------------------------------------------------ #
#  Each expensive phase (candidate sampling, merge sampling) appends one JSON
#  line per finished example to a STABLE-named .jsonl so a job that is killed at
#  the 12 h walltime can be resubmitted and pick up where it left off. The
#  execute+vote step between the two phases is CPU-only and deterministic, so it
#  is simply re-run every segment from the cached candidates. flush() after each
#  chunk is enough: timeout kills the *process*, so the OS keeps the buffered
#  writes (only a node/power loss -- not our case -- would need fsync).

def _ckpt_paths(run_id: str, args):
    """Stable (non-timestamped) checkpoint paths. offset/limit fold into the
    name so concurrent shards of the same model don't clobber each other."""
    stem = run_id
    if args.offset:
        stem += f"_off{args.offset}"
    if args.limit:
        stem += f"_lim{args.limit}"
    d = Path("results/predictions/checkpoints")
    return d, d / f"{stem}.cand.jsonl", d / f"{stem}.merge.jsonl"


def _load_ckpt(path: Path, rows: list, key: str) -> set:
    """Restore rows[idx][key] from a per-example JSONL checkpoint.

    Line schema: {"idx": int, "db_id": str, <key>: <value>}. An entry is taken
    only if idx is in range AND db_id matches rows[idx] -- a cheap guard so a
    resume with a different offset/limit/benchmark ignores stale lines instead
    of corrupting the run. A torn final line (mid-write kill) is skipped.
    Returns the set of completed idxs.
    """
    done: set = set()
    if not path.exists():
        return done
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue  # torn last line from a kill mid-write -> ignore
            idx = rec.get("idx")
            if not isinstance(idx, int) or not (0 <= idx < len(rows)):
                continue
            if rec.get("db_id") != rows[idx]["db_id"]:
                continue  # args changed since this line was written -> stale
            if key not in rec:
                continue
            rows[idx][key] = rec[key]
            done.add(idx)
    return done


def _append_ckpt(fh, idx: int, db_id: str, key: str, value) -> None:
    fh.write(json.dumps({"idx": idx, "db_id": db_id, key: value},
                        ensure_ascii=False) + "\n")
    fh.flush()


# ------------------------------------------------------------------ #
#  Per-model CSC run
# ------------------------------------------------------------------ #

def run_csc_single(model_cfg, benchmark, split, plan, lora_path, merge_model, args):
    run_id = f"{model_cfg['id']}_{benchmark}_csc"
    logger.info(f"=== CSC RUN: {run_id} ===")

    short = LORA_SHORTNAME[model_cfg["id"]]
    gen_max_new = args.gen_max_new_tokens or (512 if short in CTX_2048 else 768)

    # 1. Data
    loader = BenchmarkLoader("data/raw")
    examples = loader.load(benchmark, split)
    if args.offset:
        examples = examples[args.offset:]
    if args.limit:
        examples = examples[:args.limit]
    if not examples:
        logger.error(f"No examples for {benchmark}/{split}")
        return {"run_id": run_id, "error": "no data"}
    logger.info(f"Loaded {len(examples)} examples")

    preprocessor = DataPreprocessor()
    prompt_builder = PromptBuilder()
    db_base_path = f"data/raw/{benchmark}/database"

    # Pre-build everything we need per example (prompt + schema + db path + gold).
    rows = []
    for ex in examples:
        db_id = ex.get("db_id", ex.get("table_id", ""))
        processed = preprocessor.prepare_example(ex, db_base_path)
        rows.append({
            "question_raw": ex["question"],
            "question": processed["normalized_question"],
            "schema": processed["schema"],
            "gold_sql": ex["query"],
            "db_id": db_id,
            "db_path": f"{db_base_path}/{db_id}/{db_id}.sqlite",
            "difficulty": ex.get("difficulty", "unknown"),
            "gen_prompt": prompt_builder.build_prompt(
                strategy=STRATEGY,
                question=processed["normalized_question"],
                schema=processed["schema"],
                db_id=db_id,
            ),
        })

    # Checkpoint files (stable names) for resume-after-walltime.
    ckpt_dir, cand_ckpt, merge_ckpt = _ckpt_paths(run_id, args)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # 2. Candidate generation (Stage-3 GRPO policy).  Each finished example's
    #    candidates are appended to cand_ckpt, so a resubmitted job restores them
    #    and only samples the remainder. The model is freed before the merge
    #    model loads (a single 24 GB L4 only ever holds one model at a time).
    for r in rows:
        r["candidates"] = []
    cand_done = _load_ckpt(cand_ckpt, rows, "candidates")
    cand_todo = [i for i in range(len(rows)) if i not in cand_done]
    if cand_done:
        logger.info(f"Resume: restored {len(cand_done)}/{len(rows)} candidate sets "
                    f"from {cand_ckpt.name}")
    if cand_todo:
        logger.info(
            f"Phase A: sampling N={args.n_candidates} candidates @ T={args.temperature} "
            f"(gen_max_new_tokens={gen_max_new}) for {len(cand_todo)} examples from {lora_path}"
        )
        cand_model = SLMWrapper(
            model_name=model_cfg["name"],
            quantization=model_cfg.get("quantization"),
            max_new_tokens=gen_max_new,
            lora_path=lora_path,
        )
        cand_model.load()

        ex_chunk = max(1, args.candidate_batch_size // args.n_candidates)
        log_every = max(ex_chunk, (len(cand_todo) // 20) // ex_chunk * ex_chunk or ex_chunk)
        with open(cand_ckpt, "a", encoding="utf-8") as cf:
            for start in range(0, len(cand_todo), ex_chunk):
                idx_chunk = cand_todo[start:start + ex_chunk]
                chunk = [rows[i] for i in idx_chunk]
                sampled = _sample_n(
                    cand_model, [r["gen_prompt"] for r in chunk],
                    n=args.n_candidates, batch_size=args.candidate_batch_size,
                    temperature=args.temperature, max_new_tokens=gen_max_new,
                )
                for i, r, cands in zip(idx_chunk, chunk, sampled):
                    r["candidates"] = cands
                    _append_ckpt(cf, i, r["db_id"], "candidates", cands)
                done = start + len(idx_chunk)
                if done % log_every < ex_chunk or done == len(cand_todo):
                    logger.info(f"  candidates {done}/{len(cand_todo)} (new)")
        _free(cand_model)
    else:
        logger.info("Phase A: all candidates already cached -> candidate model not loaded")

    # 3. Execute + vote -> top-2 drafts -> build merge prompts (CPU only).
    logger.info("Building merge prompts (execute candidates + top-2 voting)...")
    merge_needed = 0
    for r in rows:
        sql1, res1, sql2, res2, n_valid = _top2_drafts(
            r["candidates"], r["db_path"], args.exec_timeout
        )
        r["n_valid_groups"] = n_valid
        r["sql1"], r["sql2"] = sql1, sql2
        if sql1 is None:
            # No executable candidate at all -> nothing to merge. Keep the first
            # raw candidate (extract_sql) as the prediction; merge is skipped.
            r["merge_prompt"] = None
            r["fallback"] = extract_sql(r["candidates"][0]) if r["candidates"] else ""
            continue
        merge_needed += 1
        r["fallback"] = sql1
        user_msg = CSC_MERGE_TEMPLATE.format(
            schema=r["schema"], question=r["question"],
            sql1=sql1, res1=res1, sql2=sql2, res2=res2,
            sql_output_msg=_MERGE_SQL_OUTPUT_MSG,
        )
        r["merge_prompt"] = user_msg
    logger.info(f"  {merge_needed}/{len(rows)} examples have >=1 valid draft -> need merge")

    # 4. Merge model: M revision candidates @ T, via the Qwen chat template.
    #    Restore any merge sets already cached; only sample the remainder. If
    #    nothing remains (all cached, or no example produced a valid draft) the
    #    merge model is never loaded.
    merge_done = _load_ckpt(merge_ckpt, rows, "merge_sqls")
    to_merge_idx = [i for i, r in enumerate(rows)
                    if r.get("merge_prompt") and i not in merge_done]
    n_cached_merge = sum(1 for i in merge_done if rows[i].get("merge_prompt"))
    if n_cached_merge:
        logger.info(f"Resume: restored {n_cached_merge} merge sets from {merge_ckpt.name}")
    if to_merge_idx:
        logger.info(
            f"Phase B: loading merge model {merge_model} "
            f"(M={args.n_merge} @ T={args.temperature}, "
            f"merge_max_new_tokens={args.merge_max_new_tokens}) for {len(to_merge_idx)} examples"
        )
        merge_wrapper = SLMWrapper(
            model_name=merge_model,
            quantization=args.merge_quantization,
            max_new_tokens=args.merge_max_new_tokens,
        )
        merge_wrapper.load()
        tok = merge_wrapper.tokenizer

        chat_prompts = [
            tok.apply_chat_template(
                [{"role": "system", "content": MERGE_SYSTEM_PROMPT},
                 {"role": "user", "content": rows[i]["merge_prompt"]}],
                add_generation_prompt=True, tokenize=False,
            )
            for i in to_merge_idx
        ]
        m_ex_chunk = max(1, args.merge_batch_size // args.n_merge)
        m_log_every = max(m_ex_chunk, (len(chat_prompts) // 20) // m_ex_chunk * m_ex_chunk or m_ex_chunk)
        with open(merge_ckpt, "a", encoding="utf-8") as mf:
            for start in range(0, len(chat_prompts), m_ex_chunk):
                idx_chunk = to_merge_idx[start:start + m_ex_chunk]
                cp_chunk = chat_prompts[start:start + m_ex_chunk]
                out = _sample_n(
                    merge_wrapper, cp_chunk, n=args.n_merge,
                    batch_size=args.merge_batch_size, temperature=args.temperature,
                    max_new_tokens=args.merge_max_new_tokens,
                )
                for i, m_sqls in zip(idx_chunk, out):
                    rows[i]["merge_sqls"] = m_sqls
                    _append_ckpt(mf, i, rows[i]["db_id"], "merge_sqls", m_sqls)
                done = start + len(idx_chunk)
                if done % m_log_every < m_ex_chunk or done == len(chat_prompts):
                    logger.info(f"  merge {done}/{len(chat_prompts)} (new)")
        _free(merge_wrapper)
    else:
        logger.info("Phase B: all merge candidates already cached (or none needed) "
                    "-> merge model not loaded")

    # 5. Final self-consistency over merge candidates.
    predictions = []
    for r in rows:
        if r.get("merge_prompt") and r.get("merge_sqls"):
            final_sql = _self_consistency_final(
                r["merge_sqls"], r["db_path"], r["fallback"], args.exec_timeout
            )
        else:
            final_sql = r.get("fallback", "")
        predictions.append({
            "question": r["question_raw"],
            "gold_sql": r["gold_sql"],
            "predicted_sql": final_sql,
            "db_id": r["db_id"],
            "difficulty": r["difficulty"],
            # CSC diagnostics (kept for thesis error analysis):
            "draft_sql1": r.get("sql1"),
            "draft_sql2": r.get("sql2"),
            "n_valid_groups": r.get("n_valid_groups", 0),
            "candidates": r.get("candidates", []),
            "merge_sqls": r.get("merge_sqls", []),
        })

    # 6. Metrics (same set-based EX as the rest of the pipeline).
    metrics = compute_metrics(
        predictions, db_base_path,
        skip_execution_accuracy=(benchmark == "wikisql"),
    )

    result = {
        "run_id": run_id,
        "model_id": model_cfg["id"],
        "model_name": model_cfg["name"],
        "model_size_b": model_cfg["size_b"],
        "model_type": model_cfg["type"],
        "benchmark": benchmark,
        "split": split,
        "prompt_strategy": "csc",
        "num_examples": len(predictions),
        "csc_config": {
            "n_candidates": args.n_candidates,
            "n_merge": args.n_merge,
            "temperature": args.temperature,
            "gen_max_new_tokens": gen_max_new,
            "merge_max_new_tokens": args.merge_max_new_tokens,
            "merge_model": merge_model,
            "adapter": lora_path,
        },
        "metrics": metrics,
        "timestamp": datetime.now().isoformat(),
        "predictions": predictions,
    }

    out_dir = Path("results/predictions")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{run_id}_{datetime.now():%Y%m%d_%H%M%S}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    # Finished end-to-end: the resume checkpoints are now redundant with the
    # saved JSON (which embeds candidates + merge_sqls). Remove them to reclaim
    # disk and so a stray resubmit doesn't redo an already-complete model.
    for p in (cand_ckpt, merge_ckpt):
        try:
            p.unlink()
        except FileNotFoundError:
            pass

    logger.info(
        f"  EX={metrics['execution_accuracy']:.4f}  "
        f"EM={metrics['exact_match']:.4f}  "
        f"VR={metrics['valid_sql_rate']:.4f}  (N={args.n_candidates}, M={args.n_merge})"
    )
    logger.info(f"  Saved to {out_path}")
    return result


# ------------------------------------------------------------------ #
#  CLI
# ------------------------------------------------------------------ #

def parse_args():
    p = argparse.ArgumentParser(description="CSC inference for SynSQL GRPO adapters.")
    p.add_argument("--benchmark", required=True, choices=["bird", "spider"])
    p.add_argument("--model", default=None,
                   help="Comma-separated base model ids. Default: all 9 SynSQL models "
                        "(missing -rl adapters are skipped).")
    p.add_argument("--adapter_prefix", default="synsql-lora-")
    p.add_argument("--suffix", default="-rl",
                   help="Adapter dir suffix, given WITHOUT the leading dash (a "
                        "bare '-rl' trips argparse): 'rl' for Group B, "
                        "'from-instruct-rl' for Group A. A leading dash, if "
                        "supplied (e.g. --suffix=-rl), is kept as-is.")
    p.add_argument("--merge_model", default=DEFAULT_MERGE_MODEL,
                   help="HF id or local path of the CSC merge/revision model.")
    p.add_argument("--merge_quantization", default="4bit", choices=["4bit", "8bit", "none"])
    # CSC hyperparameters (defaults match CSC-SQL: N=M=8, T=0.8).
    p.add_argument("--n_candidates", type=int, default=8, help="N parallel candidates.")
    p.add_argument("--n_merge", type=int, default=8, help="M merge-revision candidates.")
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--gen_max_new_tokens", type=int, default=None,
                   help="Candidate <think>+<answer> budget. Default: 512 for "
                        "2048-ctx models, else 768.")
    p.add_argument("--merge_max_new_tokens", type=int, default=768)
    p.add_argument("--exec_timeout", type=float, default=5.0)
    p.add_argument("--candidate_batch_size", type=int, default=8,
                   help="Generation batch size for candidate sampling. Lower to 1-4 "
                        "for the 2.8B/3.8B models on a 24G L4 if they OOM.")
    p.add_argument("--merge_batch_size", type=int, default=8,
                   help="Generation batch size for merge sampling.")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--offset", type=int, default=None)
    p.add_argument("--plan", default="experiments/experiment_plan.yaml")
    p.add_argument("--output", default=None,
                   help="Output CSV. Default: results/tables/csc_{benchmark}_synsql{suffix}.csv")
    return p.parse_args()


def main():
    args = parse_args()
    setup_logger()
    if args.merge_quantization == "none":
        args.merge_quantization = None
    # argparse can't take a bare '-rl' as a value (a token starting with '-'
    # parses as an option -> "expected one argument"), so the jobs/CLI pass the
    # suffix WITHOUT the leading dash ('rl', 'from-instruct-rl') and we re-add it
    # here. An explicit '--suffix=-rl' (or the default) already starts with '-'
    # and is left untouched; an empty suffix (base SFT adapter) stays empty.
    if args.suffix and not args.suffix.startswith("-"):
        args.suffix = "-" + args.suffix
    plan = load_plan(args.plan)

    model_ids = args.model if args.model else ",".join(LORA_SHORTNAME)
    logger.info(
        f"CSC inference on {args.benchmark} "
        f"(adapter suffix={args.suffix!r}, N={args.n_candidates}, M={args.n_merge}, "
        f"T={args.temperature}, merge={args.merge_model}): {model_ids}"
    )

    models = resolve_models(plan, model_ids)
    split = plan["benchmarks"][args.benchmark]["eval_split"]

    all_results = []
    for mcfg in models:
        base_id = mcfg["id"]
        if base_id not in LORA_SHORTNAME:
            logger.warning(f"Skipping {base_id}: no SynSQL adapter mapping.")
            continue
        lora_path = f"{ADAPTER_ROOT}/{args.adapter_prefix}{LORA_SHORTNAME[base_id]}{args.suffix}"
        adapter_cfg = Path(lora_path) / "adapter_config.json"
        if not adapter_cfg.exists():
            logger.error(
                f"adapter_config.json not found at {adapter_cfg} -- skipping "
                f"{base_id}. The GRPO ({args.suffix}) adapter isn't finished yet "
                f"(only checkpoint-*/ dirs exist until the final save)."
            )
            continue
        res = run_csc_single(mcfg, args.benchmark, split, plan, lora_path,
                             args.merge_model, args)
        all_results.append(res)

    out_path = args.output or f"results/tables/csc_{args.benchmark}_synsql{args.suffix}.csv"
    _save_summary_csv(all_results, out_path)
    logger.info(f"CSC inference complete! Summary: {out_path}")


if __name__ == "__main__":
    main()
