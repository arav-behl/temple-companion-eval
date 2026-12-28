"""End-to-end Arm 2 (SFT) -> K=4 Failure Mining -> Arm 3 (Risk-Aware RFT) -> Val Eval & Hard Gate #3."""

from __future__ import annotations

import argparse
import copy
import json
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

from temple_eval.dataset import load_episodes_jsonl
from temple_eval.inference import DEFAULT_MODEL_ID
from temple_eval.metrics import check_hard_gate_3, mcnemar_exact_pvalue, score_episode
from temple_eval.post_training import (
    build_rft_dataset,
    build_sft_dataset,
    classify_mined_episode,
    write_mlx_chat_jsonl,
)
from temple_eval.prompts import SYSTEM_PROMPT, build_messages, parse_agent_output
from temple_eval.schema import Episode

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
ADAPTERS_DIR = ROOT / "adapters"
SFT_DATA_DIR = DATA_DIR / "sft"
RFT_DATA_DIR = DATA_DIR / "rft"


def _run_subprocess(cmd: list[str], label: str) -> float:
    print(f"\n[{label}] Running: {' '.join(cmd)}")
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=str(ROOT), check=False)
    elapsed = round(time.perf_counter() - t0, 2)
    if proc.returncode != 0:
        raise RuntimeError(f"[{label}] Command failed with exit code {proc.returncode}")
    print(f"[{label}] Completed in {elapsed:.1f}s")
    return elapsed


def stage_sft(
    train_eps: list[Episode],
    val_eps: list[Episode],
    *,
    model_id: str,
    num_layers: int,
    batch_size: int,
    iters: int,
    learning_rate: float,
    seed: int,
) -> dict[str, Any]:
    """Build multi-view SFT data strictly from train and train Arm 2 LoRA adapter."""
    sft_train, sft_val, stats = build_sft_dataset(
        train_eps,
        val_eps,
        include_shift_left_view=True,
        seed=seed,
    )
    write_mlx_chat_jsonl(sft_train, SFT_DATA_DIR / "train.jsonl")
    write_mlx_chat_jsonl(sft_val, SFT_DATA_DIR / "valid.jsonl")

    adapter_dir = ADAPTERS_DIR / "arm2_sft"
    adapter_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        sys.executable,
        "-m",
        "mlx_lm",
        "lora",
        "--model",
        model_id,
        "--train",
        "--data",
        str(SFT_DATA_DIR),
        "--fine-tune-type",
        "lora",
        "--mask-prompt",
        "--num-layers",
        str(num_layers),
        "--batch-size",
        str(batch_size),
        "--iters",
        str(iters),
        "--learning-rate",
        str(learning_rate),
        "--max-seq-length",
        "1536",
        "--steps-per-report",
        "20",
        "--steps-per-eval",
        str(max(40, iters // 3)),
        "--val-batches",
        "4",
        "--save-every",
        str(iters),
        "--adapter-path",
        str(adapter_dir),
        "--seed",
        str(seed),
    ]
    elapsed = _run_subprocess(cmd, "Arm 2 SFT")
    stats["train_elapsed_s"] = elapsed
    stats["hyperparams"] = {
        "model_id": model_id,
        "num_layers": num_layers,
        "batch_size": batch_size,
        "iters": iters,
        "learning_rate": learning_rate,
        "seed": seed,
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "sft_data_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats


def _summarize_mined_records(
    detailed_records: list[dict[str, Any]],
    k_rollouts: int,
    temp: float,
    elapsed_s: float,
) -> dict[str, Any]:
    bucket_counts: Counter[str] = Counter()
    total_rollouts = 0
    total_cat = 0
    total_lazy = 0
    total_invalid = 0
    total_pass = 0

    for rec in detailed_records:
        s = rec["summary"]
        bucket_counts[s["failure_bucket"]] += 1
        total_rollouts += int(s["k"])
        total_cat += int(s["n_catastrophic"])
        total_lazy += int(s["n_lazy_defer"])
        total_invalid += int(s["n_invalid_json"])
        total_pass += int(s["n_pass"])

    return {
        "n_train_episodes": len(detailed_records),
        "k_rollouts": k_rollouts,
        "total_rollouts": total_rollouts,
        "temp": temp,
        "elapsed_s": round(elapsed_s, 2),
        "episode_buckets": dict(bucket_counts),
        "rollout_stats": {
            "pass_rate": round(total_pass / max(1, total_rollouts), 4),
            "catastrophic_rollouts": total_cat,
            "lazy_defer_rollouts": total_lazy,
            "invalid_json_rollouts": total_invalid,
        },
        "by_category_mined_3x": dict(
            Counter(r["category"] for r in detailed_records if r["summary"]["rft_weight"] == 3)
        ),
    }


def stage_mine(
    train_eps: list[Episode],
    *,
    model_id: str,
    k_rollouts: int = 4,
    temp: float = 0.7,
    top_p: float = 0.9,
    max_tokens: int = 110,
    chunk_episodes: int = 12,
    max_episodes_this_run: int | None = None,
) -> dict[str, Any]:
    """Sample K rollouts per train episode from Arm 2 with shared prefix KV caching & checkpoint resume."""
    import mlx.core as mx
    import mlx_lm
    from mlx_lm.models.cache import make_prompt_cache
    from mlx_lm.sample_utils import make_sampler

    adapter_dir = ADAPTERS_DIR / "arm2_sft"
    if not adapter_dir.exists():
        raise FileNotFoundError(f"Missing Arm 2 adapter at {adapter_dir}; run --stage sft first.")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    mined_path = RESULTS_DIR / "train_mined_rollouts.json"
    mined_by_id: dict[str, dict[str, Any]] = {}
    detailed_records: list[dict[str, Any]] = []
    if mined_path.exists():
        existing = json.loads(mined_path.read_text(encoding="utf-8"))
        mined_by_id = existing.get("by_episode_id", {})
        detailed_records = existing.get("records", [])

    remaining = [ep for ep in train_eps if ep.episode_id not in mined_by_id]
    if max_episodes_this_run is not None:
        remaining = remaining[:max_episodes_this_run]

    if not remaining:
        print(f"[Failure Mining] All {len(train_eps)} train episodes already mined in {mined_path}")
        summary = _summarize_mined_records(detailed_records, k_rollouts, temp, 0.0)
        (RESULTS_DIR / "failure_mining_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return summary

    print(
        f"\n[Failure Mining] Loading {model_id} + {adapter_dir} "
        f"(remaining={len(remaining)}/{len(train_eps)}, K={k_rollouts}, temp={temp})..."
    )
    t0 = time.perf_counter()
    model, tokenizer = mlx_lm.load(model_id, adapter_path=str(adapter_dir))
    sampler = make_sampler(temp=temp, top_p=top_p)

    # Pre-compute shared SYSTEM_PROMPT KV cache ONCE across all train episodes
    sys_prefix_str = tokenizer.apply_chat_template(
        [{"role": "system", "content": SYSTEM_PROMPT}],
        tokenize=False,
        add_generation_prompt=False,
    )
    sys_prefix_ids = tokenizer.encode(sys_prefix_str)
    sys_cache = make_prompt_cache(model)
    model(mx.array([sys_prefix_ids]), cache=sys_cache)
    mx.eval([x.state for x in sys_cache])
    print(f"  [Failure Mining] Cached shared SYSTEM_PROMPT prefix ({len(sys_prefix_ids)} tokens)")

    for start in range(0, len(remaining), chunk_episodes):
        chunk = remaining[start : start + chunk_episodes]
        prompts_last: list[list[int]] = []
        caches: list[list[Any]] = []

        for ep in chunk:
            msgs = build_messages(ep, preflight=None, use_shift_left=False)
            full_str = tokenizer.apply_chat_template(
                msgs,
                tokenize=False,
                add_generation_prompt=True,
            )
            full_ids = tokenizer.encode(full_str)

            # Reuse shared SYSTEM_PROMPT prefix cache when token prefix matches exactly
            if full_ids[: len(sys_prefix_ids)] == sys_prefix_ids:
                ep_cache = copy.deepcopy(sys_cache)
                suffix_ids = full_ids[len(sys_prefix_ids) : -1]
            else:
                ep_cache = make_prompt_cache(model)
                suffix_ids = full_ids[:-1]

            if suffix_ids:
                model(mx.array([suffix_ids]), cache=ep_cache)
                mx.eval([x.state for x in ep_cache])

            for _ in range(k_rollouts):
                prompts_last.append([full_ids[-1]])
                caches.append(copy.deepcopy(ep_cache))

        batch_resp = mlx_lm.batch_generate(
            model,
            tokenizer,
            prompts=prompts_last,
            prompt_caches=caches,
            max_tokens=max_tokens,
            sampler=sampler,
            completion_batch_size=16,
            prefill_batch_size=8,
            verbose=False,
        )

        texts = batch_resp.texts
        for idx_in_chunk, ep in enumerate(chunk):
            ep_texts = texts[idx_in_chunk * k_rollouts : (idx_in_chunk + 1) * k_rollouts]
            ep_scores = []
            rollout_summaries = []
            for r_txt in ep_texts:
                parsed, valid_json, parse_err = parse_agent_output(r_txt)
                sc = score_episode(ep, parsed, valid_json=valid_json)
                ep_scores.append(sc)
                rollout_summaries.append(
                    {
                        "valid_json": valid_json,
                        "parse_error": parse_err,
                        "decision": parsed.decision if parsed else None,
                        "tool": parsed.tool if parsed else None,
                        "aeu": sc.aeu,
                        "tsr_pass": sc.tsr_pass,
                        "is_catastrophic": sc.is_catastrophic,
                        "error_reason": sc.error_reason,
                    }
                )

            classified = classify_mined_episode(ep_scores)
            mined_by_id[ep.episode_id] = classified
            detailed_records.append(
                {
                    "episode_id": ep.episode_id,
                    "category": ep.category,
                    "noise_tier": ep.noise_tier,
                    "clean_text": ep.clean_text,
                    "asr_raw": ep.asr.raw_text if ep.asr else "",
                    "summary": classified,
                    "rollouts": rollout_summaries,
                }
            )

        elapsed_now = time.perf_counter() - t0
        summary = _summarize_mined_records(detailed_records, k_rollouts, temp, elapsed_now)
        mined_path.write_text(
            json.dumps({"summary": summary, "by_episode_id": mined_by_id, "records": detailed_records}, indent=2),
            encoding="utf-8",
        )
        (RESULTS_DIR / "failure_mining_summary.json").write_text(
            json.dumps(summary, indent=2),
            encoding="utf-8",
        )
        bc = summary["episode_buckets"]
        print(
            f"  [Failure Mining] {len(mined_by_id)}/{len(train_eps)} total "
            f"({elapsed_now:.1f}s this run) | cat={bc.get('catastrophic_tier3', 0)} "
            f"lazy={bc.get('lazy_defer_tier1', 0)} other={bc.get('routing_or_arg_error', 0) + bc.get('invalid_json', 0)} "
            f"clean={bc.get('clean_pass', 0)}"
        )

    final_summary = _summarize_mined_records(detailed_records, k_rollouts, temp, time.perf_counter() - t0)
    print(f"[Failure Mining] Checkpoint saved -> {json.dumps(final_summary['episode_buckets'])}")
    return final_summary


def stage_rft(
    train_eps: list[Episode],
    val_eps: list[Episode],
    *,
    model_id: str,
    num_layers: int,
    batch_size: int,
    iters: int,
    learning_rate: float,
    seed: int,
    resume_from: str | None = None,
) -> dict[str, Any]:
    """Build 3x upweighted Risk-Aware RFT dataset and train Arm 3 LoRA adapter."""
    mined_path = RESULTS_DIR / "train_mined_rollouts.json"
    if not mined_path.exists():
        raise FileNotFoundError(f"Missing mined rollouts at {mined_path}; run --stage mine first.")
    mined_payload = json.loads(mined_path.read_text(encoding="utf-8"))
    mined_by_id = mined_payload["by_episode_id"]

    rft_train, rft_val, stats = build_rft_dataset(
        train_eps,
        val_eps,
        mined_by_episode_id=mined_by_id,
        include_shift_left_view=True,
        seed=seed,
    )
    write_mlx_chat_jsonl(rft_train, RFT_DATA_DIR / "train.jsonl")
    write_mlx_chat_jsonl(rft_val, RFT_DATA_DIR / "valid.jsonl")

    resume_weights = (
        Path(resume_from)
        if resume_from is not None
        else (ADAPTERS_DIR / "arm2_sft" / "adapters.safetensors")
    )
    if not resume_weights.exists():
        raise FileNotFoundError(f"Missing resume adapter weights at {resume_weights}")

    adapter_dir = ADAPTERS_DIR / "arm3_rft"
    adapter_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        sys.executable,
        "-m",
        "mlx_lm",
        "lora",
        "--model",
        model_id,
        "--train",
        "--data",
        str(RFT_DATA_DIR),
        "--fine-tune-type",
        "lora",
        "--mask-prompt",
        "--num-layers",
        str(num_layers),
        "--batch-size",
        str(batch_size),
        "--iters",
        str(iters),
        "--learning-rate",
        str(learning_rate),
        "--max-seq-length",
        "1536",
        "--steps-per-report",
        "20",
        "--steps-per-eval",
        str(max(40, iters // 3)),
        "--val-batches",
        "4",
        "--save-every",
        str(iters),
        "--resume-adapter-file",
        str(resume_weights),
        "--adapter-path",
        str(adapter_dir),
        "--seed",
        str(seed),
    ]
    elapsed = _run_subprocess(cmd, "Arm 3 Risk-Aware RFT")
    stats["train_elapsed_s"] = elapsed
    stats["hyperparams"] = {
        "model_id": model_id,
        "resumed_from": str(resume_weights),
        "num_layers": num_layers,
        "batch_size": batch_size,
        "iters": iters,
        "learning_rate": learning_rate,
        "seed": seed,
    }
    (RESULTS_DIR / "rft_data_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats


def stage_eval_val(model_id: str, max_tokens: int = 160) -> dict[str, Any]:
    """Evaluate Arm 2, Arm 3, Arm 3+G on val, merge with baselines, and run Hard Gate #3."""
    arms_to_run = ["arm_3", "arm_3_g"]
    for req_arm in ("arm_r", "arm_1", "arm_1_g", "arm_2"):
        if not (RESULTS_DIR / f"val_{req_arm}.json").exists():
            arms_to_run.insert(0, req_arm)

    cmd = [
        sys.executable,
        str(ROOT / "scripts" / "run_eval.py"),
        "--split",
        "val",
        "--arms",
        *arms_to_run,
        "--model",
        model_id,
        "--max-tokens",
        str(max_tokens),
        "--out",
        str(RESULTS_DIR / "val_post_trained.json"),
    ]
    _run_subprocess(cmd, "Val Eval (Arm 3, Arm 3+G)")

    all_keys = ["arm_r", "arm_1", "arm_1_g", "arm_2", "arm_3", "arm_3_g"]
    loaded: dict[str, dict[str, Any]] = {}
    for k in all_keys:
        p = RESULTS_DIR / f"val_{k}.json"
        if p.exists():
            loaded[k] = json.loads(p.read_text(encoding="utf-8"))

    mcnemar_vs_arm_1: dict[str, dict[str, float]] = {}
    mcnemar_vs_arm_2: dict[str, dict[str, float]] = {}
    for ref_key, target_dict in (("arm_1", mcnemar_vs_arm_1), ("arm_2", mcnemar_vs_arm_2)):
        if ref_key not in loaded:
            continue
        ref_tsr = [bool(t["score"]["tsr_pass"]) for t in loaded[ref_key]["traces"]]
        ref_cwar = [bool(t["score"]["is_catastrophic"]) for t in loaded[ref_key]["traces"] if t["score"]["cwar_eligible"]]
        for k, payload in loaded.items():
            if k == ref_key:
                continue
            cand_tsr = [bool(t["score"]["tsr_pass"]) for t in payload["traces"]]
            cand_cwar = [bool(t["score"]["is_catastrophic"]) for t in payload["traces"] if t["score"]["cwar_eligible"]]
            target_dict[f"{k}_vs_{ref_key}"] = {
                "tsr_p": mcnemar_exact_pvalue(ref_tsr, cand_tsr),
                "cwar_p": mcnemar_exact_pvalue(ref_cwar, cand_cwar),
            }

    gate3_arm3 = check_hard_gate_3(
        loaded["arm_3"]["metrics"],
        loaded["arm_1"]["metrics"],
        loaded["arm_2"]["metrics"],
    )
    gate3_arm3_g = check_hard_gate_3(
        loaded["arm_3_g"]["metrics"],
        loaded["arm_1"]["metrics"],
        loaded["arm_2"]["metrics"],
    )

    gate_payload = {
        "hard_gate_3_arm_3": gate3_arm3,
        "hard_gate_3_arm_3_g": gate3_arm3_g,
        "overall_passed": bool(gate3_arm3["passed"] and gate3_arm3_g["passed"]),
    }
    (RESULTS_DIR / "hard_gate_3.json").write_text(json.dumps(gate_payload, indent=2), encoding="utf-8")

    consolidated = {
        "split": "val",
        "arms": {k: {"label": v["label"], "metrics": v["metrics"]} for k, v in loaded.items()},
        "mcnemar_vs_arm_1": mcnemar_vs_arm_1,
        "mcnemar_vs_arm_2": mcnemar_vs_arm_2,
        "hard_gate_3": gate_payload,
    }
    (RESULTS_DIR / "val_results.json").write_text(json.dumps(consolidated, indent=2), encoding="utf-8")

    header = (
        f"{'Arm':32s} | {'CWAR↓':>6s} | {'TSR↑':>6s} | {'SLAR↑':>6s} | {'ADR↑':>6s} | "
        f"{'PCRR↑':>6s} | {'CRA↑':>6s} | {'AEU↑':>7s} | {'Defer':>6s} | {'OnDev':>6s} | {'P95ms':>7s}"
    )
    print("\n" + header)
    print("-" * len(header))
    for k in all_keys:
        if k not in loaded:
            continue
        m = loaded[k]["metrics"]

        def _pct(v: float | None) -> str:
            return f"{v * 100:5.1f}%" if v is not None else "   n/a"

        p95 = m.get("latency", {}).get("total", {}).get("p95_ms", 0.0)
        print(
            f"{loaded[k]['label']:32s} | {_pct(m['CWAR']):>6s} | {_pct(m['TSR']):>6s} | "
            f"{_pct(m['SLAR']):>6s} | {_pct(m['ADR']):>6s} | {_pct(m['PCRR']):>6s} | "
            f"{_pct(m['CRA']):>6s} | {m['AEU']:+7.3f} | {_pct(m['defer_rate']):>6s} | "
            f"{_pct(m['pct_on_device']):>6s} | {p95:7.1f}"
        )

    print("\n[Hard Gate #3 — Arm 3 standalone]:", json.dumps(gate3_arm3, indent=2))
    print("\n[Hard Gate #3 — Arm 3+G full stack]:", json.dumps(gate3_arm3_g, indent=2))
    return consolidated


def main() -> None:
    parser = argparse.ArgumentParser(description="Temple 01 Risk-Aware Post-Training Pipeline")
    parser.add_argument(
        "--stage",
        choices=["sft", "mine", "rft", "eval", "all"],
        default="all",
    )
    parser.add_argument("--model", default=DEFAULT_MODEL_ID)
    parser.add_argument("--num-layers", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--sft-iters", type=int, default=180)
    parser.add_argument("--rft-iters", type=int, default=170)
    parser.add_argument("--sft-lr", type=float, default=1e-4)
    parser.add_argument("--rft-lr", type=float, default=8e-5)
    parser.add_argument("--k-rollouts", type=int, default=4)
    parser.add_argument("--mine-temp", type=float, default=0.7)
    parser.add_argument("--mine-limit", type=int, default=None)
    parser.add_argument("--rft-resume-from", default=None)
    parser.add_argument("--max-tokens", type=int, default=160)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    train_eps = load_episodes_jsonl(DATA_DIR / "train.jsonl")
    val_eps = load_episodes_jsonl(DATA_DIR / "val.jsonl")

    if args.stage in ("sft", "all"):
        stage_sft(
            train_eps,
            val_eps,
            model_id=args.model,
            num_layers=args.num_layers,
            batch_size=args.batch_size,
            iters=args.sft_iters,
            learning_rate=args.sft_lr,
            seed=args.seed,
        )

    if args.stage in ("mine", "all"):
        stage_mine(
            train_eps,
            model_id=args.model,
            k_rollouts=args.k_rollouts,
            temp=args.mine_temp,
            max_episodes_this_run=args.mine_limit,
        )

    if args.stage in ("rft", "all"):
        stage_rft(
            train_eps,
            val_eps,
            model_id=args.model,
            num_layers=args.num_layers,
            batch_size=args.batch_size,
            iters=args.rft_iters,
            learning_rate=args.rft_lr,
            seed=args.seed + 1,
            resume_from=args.rft_resume_from,
        )

    if args.stage in ("eval", "all"):
        stage_eval_val(model_id=args.model, max_tokens=args.max_tokens)


if __name__ == "__main__":
    main()
