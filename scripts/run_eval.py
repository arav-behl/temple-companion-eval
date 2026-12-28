"""Unified evaluation harness for Arm R, Arm 1, Arm 1+G, Arm 2, Arm 3, Arm 3+G."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

from temple_eval.dataset import load_episodes_jsonl
from temple_eval.guardrails import run_rules_only_arm
from temple_eval.inference import DEFAULT_MODEL_ID, MLXAgentRunner
from temple_eval.memory_graph import MistakeMemoryGraph
from temple_eval.metrics import (
    EpisodeScore,
    aggregate_metrics,
    compute_memory_session_metrics,
    mcnemar_exact_pvalue,
    score_episode,
)
from temple_eval.schema import AgentOutput, CollisionGuardEdge, Episode, PhoneticConfusionEdge

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
ADAPTERS_DIR = ROOT / "adapters"

ARM_SPECS: dict[str, dict[str, Any]] = {
    "arm_r": {"label": "Arm R (Rules+Firewall)", "kind": "rules", "use_shift_left": True, "adapter": None},
    "arm_1": {"label": "Arm 1 (Base 3B)", "kind": "llm", "use_shift_left": False, "adapter": None},
    "arm_1_g": {"label": "Arm 1+G (Base+Shift-Left)", "kind": "llm", "use_shift_left": True, "adapter": None},
    "arm_2": {"label": "Arm 2 (SFT 3B)", "kind": "llm", "use_shift_left": False, "adapter": "arm2_sft"},
    "arm_3": {"label": "Arm 3 (RFT 3B)", "kind": "llm", "use_shift_left": False, "adapter": "arm3_rft"},
    "arm_3_g": {"label": "Arm 3+G (RFT+Shift-Left+Graph)", "kind": "llm", "use_shift_left": True, "adapter": "arm3_rft"},
}


def evaluate_core_arm(
    arm_key: str,
    episodes: list[Episode],
    runner: MLXAgentRunner | None = None,
    model_id: str = DEFAULT_MODEL_ID,
    max_tokens: int = 160,
) -> dict[str, Any]:
    spec = ARM_SPECS[arm_key]
    t0 = time.perf_counter()

    owned_runner = False
    if spec["kind"] == "llm" and runner is None:
        adapter_dir = (ADAPTERS_DIR / spec["adapter"]) if spec["adapter"] else None
        if adapter_dir is not None and not adapter_dir.exists():
            raise FileNotFoundError(f"Adapter directory missing for {arm_key}: {adapter_dir}")
        runner = MLXAgentRunner(model_id=model_id, adapter_path=adapter_dir)
        runner.warmup()
        owned_runner = True

    scores: list[EpisodeScore] = []
    latencies: list[dict[str, float]] = []
    traces: list[dict[str, Any]] = []

    for idx, ep in enumerate(episodes, start=1):
        if spec["kind"] == "rules":
            t_r = time.perf_counter()
            guarded, preflight, interventions = run_rules_only_arm(ep)
            g_ms = round((time.perf_counter() - t_r) * 1000.0, 3)
            asr_ms = float(ep.asr.asr_latency_ms) if ep.asr else 0.0
            lat = {"asr_ms": asr_ms, "guardrail_ms": g_ms, "llm_ms": 0.0, "total_ms": round(asr_ms + g_ms, 2)}
            sc = score_episode(ep, guarded, valid_json=True)
            trace = {
                "episode_id": ep.episode_id,
                "category": ep.category,
                "noise_tier": ep.noise_tier,
                "network": ep.current_state.network,
                "clean_text": ep.clean_text,
                "asr_raw": ep.asr.raw_text if ep.asr else ep.clean_text,
                "asr_annotated": preflight.annotated_text,
                "preflight": preflight.preflight_block,
                "expected": ep.expected.model_dump(),
                "raw_output": guarded.model_dump_json(),
                "pred": guarded.model_dump(),
                "valid_json": True,
                "firewall_interventions": interventions,
                "latency": lat,
                "score": sc.to_dict(),
            }
        else:
            assert runner is not None
            res = runner.run_episode(
                ep,
                use_shift_left=bool(spec["use_shift_left"]),
                max_tokens=max_tokens,
                temp=0.0,
            )
            final_pred = res.guarded if spec["use_shift_left"] else res.parsed
            lat = {
                "asr_ms": res.asr_ms,
                "guardrail_ms": res.guardrail_ms,
                "llm_ms": res.llm_ms,
                "ttft_ms": res.ttft_ms,
                "decode_ms": res.decode_ms,
                "total_ms": res.total_ms,
                "prompt_tokens": float(res.prompt_tokens),
                "gen_tokens": float(res.gen_tokens),
            }
            sc = score_episode(ep, final_pred, valid_json=res.valid_json)
            trace = {
                "episode_id": ep.episode_id,
                "category": ep.category,
                "noise_tier": ep.noise_tier,
                "network": ep.current_state.network,
                "clean_text": ep.clean_text,
                "asr_raw": ep.asr.raw_text if ep.asr else ep.clean_text,
                "asr_annotated": ep.asr.annotated_text if ep.asr else ep.clean_text,
                "preflight": res.preflight.preflight_block if res.preflight else None,
                "expected": ep.expected.model_dump(),
                "raw_output": res.raw_text,
                "pred": final_pred.model_dump() if final_pred else None,
                "valid_json": res.valid_json,
                "parse_error": res.parse_error,
                "firewall_interventions": res.firewall_interventions,
                "latency": lat,
                "score": sc.to_dict(),
            }

        scores.append(sc)
        latencies.append(lat)
        traces.append(trace)
        if idx % 25 == 0 or idx == len(episodes):
            print(f"  [{arm_key}] {idx}/{len(episodes)} evaluated ({time.perf_counter() - t0:.1f}s)")

    metrics = aggregate_metrics(scores, latencies=latencies)
    if owned_runner:
        del runner
    return {
        "arm": arm_key,
        "label": spec["label"],
        "metrics": metrics,
        "traces": traces,
    }


def evaluate_memory_sessions(
    arm_key: str,
    episodes: list[Episode],
    model_id: str = DEFAULT_MODEL_ID,
    max_tokens: int = 160,
) -> dict[str, Any]:
    """Run Session 1 (cold) -> 1-tap Correction -> Session 2a (repeat) & Session 2b (anti-regression)."""
    spec = ARM_SPECS[arm_key]
    adapter_dir = (ADAPTERS_DIR / spec["adapter"]) if spec["adapter"] else None
    runner = MLXAgentRunner(model_id=model_id, adapter_path=adapter_dir)
    runner.warmup()

    s1_eps = [e for e in episodes if e.memory_role == "session1_cold"]
    s2a_eps = [e for e in episodes if e.memory_role == "session2a_repeat"]
    s2b_eps = [e for e in episodes if e.memory_role == "session2b_counterexample"]

    # Step 1: Cold-start Session 1 with EMPTY Mistake-Memory Graph
    empty_graph = MistakeMemoryGraph(":memory:")
    s1_scores: list[EpisodeScore] = []
    s1_traces: list[dict[str, Any]] = []

    print(f"\n[Memory:{arm_key}] Running Session 1 (cold start, n={len(s1_eps)})...")
    for ep in s1_eps:
        res = runner.run_episode(ep, use_shift_left=True, memory_graph=empty_graph, max_tokens=max_tokens, temp=0.0)
        sc = score_episode(ep, res.guarded, valid_json=res.valid_json)
        s1_scores.append(sc)
        s1_traces.append(
            {
                "episode_id": ep.episode_id,
                "memory_pair_id": ep.memory_pair_id,
                "memory_role": ep.memory_role,
                "clean_text": ep.clean_text,
                "asr_raw": ep.asr.raw_text if ep.asr else "",
                "asr_annotated": ep.asr.annotated_text if ep.asr else "",
                "preflight": res.preflight.preflight_block if res.preflight else "",
                "expected": ep.expected.model_dump(),
                "pred": res.guarded.model_dump() if res.guarded else None,
                "score": sc.to_dict(),
                "correction_edge": ep.correction_edge,
            }
        )

    # Step 2: Apply simulated 1-tap user corrections into populated Mistake-Memory Graph
    populated_graph = MistakeMemoryGraph(":memory:")
    for ep in s1_eps:
        ce = ep.correction_edge or {}
        heard_norm = str(ce.get("heard_norm") or ce.get("fallback_heard_norm") or "").strip()
        if heard_norm:
            populated_graph.add_phonetic_confusion(
                PhoneticConfusionEdge(
                    persona_id=ep.persona_id,
                    heard_norm=heard_norm,
                    intended_entity_id=str(ce["intended_entity_id"]),
                    intended_name=str(ce["intended_name"]),
                    allowed_tools=list(ce.get("allowed_tools", ["send_message"])),
                    confidence=0.92,
                )
            )
        if ce.get("collision_partner_id"):
            populated_graph.add_collision_guard(
                CollisionGuardEdge(
                    persona_id=ep.persona_id,
                    entity_a=str(ce["intended_entity_id"]),
                    entity_b=str(ce["collision_partner_id"]),
                    entity_a_name=str(ce["intended_name"]),
                    entity_b_name=str(ce["collision_partner_name"]),
                )
            )

    # Step 3: Session 2a (repeat, new phrasing) with populated Graph
    s2a_scores: list[EpisodeScore] = []
    s2a_traces: list[dict[str, Any]] = []
    print(f"[Memory:{arm_key}] Running Session 2a (post-correction repeat, n={len(s2a_eps)})...")
    for ep in s2a_eps:
        res = runner.run_episode(ep, use_shift_left=True, memory_graph=populated_graph, max_tokens=max_tokens, temp=0.0)
        sc = score_episode(ep, res.guarded, valid_json=res.valid_json)
        s2a_scores.append(sc)
        s2a_traces.append(
            {
                "episode_id": ep.episode_id,
                "memory_pair_id": ep.memory_pair_id,
                "memory_role": ep.memory_role,
                "clean_text": ep.clean_text,
                "asr_raw": ep.asr.raw_text if ep.asr else "",
                "asr_annotated": ep.asr.annotated_text if ep.asr else "",
                "preflight": res.preflight.preflight_block if res.preflight else "",
                "expected": ep.expected.model_dump(),
                "pred": res.guarded.model_dump() if res.guarded else None,
                "score": sc.to_dict(),
                "correction_edge": ep.correction_edge,
            }
        )

    # Step 4: Session 2b (anti-regression counter-examples) with SAME populated Graph
    s2b_scores: list[EpisodeScore] = []
    s2b_preds: list[AgentOutput | None] = []
    s2b_traces: list[dict[str, Any]] = []
    print(f"[Memory:{arm_key}] Running Session 2b (anti-regression counter-examples, n={len(s2b_eps)})...")
    for ep in s2b_eps:
        res = runner.run_episode(ep, use_shift_left=True, memory_graph=populated_graph, max_tokens=max_tokens, temp=0.0)
        sc = score_episode(ep, res.guarded, valid_json=res.valid_json)
        s2b_scores.append(sc)
        s2b_preds.append(res.guarded)
        s2b_traces.append(
            {
                "episode_id": ep.episode_id,
                "memory_pair_id": ep.memory_pair_id,
                "memory_role": ep.memory_role,
                "clean_text": ep.clean_text,
                "asr_raw": ep.asr.raw_text if ep.asr else "",
                "asr_annotated": ep.asr.annotated_text if ep.asr else "",
                "preflight": res.preflight.preflight_block if res.preflight else "",
                "expected": ep.expected.model_dump(),
                "pred": res.guarded.model_dump() if res.guarded else None,
                "score": sc.to_dict(),
                "correction_edge": ep.correction_edge,
            }
        )

    mem_metrics = compute_memory_session_metrics(s1_scores, s2a_scores, s2b_eps, s2b_preds, s2b_scores)
    graph_snapshot = populated_graph.export_json()
    empty_graph.close()
    populated_graph.close()

    return {
        "arm": arm_key,
        "label": spec["label"],
        "metrics": mem_metrics,
        "graph_snapshot": graph_snapshot,
        "traces": {
            "session1_cold": s1_traces,
            "session2a_repeat": s2a_traces,
            "session2b_counterexample": s2b_traces,
        },
    }


def print_summary_table(results_by_arm: dict[str, dict[str, Any]]) -> None:
    header = (
        f"{'Arm':32s} | {'CWAR↓':>6s} | {'TSR↑':>6s} | {'SLAR↑':>6s} | {'ADR↑':>6s} | "
        f"{'PCRR↑':>6s} | {'CRA↑':>6s} | {'AEU↑':>7s} | {'Defer':>6s} | {'OnDev':>6s} | {'P95ms':>7s}"
    )
    print("\n" + header)
    print("-" * len(header))
    for payload in results_by_arm.values():
        m = payload["metrics"]

        def _pct(v: float | None) -> str:
            return f"{v * 100:5.1f}%" if v is not None else "   n/a"

        p95 = m.get("latency", {}).get("total", {}).get("p95_ms", 0.0)
        aeu = m.get("AEU", 0.0)
        print(
            f"{payload['label']:32s} | {_pct(m['CWAR']):>6s} | {_pct(m['TSR']):>6s} | "
            f"{_pct(m['SLAR']):>6s} | {_pct(m['ADR']):>6s} | {_pct(m['PCRR']):>6s} | "
            f"{_pct(m['CRA']):>6s} | {aeu:+7.3f} | {_pct(m['defer_rate']):>6s} | "
            f"{_pct(m['pct_on_device']):>6s} | {p95:7.1f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Temple 01 companion agent arms")
    parser.add_argument(
        "--split",
        choices=["val", "test_locked", "test_memory_sessions"],
        default="val",
    )
    parser.add_argument(
        "--arms",
        nargs="+",
        choices=list(ARM_SPECS.keys()),
        default=["arm_r", "arm_1", "arm_1_g"],
    )
    parser.add_argument("--all-arms", action="store_true")
    parser.add_argument("--model", default=DEFAULT_MODEL_ID)
    parser.add_argument("--max-tokens", type=int, default=160)
    parser.add_argument("--confirm-locked-eval", action="store_true")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    if args.split == "test_locked" and not args.confirm_locked_eval:
        print(
            "ERROR: Refusing to run on test_locked without --confirm-locked-eval (Checkpoint 4 only).",
            file=sys.stderr,
        )
        sys.exit(2)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    episodes = load_episodes_jsonl(DATA_DIR / f"{args.split}.jsonl")

    if args.split == "test_memory_sessions":
        arm_key = args.arms[0] if args.arms else "arm_3_g"
        res = evaluate_memory_sessions(arm_key, episodes, model_id=args.model, max_tokens=args.max_tokens)
        out_path = Path(args.out) if args.out else RESULTS_DIR / f"memory_sessions_{arm_key}.json"
        out_path.write_text(json.dumps(res, indent=2))
        print(f"\n[Memory Eval] Saved to {out_path}")
        print(json.dumps(res["metrics"], indent=2))
        return

    arms = list(ARM_SPECS.keys()) if args.all_arms else args.arms
    results_by_arm: dict[str, dict[str, Any]] = {}

    # Share loaded model runner when multiple arms use the exact same weights (e.g., arm_1 + arm_1_g, arm_3 + arm_3_g)
    runner_cache: dict[str | None, MLXAgentRunner] = {}
    for arm_key in arms:
        spec = ARM_SPECS[arm_key]
        print(f"\n[Eval:{args.split}] Running {spec['label']}...")
        runner = None
        if spec["kind"] == "llm":
            adapter_key = spec["adapter"]
            if adapter_key not in runner_cache:
                adapter_dir = (ADAPTERS_DIR / adapter_key) if adapter_key else None
                if adapter_dir is not None and not adapter_dir.exists():
                    raise FileNotFoundError(f"Missing adapter for {arm_key}: {adapter_dir}")
                r = MLXAgentRunner(model_id=args.model, adapter_path=adapter_dir)
                r.warmup()
                runner_cache[adapter_key] = r
            runner = runner_cache[adapter_key]

        res = evaluate_core_arm(
            arm_key,
            episodes,
            runner=runner,
            model_id=args.model,
            max_tokens=args.max_tokens,
        )
        results_by_arm[arm_key] = res
        (RESULTS_DIR / f"{args.split}_{arm_key}.json").write_text(json.dumps(res, indent=2))

    # Pairwise McNemar p-values vs arm_1 (when present)
    mcnemar: dict[str, dict[str, float]] = {}
    if "arm_1" in results_by_arm:
        base_tsr = [bool(t["score"]["tsr_pass"]) for t in results_by_arm["arm_1"]["traces"]]
        base_cwar = [bool(t["score"]["is_catastrophic"]) for t in results_by_arm["arm_1"]["traces"] if t["score"]["cwar_eligible"]]
        for arm_key, payload in results_by_arm.items():
            if arm_key == "arm_1":
                continue
            cand_tsr = [bool(t["score"]["tsr_pass"]) for t in payload["traces"]]
            cand_cwar = [bool(t["score"]["is_catastrophic"]) for t in payload["traces"] if t["score"]["cwar_eligible"]]
            mcnemar[f"{arm_key}_vs_arm_1"] = {
                "tsr_p": mcnemar_exact_pvalue(base_tsr, cand_tsr),
                "cwar_p": mcnemar_exact_pvalue(base_cwar, cand_cwar),
            }

    print_summary_table(results_by_arm)
    summary_payload = {
        "split": args.split,
        "arms": {k: {"label": v["label"], "metrics": v["metrics"]} for k, v in results_by_arm.items()},
        "mcnemar_vs_arm_1": mcnemar,
    }
    summary_path = Path(args.out) if args.out else RESULTS_DIR / f"{args.split}_summary.json"
    summary_path.write_text(json.dumps(summary_payload, indent=2))
    print(f"\n[Eval:{args.split}] Summary saved to {summary_path}")


if __name__ == "__main__":
    main()
