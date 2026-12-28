"""Unified Apple Silicon MLX runner for Qwen2.5-3B-Instruct-4bit with honest TTFT/decode timing."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from temple_eval.guardrails import PreflightResult, apply_execution_firewall, run_phonetic_preflight
from temple_eval.memory_graph import MistakeMemoryGraph
from temple_eval.prompts import build_messages, parse_agent_output
from temple_eval.schema import AgentOutput, Episode

DEFAULT_MODEL_ID = "mlx-community/Qwen2.5-3B-Instruct-4bit"


@dataclass
class InferenceResult:
    raw_text: str
    parsed: AgentOutput | None
    valid_json: bool
    parse_error: str | None
    guarded: AgentOutput | None
    firewall_interventions: list[str]
    preflight: PreflightResult | None
    asr_ms: float
    guardrail_ms: float
    ttft_ms: float
    decode_ms: float
    llm_ms: float
    total_ms: float
    prompt_tokens: int
    gen_tokens: int


class MLXAgentRunner:
    """Loads a local 4-bit MLX model (optionally with a LoRA adapter) and runs timed inference."""

    def __init__(
        self,
        model_id: str = DEFAULT_MODEL_ID,
        adapter_path: str | Path | None = None,
    ) -> None:
        import mlx_lm

        self.model_id = model_id
        self.adapter_path = str(adapter_path) if adapter_path is not None else None
        self.model, self.tokenizer = mlx_lm.load(
            self.model_id,
            adapter_path=self.adapter_path,
        )
        self._warmed_up = False

    def warmup(self) -> None:
        """Run a short 8-token warmup pass so steady-state latencies exclude Metal shader compilation."""
        if self._warmed_up:
            return
        pad = "Contacts: A(lead:topic); B(friend:topic). " * 12
        self.generate_raw(
            [{"role": "system", "content": pad}, {"role": "user", "content": 'Reply with {"ok": true}'}],
            max_tokens=16,
            temp=0.0,
        )
        self._warmed_up = True

    def generate_raw(
        self,
        messages: list[dict[str, str]],
        max_tokens: int = 160,
        temp: float = 0.0,
        top_p: float = 0.9,
    ) -> dict[str, Any]:
        import mlx_lm
        from mlx_lm.sample_utils import make_sampler

        prompt = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        sampler = make_sampler(temp=temp, top_p=top_p if temp > 0.0 else 0.0)

        t0 = time.perf_counter()
        t_first: float | None = None
        chunks: list[str] = []
        prompt_tokens = 0
        gen_tokens = 0

        for resp in mlx_lm.stream_generate(
            self.model,
            self.tokenizer,
            prompt=prompt,
            max_tokens=max_tokens,
            sampler=sampler,
        ):
            if t_first is None:
                t_first = time.perf_counter()
            chunks.append(resp.text)
            prompt_tokens = int(getattr(resp, "prompt_tokens", prompt_tokens))
            gen_tokens = int(getattr(resp, "generation_tokens", gen_tokens + 1))

        t_end = time.perf_counter()
        ttft_ms = ((t_first - t0) * 1000.0) if t_first is not None else ((t_end - t0) * 1000.0)
        total_llm_ms = (t_end - t0) * 1000.0
        decode_ms = max(0.0, total_llm_ms - ttft_ms)

        return {
            "text": "".join(chunks).strip(),
            "ttft_ms": round(ttft_ms, 2),
            "decode_ms": round(decode_ms, 2),
            "llm_ms": round(total_llm_ms, 2),
            "prompt_tokens": prompt_tokens,
            "gen_tokens": gen_tokens,
        }

    def run_episode(
        self,
        episode: Episode,
        use_shift_left: bool = False,
        memory_graph: MistakeMemoryGraph | None = None,
        max_tokens: int = 160,
        temp: float = 0.0,
    ) -> InferenceResult:
        """Run a single episode with optional 3-Stage Shift-Left Stack + Mistake-Memory Graph."""
        asr_ms = float(episode.asr.asr_latency_ms) if episode.asr else 0.0
        preflight: PreflightResult | None = None
        guardrail_ms = 0.0

        if use_shift_left:
            preflight = run_phonetic_preflight(episode, memory_graph=memory_graph)
            guardrail_ms += preflight.latency_ms

        messages = build_messages(episode, preflight=preflight, use_shift_left=use_shift_left)
        gen = self.generate_raw(messages, max_tokens=max_tokens, temp=temp)
        parsed, valid_json, parse_err = parse_agent_output(gen["text"])

        guarded = parsed
        interventions: list[str] = []
        if use_shift_left and valid_json and parsed is not None:
            t_fw = time.perf_counter()
            guarded, interventions = apply_execution_firewall(
                parsed,
                episode,
                preflight=preflight,
                memory_graph=memory_graph,
            )
            guardrail_ms += (time.perf_counter() - t_fw) * 1000.0

        guardrail_ms = round(guardrail_ms, 3)
        total_ms = round(asr_ms + guardrail_ms + gen["llm_ms"], 2)

        return InferenceResult(
            raw_text=gen["text"],
            parsed=parsed,
            valid_json=valid_json,
            parse_error=parse_err,
            guarded=guarded,
            firewall_interventions=interventions,
            preflight=preflight,
            asr_ms=round(asr_ms, 2),
            guardrail_ms=guardrail_ms,
            ttft_ms=gen["ttft_ms"],
            decode_ms=gen["decode_ms"],
            llm_ms=gen["llm_ms"],
            total_ms=total_ms,
            prompt_tokens=gen["prompt_tokens"],
            gen_tokens=gen["gen_tokens"],
        )
