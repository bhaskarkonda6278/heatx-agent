"""Tool-using engineering agent with an optional physics-verifier gate.

Modes
-----
no_tools        the model reasons in text and submits an answer.
tools           the model gets the calculator tools.
tools_verifier  calculators + the verifier; ``submit_answer`` is *gated*:
                a feasible answer whose design fails a physics check is
                bounced back with the failing checks (up to MAX_REJECTIONS).

Providers
---------
anthropic       Claude via the official ``anthropic`` SDK (default).
openai_compat   any OpenAI-compatible endpoint, e.g. a local Ollama server.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field

from .tools import run_tool, tools_for_mode
from .verifier import verify

MAX_TURNS = 20
MAX_REJECTIONS = 3

SYSTEM_PROMPT = """You are a process-engineering assistant working with a plant engineer.
Solve the heat-transfer or fluid-flow problem you are given.

Rules:
- Work in SI internally (temperatures in degC). Convert every given value explicitly; never assume a unit.
- Use the calculator tools for every number you report; do not do arithmetic in your head when a tool exists.
- If the specification is physically impossible (temperature cross, duty above the thermodynamic
  maximum, a single shell that cannot reach the duty, ...), do not force a number: submit feasible=false
  with the reason.
- Finish by calling submit_answer exactly once. Report the requested keys in the units named in the
  question, and include the full design state in SI.
"""


@dataclass
class RunResult:
    answer: dict | None = None
    tool_calls: list = field(default_factory=list)
    rejections: int = 0
    turns: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    seconds: float = 0.0
    error: str | None = None
    final_verifier: dict | None = None


class _Gate:
    """Implements submit_answer semantics shared by both providers."""

    def __init__(self, mode: str):
        self.mode = mode
        self.rejections = 0

    def submit(self, args: dict) -> tuple[bool, str, dict | None]:
        """Return (accepted, tool_result_text, verifier_report)."""
        if not args.get("feasible", True):
            return True, json.dumps({"status": "accepted"}), None
        if self.mode != "tools_verifier":
            rep = verify(args.get("design") or {}).as_dict() if args.get("design") else None
            return True, json.dumps({"status": "accepted"}), rep
        rep = verify(args.get("design") or {})
        if rep.ok or self.rejections >= MAX_REJECTIONS:
            return True, json.dumps({"status": "accepted"}), rep.as_dict()
        self.rejections += 1
        return False, json.dumps({
            "status": "rejected by physics verifier; fix the design and resubmit",
            "failed_checks": rep.failures(),
        }), rep.as_dict()


# --------------------------------------------------------------------- Claude
def _run_anthropic(prompt: str, mode: str, model: str, effort: str) -> RunResult:
    import anthropic

    client = anthropic.Anthropic()
    tools = [dict(t) for t in tools_for_mode(mode)]
    messages = [{"role": "user", "content": prompt}]
    res, gate, t0 = RunResult(), _Gate(mode), time.time()
    for _ in range(MAX_TURNS):
        res.turns += 1
        resp = client.beta.messages.create(
            model=model,
            max_tokens=16000,
            system=SYSTEM_PROMPT,
            tools=tools,
            messages=messages,
            thinking={"type": "adaptive"},
            output_config={"effort": effort},
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        )
        res.input_tokens += resp.usage.input_tokens
        res.output_tokens += resp.usage.output_tokens
        if resp.stop_reason == "refusal":
            res.error = "refusal"
            break
        messages.append({"role": "assistant", "content": resp.content})
        uses = [b for b in resp.content if b.type == "tool_use"]
        if not uses:
            messages.append({"role": "user", "content": "Please finish by calling submit_answer."})
            continue
        results, done = [], False
        for b in uses:
            args = b.input if isinstance(b.input, dict) else json.loads(b.input)
            if b.name == "submit_answer":
                ok, text, rep = gate.submit(args)
                if ok:
                    res.answer, res.final_verifier, done = args, rep, True
                results.append({"type": "tool_result", "tool_use_id": b.id, "content": text})
            else:
                res.tool_calls.append(b.name)
                results.append({"type": "tool_result", "tool_use_id": b.id, "content": run_tool(b.name, args)})
        messages.append({"role": "user", "content": results})
        if done:
            break
    res.rejections = gate.rejections
    res.seconds = time.time() - t0
    if res.answer is None and res.error is None:
        res.error = "no answer within turn limit"
    return res


# ---------------------------------------------------------- OpenAI-compatible
def _run_openai_compat(prompt: str, mode: str, model: str, base_url: str) -> RunResult:
    from openai import OpenAI  # local models served by Ollama / vLLM / llama.cpp

    client = OpenAI(base_url=base_url, api_key=os.environ.get("OPENAI_API_KEY", "ollama"))
    tools = [{"type": "function", "function": {"name": t["name"], "description": t["description"],
                                               "parameters": t["input_schema"]}} for t in tools_for_mode(mode)]
    messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": prompt}]
    res, gate, t0 = RunResult(), _Gate(mode), time.time()
    for _ in range(MAX_TURNS):
        res.turns += 1
        resp = client.chat.completions.create(model=model, messages=messages, tools=tools, temperature=0)
        if resp.usage:
            res.input_tokens += resp.usage.prompt_tokens
            res.output_tokens += resp.usage.completion_tokens
        msg = resp.choices[0].message
        messages.append(msg.model_dump(exclude_none=True))
        if not msg.tool_calls:
            messages.append({"role": "user", "content": "Please finish by calling the submit_answer tool."})
            continue
        done = False
        for tc in msg.tool_calls:
            try:
                args = json.loads(tc.function.arguments or "{}")
            except json.JSONDecodeError:
                messages.append({"role": "tool", "tool_call_id": tc.id, "content": '{"error":"invalid JSON arguments"}'})
                continue
            if tc.function.name == "submit_answer":
                ok, text, rep = gate.submit(args)
                if ok:
                    res.answer, res.final_verifier, done = args, rep, True
            else:
                res.tool_calls.append(tc.function.name)
                text = run_tool(tc.function.name, args)
            messages.append({"role": "tool", "tool_call_id": tc.id, "content": text})
        if done:
            break
    res.rejections = gate.rejections
    res.seconds = time.time() - t0
    if res.answer is None:
        res.error = "no answer within turn limit"
    return res


def run_agent(prompt: str, mode: str = "tools_verifier", provider: str = "anthropic",
              model: str = "claude-opus-5-5", effort: str = "medium",
              base_url: str = "http://localhost:11434/v1") -> RunResult:
    try:
        if provider == "anthropic":
            return _run_anthropic(prompt, mode, model, effort)
        if provider == "openai_compat":
            return _run_openai_compat(prompt, mode, model, base_url)
        raise ValueError(f"unknown provider {provider}")
    except Exception as e:  # keep the eval running; the error is recorded per case
        r = RunResult()
        r.error = f"{type(e).__name__}: {e}"
        return r
