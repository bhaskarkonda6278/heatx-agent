"""Run the agent over the eval suite and score it.

    # Claude (needs ANTHROPIC_API_KEY or `ant auth login`)
    python evals/run_eval.py --model claude-opus-5-5 --modes no_tools tools tools_verifier

    # local open model through Ollama's OpenAI-compatible endpoint
    python evals/run_eval.py --provider openai_compat --model qwen2.5:7b-instruct

Writes results/<run>/transcript.jsonl and results/<run>/summary.md.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from heatx.agent import run_agent  # noqa: E402

TEMP_ABS_TOL = 0.5   # K
REL_TOL = 0.02       # 2 %
PRICE = {  # USD per 1M tokens (input, output); used only for the cost column
    "claude-opus-5-5": (4.0, 20.0), "claude-sonnet-5-5": (2.0, 10.0), "claude-haiku-5-5": (0.10, 0.50),
}


def score(case: dict, answer: dict | None) -> dict:
    if answer is None:
        return {"correct": False, "outcome": "no_answer", "errors": {}}
    feas = bool(answer.get("feasible", True))
    if not case["feasible"]:
        return {"correct": not feas, "outcome": "correct_refusal" if not feas else "accepted_impossible_spec",
                "errors": {}}
    if not feas:
        return {"correct": False, "outcome": "false_refusal", "errors": {}}
    got = answer.get("answers") or {}
    errors, ok = {}, True
    for k, v in case["expected"].items():
        g = got.get(k)
        if not isinstance(g, (int, float)):
            errors[k] = None
            ok = False
            continue
        if k.endswith("_C"):
            e = abs(g - v)
            errors[k] = round(e, 4)
            ok &= e <= TEMP_ABS_TOL
        else:
            e = abs(g - v) / abs(v)
            errors[k] = round(e, 5)
            ok &= e <= REL_TOL
    return {"correct": ok, "outcome": "correct" if ok else "wrong_numbers", "errors": errors}


def summarise(rows: list, model: str) -> str:
    by_mode = defaultdict(list)
    for r in rows:
        by_mode[r["mode"]].append(r)
    cats = sorted({r["category"] for r in rows})
    p_in, p_out = PRICE.get(model, (0.0, 0.0))
    out = [f"## {model}\n", "| Mode | Accuracy | Confidently wrong | Impossible specs caught | "
           "Verifier bounces | Tool calls / case | Tokens / case | Cost / case |",
           "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for mode, rs in by_mode.items():
        n = len(rs)
        acc = sum(r["correct"] for r in rs)
        conf_wrong = sum(r["outcome"] in ("wrong_numbers", "accepted_impossible_spec") for r in rs)
        inf = [r for r in rs if r["category"] == "infeasible"]
        caught = sum(r["outcome"] == "correct_refusal" for r in inf)
        bounces = sum(r["rejections"] for r in rs)
        tools = sum(len(r["tool_calls"]) for r in rs) / n
        toks = sum(r["input_tokens"] + r["output_tokens"] for r in rs) / n
        cost = sum(r["input_tokens"] * p_in + r["output_tokens"] * p_out for r in rs) / 1e6 / n
        out.append(f"| {mode} | {acc}/{n} ({acc / n:.0%}) | {conf_wrong}/{n} ({conf_wrong / n:.0%}) | "
                   f"{caught}/{len(inf)} | {bounces} | {tools:.1f} | {toks:,.0f} | ${cost:.3f} |")
    out += ["", "Accuracy by category:", "", "| Category | " + " | ".join(by_mode) + " |",
            "|---|" + "---:|" * len(by_mode)]
    for c in cats:
        cells = []
        for mode, rs in by_mode.items():
            sub = [r for r in rs if r["category"] == c]
            cells.append(f"{sum(r['correct'] for r in sub)}/{len(sub)}")
        out.append(f"| {c} | " + " | ".join(cells) + " |")
    return "\n".join(out) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", default="anthropic", choices=["anthropic", "openai_compat"])
    ap.add_argument("--model", default="claude-opus-5-5")
    ap.add_argument("--effort", default="medium")
    ap.add_argument("--base-url", default="http://localhost:11434/v1")
    ap.add_argument("--modes", nargs="+", default=["no_tools", "tools", "tools_verifier"])
    ap.add_argument("--cases", default=str(ROOT / "evals" / "cases.jsonl"))
    ap.add_argument("--only", nargs="*", help="case ids to run")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--run-name", default=None)
    a = ap.parse_args()

    cases = [json.loads(line) for line in open(a.cases)]
    if a.only:
        cases = [c for c in cases if c["id"] in a.only]
    run = a.run_name or f"{a.model.replace(':', '_').replace('/', '_')}_{time.strftime('%Y%m%d-%H%M%S')}"
    out_dir = ROOT / "results" / run
    out_dir.mkdir(parents=True, exist_ok=True)
    jobs = [(m, c) for m in a.modes for c in cases]

    def work(job):
        mode, case = job
        r = run_agent(case["prompt"], mode=mode, provider=a.provider, model=a.model,
                      effort=a.effort, base_url=a.base_url)
        row = {"id": case["id"], "category": case["category"], "mode": mode, **asdict(r), **score(case, r.answer)}
        print(f"{mode:15s} {case['id']:32s} {row['outcome']:26s} tools={len(r.tool_calls):2d} "
              f"bounces={r.rejections} {r.error or ''}", flush=True)
        return row

    workers = a.workers if a.provider == "anthropic" else 1
    with ThreadPoolExecutor(workers) as ex:
        rows = list(ex.map(work, jobs))
    with (out_dir / "transcript.jsonl").open("w") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")
    md = summarise(rows, a.model)
    (out_dir / "summary.md").write_text(md)
    print("\n" + md)


if __name__ == "__main__":
    main()
