"""Offline tests of the agent loop and scoring, with a scripted fake Claude client."""
import json
import sys
import types
from pathlib import Path
from types import SimpleNamespace as NS

sys.path.insert(0, str(Path(__file__).parents[1] / "evals"))

from heatx import agent  # noqa: E402
from run_eval import score  # noqa: E402

CASES = {c["id"]: c for c in map(json.loads, (Path(__file__).parents[1] / "evals" / "cases.jsonl").open())}


def _fake_client(script):
    calls = iter(script)

    class Msgs:
        def create(self, **kw):
            blocks = next(calls)
            content = [NS(type="tool_use", id=f"t{i}", name=n, input=a) for i, (n, a) in enumerate(blocks)]
            return NS(content=content, stop_reason="tool_use", usage=NS(input_tokens=10, output_tokens=5))

    return lambda: NS(beta=NS(messages=Msgs()))


def test_verifier_gate_bounces_bad_design_then_accepts(monkeypatch):
    case = CASES["size_counterflow_0"]
    good = case["design"]
    bad = json.loads(json.dumps(good))
    bad["area_m2"] *= 1.3
    ans = lambda d: {"feasible": True, "design": d,
                     "answers": {"Q_kW": good["Q_W"] / 1e3, "Th_out_C": good["hot"]["T_out_C"], "area_m2": d["area_m2"]}}
    script = [[("convert_units", {"value": 1, "unit": "kW"})], [("submit_answer", ans(bad))], [("submit_answer", ans(good))]]
    monkeypatch.setitem(sys.modules, "anthropic", types.SimpleNamespace(Anthropic=_fake_client(script)))
    r = agent.run_agent(case["prompt"], mode="tools_verifier")
    assert r.error is None and r.rejections == 1 and r.tool_calls == ["convert_units"]
    assert score(case, r.answer)["correct"]


def test_tools_mode_accepts_bad_design_without_gate(monkeypatch):
    case = CASES["size_counterflow_0"]
    bad = json.loads(json.dumps(case["design"]))
    bad["area_m2"] *= 1.3
    script = [[("submit_answer", {"feasible": True, "design": bad, "answers": {"area_m2": bad["area_m2"]}})]]
    monkeypatch.setitem(sys.modules, "anthropic", types.SimpleNamespace(Anthropic=_fake_client(script)))
    r = agent.run_agent(case["prompt"], mode="tools")
    assert r.rejections == 0 and r.final_verifier["passed"] is False
    assert score(case, r.answer)["outcome"] == "wrong_numbers"


def test_scoring_infeasible():
    case = CASES["infeasible_shell_cross"]
    assert score(case, {"feasible": False, "reason": "F"})["outcome"] == "correct_refusal"
    assert score(case, {"feasible": True, "answers": {}})["outcome"] == "accepted_impossible_spec"
