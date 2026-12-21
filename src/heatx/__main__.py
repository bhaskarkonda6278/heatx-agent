"""Ask the agent one question:  python -m heatx "Size a counterflow exchanger to ..." """
import argparse
import json

from .agent import run_agent

ap = argparse.ArgumentParser(prog="heatx")
ap.add_argument("question")
ap.add_argument("--mode", default="tools_verifier", choices=["no_tools", "tools", "tools_verifier"])
ap.add_argument("--provider", default="anthropic", choices=["anthropic", "openai_compat"])
ap.add_argument("--model", default="claude-opus-5-5")
ap.add_argument("--base-url", default="http://localhost:11434/v1")
a = ap.parse_args()
r = run_agent(a.question, mode=a.mode, provider=a.provider, model=a.model, base_url=a.base_url)
print(json.dumps({"answer": r.answer, "tool_calls": r.tool_calls, "verifier_bounces": r.rejections,
                  "verifier": r.final_verifier, "error": r.error}, indent=2))
