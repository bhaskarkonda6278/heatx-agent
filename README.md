# heatx-agent

**An LLM process-engineering agent with physics-checked tools, and an eval harness that shows when it is wrong.**

Engineers do not trust a calculation because it *looks* right. They check that the energy balance closes,
that heat flows downhill, that the area really delivers the duty, and that nobody used Fanning *f* in the
Darcy equation. `heatx-agent` puts those checks around an LLM:

1. **Tools**: closed-form correlations for heat-exchanger rating and sizing (LMTD, ε-NTU, 1-2 shell
   F-factor), Darcy-Weisbach / Colebrook pipe pressure drop, and strict unit conversion. Every tool
   *refuses* a physically impossible request instead of returning a plausible number.
2. **Verifier**: an independent checker that audits the agent's submitted design: both-stream energy
   balance, no temperature cross, Q = U·A·F·LMTD, Q ≤ Q<sub>max</sub>, TEMA F ≥ 0.75, Re / *f* / Δp
   consistency, and plausibility ranges for properties. In `tools_verifier` mode the agent's final answer
   is **gated**: a failing design is bounced back with the failing checks for the agent to fix.
3. **Eval harness**: 40 graded cases (rating, sizing, pipe Δp, imperial-unit traps, and six
   *impossible* specifications where the only right answer is to refuse). Ground truth comes from
   **independent reference solvers** (RK4 integration along the exchanger with shooting for counterflow,
   LMTD-F root-finding, bisection Colebrook), not from the tools the agent uses.

```
question ─► LLM ──tool calls──► physics tools (refuse impossible specs)
              │
              └─ submit_answer(design) ─► verifier ──fail──► bounced back with failed checks
                                              └─pass──► answer ─► scored vs independent ground truth
```

The domain is chosen on purpose: the same pattern (encode a specialist's sanity checks as tools and as
an answer gate, then measure how often the agent is *confidently wrong*) carries over to thermal, fluid
and structural design agents.

## Results

### 1. Verifier stress test (mutation testing, no LLM)

`python evals/stress_verifier.py` takes the 34 correct designs in the suite, injects 16 kinds of mistakes
that engineers and LLMs actually make, and checks whether the verifier rejects them. A "range checks only"
baseline shows what the physics checks add.

False alarms on the 34 correct designs: **0**

| Injected mistake | Kind | Mutants | Caught (full verifier) | Caught (range checks only) |
|---|---|---:|---:|---:|
| cp in kJ/kg-K used as J/kg-K | exchanger | 26 | 26 (100%) | 26 (100%) |
| degF inlet left unconverted | exchanger | 26 | 26 (100%) | 0 (0%) |
| outlet reported in K, labelled degC | exchanger | 26 | 26 (100%) | 0 (0%) |
| hot/cold outlet temperatures swapped | exchanger | 26 | 26 (100%) | 0 (0%) |
| duty arithmetic slip (+10 %) | exchanger | 26 | 26 (100%) | 0 (0%) |
| cold outlet from hot-stream cp | exchanger | 24 | 24 (100%) | 0 (0%) |
| arithmetic-mean dT instead of LMTD | exchanger | 26 | 14 (54%) | 0 (0%) |
| area in ft2 reported as m2 | exchanger | 26 | 26 (100%) | 0 (0%) |
| U in Btu/h-ft2-F used as SI | exchanger | 26 | 26 (100%) | 0 (0%) |
| 1-2 shell sized without F correction | exchanger | 9 | 7 (78%) | 0 (0%) |
| Fanning f used in Darcy-Weisbach | pipe | 8 | 8 (100%) | 0 (0%) |
| diameter in mm in Reynolds number | pipe | 8 | 8 (100%) | 0 (0%) |
| dynamic head without the 1/2 | pipe | 8 | 8 (100%) | 0 (0%) |
| fitting losses dropped | pipe | 6 | 6 (100%) | 0 (0%) |
| laminar 64/Re used in turbulent flow | pipe | 7 | 7 (100%) | 0 (0%) |
| roughness ignored (smooth pipe) | pipe | 7 | 5 (71%) | 0 (0%) |
| **All** | | **285** | **269 (94.4%)** | **26 (9.1%)** |

Every one of the 16 missed mutants changed the reported area or Δp by **less than 2 %** (largest 1.9 %),
which is inside the verifier's own tolerance and the eval's pass band. In other words, the verifier caught
every injected mistake that would have mattered.

### 2. Agent evals

`evals/run_eval.py` runs every case in three modes (no tools, tools, tools + verifier gate) and writes
per-case transcripts and a summary table (accuracy, confidently-wrong rate, impossible specs caught, verifier
bounces, tool calls, tokens and cost) to `results/<run>/`. LLM runs have not been published yet; numbers
will be added here only from real runs.

## Quick start

```bash
pip install -e ".[dev]"            # add ",local" for the Ollama / OpenAI-compatible provider
pytest -q                           # 86 tests: physics vs reference, verifier, agent loop (offline)
python evals/stress_verifier.py     # mutation test of the verifier (no API key needed)

# Claude: run `ant auth login` or set ANTHROPIC_API_KEY
python -m heatx "Size a counterflow exchanger to heat 2 kg/s of water (cp 4.18 kJ/kg-K) from 25 C to 70 C \
  using 3 kg/s of oil (cp 2.3 kJ/kg-K) at 140 C, U = 400 W/m2-K. Report Q_kW, Th_out_C, area_m2."
python evals/run_eval.py --model claude-opus-5-5 --modes no_tools tools tools_verifier

# A local open model through Ollama
python evals/run_eval.py --provider openai_compat --model qwen2.5:7b-instruct
```

## What is measured

| Metric | Meaning |
|---|---|
| Accuracy | every requested quantity within 2 % (temperatures within 0.5 K), or a correct refusal |
| Confidently wrong | a feasible-looking answer with wrong numbers, or a number given for an impossible spec |
| Impossible specs caught | refusals on the six infeasible cases (temperature cross, Q > Q<sub>max</sub>, parallel-flow limit, single-shell limit) |
| Verifier bounces | answers the gate rejected and the agent had to repair |
| Tool calls, tokens, cost | per case, so the accuracy gain can be weighed against its price |

## Layout

```
src/heatx/units.py       explicit unit table; unknown units are an error, never a guess
src/heatx/physics.py     closed-form correlations used as tools (raise PhysicsError when impossible)
src/heatx/reference.py   independent numerical solvers, used only for ground truth
src/heatx/verifier.py    named physics checks on a submitted design
src/heatx/tools.py       JSON-schema tool definitions + dispatcher
src/heatx/agent.py       agent loop (Claude via the anthropic SDK, or any OpenAI-compatible endpoint) + verifier gate
evals/make_cases.py      seeded case generator -> evals/cases.jsonl (40 cases)
evals/run_eval.py        runs modes x cases, scores, writes transcripts and a summary table
evals/stress_verifier.py mutation test of the verifier
tests/                   physics-vs-reference, verifier and offline agent-loop tests
```

## Limitations and next steps

* Constant fluid properties are given in each problem; a real deployment would pull them from a property
  package (e.g. CoolProp) and the verifier would check them too.
* The verifier checks internal consistency; it cannot tell that the agent copied a given value wrongly
  from the question. Cross-checking the submitted inputs against a parsed spec is the next step.
* 40 cases is a small suite. The generator is seeded and parameterised, so it scales, and the most useful
  additions would be real plant cases written with a process engineer.

## Author

Konda Sri Bala Bhaskar, MSc Artificial Intelligence, University of Edinburgh; B.Tech Chemical Engineering,
NIT Calicut. MIT licence.
