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
