# Protocol v9 — TOP second-revision study (Paper A): scaling and Gurobi at its strongest

Frozen on 15 December 2026 at 16:10 CET, before any v8 result was read. v8 then had 1,845 of 1,950 records. Nothing of v9 has been run, including its resource check. Protocols v1 to v8 and their evidence are unchanged, and v9 writes nothing into them.

v9 evidence will be stored in `/Volumes/LaCie/Archives/Codex/Projects/robust-mckp/Artifacts/paper-a-top-revision-study/<run date>-protocol-v9`.

**Implementation after the freeze.** The implementation is written after this freeze and must implement this text:
- `study/protocol_v9.py`, with the task list as a pure function;
- `study/run_campaign_v9.py`;
- `java/BridgeV9.java`, adapted from v8's bridge, which reads back every solver setting.

It is tested only on instances other than v9's. Any deviation from this text is recorded as a dated amendment at the end of this file, before the run stage.

## Known when this was written

- Protocols one to seven and their results.
- PROTOCOL_V8.md and its two pilot rounds, on instances other than the study's:
  - n = 1000, m = 8: DNC 0.03 s; Gurobi about 18 s;
  - n = 5000, m = 32: DNC 0.97 s; Gurobi did not return before an alarm at 720 s.
- Protocol seven, on mostly small pairs: Gurobi optimal on 19 of 20, median solve 0.21 s.
- The status of the first 195 v8 records (all solved). No v8 time had been read.
- INTERPRETATION_V8.md (commit e577eda in this repository).

The pilot suggests that DNC gains as n·m grows. The grid therefore also covers sizes below Panel L (n = 200, 500), where protocol seven found Gurobi fast. The predictions below can fail, and each is reported as met or not met.

## Why there is a v9

1. **Crossover.** Where does DNC become faster than Gurobi as n grows? Panel L covers n = 1000 to 5000 only.
2. **Strongest competitor.** v8 runs Gurobi on one thread at a relative gap of 10⁻⁶. Does an advantage remain against Gurobi on all cores, and against Gurobi with every parameter at its default (relative gap 10⁻⁴, 100 times looser than DNC's)?
3. **Anytime certificate.** How long does Gurobi need to *prove* a relative gap as small as the width HullRound certifies, compared with HullRound's time?

## Instances

These are new instances from the generator of Panel L (`study/instances.py:generate_base`), with salt 20261218 and panel code 9. Neither has been used before.

| Factor | Values |
|---|---|
| Family | regular, charm (as Panel L) |
| n | 200, 500, 1000, 2000, 5000, 10000, 20000 |
| m | 8, 16, 32 |
| Replicates | 0, 1 |
| Γ | ⌊√n⌋ (as Panel L) |
| Radius | 0.10 (as Panel L) |

That makes 2 × 7 × 3 × 2 = **84 pairs**. Γ, the radius and the families are those of Panel L. None was chosen for this study. The robust model and the radius are those of protocols one and two.

**Resource check.** After the freeze and before the run stage, one check runs on an n = 20000, m = 32 regular instance with salt 20261219, using GRB-MT and a 600 s limit.
- If Gurobi's peak resident memory exceeds 6 GB, or the kernel's memory pressure rises above normal (1) during the check, n = 20000 is removed from the grid before any v9 task runs.
- The decision depends only on memory. The check's times are recorded and disclosed.

## Methods (time limit 600 s for every method)

DNC is not run at a looser tolerance. Every comparison with GRB-DEF is therefore in Gurobi's favour.

| Method | Description |
|---|---|
| DNC | As in v8: library 4.1.0, one thread, relative tolerance 10⁻⁶. |
| PIPE | HullRound with interval records, as in v8. It reports H, U and the certified relative width w = (U − H)/U. |
| GRB-1 | v8's GRB-D, unchanged: Gurobi 14.0.0, compact model of protocol seven, Threads 1, MIPGap 10⁻⁶, MIPGapAbs 0, Seed 0, other parameters at their defaults. |
| GRB-MT | As GRB-1, but with Threads 0 (all 10 cores of the machine). |
| GRB-DEF | Gurobi 14.0.0 on the same model, with every parameter at its default (Threads 0, MIPGap 10⁻⁴), apart from TimeLimit. |

- 84 × 5 = **420 tasks**.
- Every returned decision is checked in exact rational arithmetic, as in v8.
- A callback records each Gurobi run's progress, as (Runtime, best objective, best bound) at every MIP callback. It changes no setting.
- Gurobi's log is kept in full, with licence lines removed as in v8.

## Outcomes

- **Reference value Z\*** of a pair: the largest exactly checked value returned by any v9 method on it.
- **Solved**:
  - an exactly feasible decision with the method's own optimality claim (DNC status OPTIMAL, Gurobi status 2);
  - PIPE is a heuristic and is never "solved".
- **False claim**: solved, but (Z\* − value)/Z\* exceeds the method's tolerance (10⁻⁶; for GRB-DEF, 10⁻⁴).
- **Failure**: time limit, error, kill, or a missing or infeasible decision. Failures count in every denominator.
- **Times**: as in v8. DNC and PIPE use the library's own timer; Gurobi uses its `Runtime`, with whole-process wall time also reported.
- **Time to a proven gap.** From the callback, t_G(g) is the first Runtime at which Gurobi's proven relative gap (best objective − best bound) / best objective is at most g.
  - It is reported for g ∈ {10⁻², 10⁻³, 10⁻⁴} and, for GRB-1 and GRB-MT, also 10⁻⁶.
  - For the anytime comparison, g = max(w, g₀), where w is PIPE's width on the pair and g₀ is the method's own stopping gap (10⁻⁶; for GRB-DEF, 10⁻⁴).
  - A gap never reached is reported as not reached, with the run's time.

## Analysis

1. **Speed.** The categories A–E, the "small B" rule and the four robustness variants are those of INTERPRETATION_V8.md, with v8's stall rule as quoted in the message of commit e577eda. Here they are applied per n (12 pairs each) to three comparisons:
   - DNC vs GRB-1;
   - DNC vs GRB-MT;
   - DNC vs GRB-DEF.

   B is the set of pairs where both methods are solved and neither is a false claim. Reliability (solved counts, failures and false claims) is reported separately.
2. **Crossover**, against each Gurobi method: the smallest n from which that n and every larger n are in category A or B. If there is none, this is stated.
3. **Anytime.** PIPE's time is compared with t_G(max(w, g₀)) for each Gurobi method, with the same categories, per n. A gap not reached counts as a pair PIPE wins, and is reported in a separate count.
4. **Agreement with v8.** At n ∈ {1000, 2000, 5000}, v9 overlaps v8's Panel L.
   - Claims about the study's instances come from v8.
   - Where v8 and v9 disagree on a category at the same n, both are reported, and the text uses the one less favourable to DNC.

## Predictions, fixed now

| | Prediction |
|---|---|
| P1 | n ≤ 500: DNC vs GRB-1 is in category C, D or E (Gurobi not beaten). |
| P2 | n ≥ 5000: DNC is in category A against GRB-1 and against GRB-MT. |
| P3 | n ≥ 5000: DNC is in category A or B against GRB-DEF, despite Gurobi's looser gap. |
| P4 | n ≥ 1000: PIPE is in category A or B against every Gurobi method on time to the certified width. |

## Execution

- v9 starts only after the run stage of v8 and all stages of v6 have finished. It runs through the storage-guard runner, at `nice -n 10`.
- **Order.** One task at a time, never in parallel, so that the multi-threaded methods use the whole machine.
  - Pairs run in increasing n·m, with ties in seeded random order (`SEED_V9 = 20261218`).
  - Within a pair, the order of methods is seeded and random.
  - Each method runs in a fresh subprocess, killed at the limit + 300 s.
- **Gate.** The same as v8's for DNC, PIPE and GRB-1. For GRB-MT and GRB-DEF the condition is stricter:
  - other load at most 1.0 and memory pressure normal;
  - the run waits at most 6 h, and a task started without calm is flagged in `pauses.jsonl`.
- Every planned task keeps exactly one record. No task is rerun, and no instance or method is added.

## Reporting

- Every result is reported whatever it shows, in an Online Resource:
  - P1–P4 marked met or not met;
  - every task where a Gurobi method wins;
  - the categories per n and method, and the crossover.
- The main text reports the crossover and the categories at the largest n, with the wording rules of INTERPRETATION_V8.md.
- v9 is described as designed before v8's results were read, and after the pilots and protocol seven.

## What v9 cannot show

- One machine (Apple M4: 4 performance and 6 efficiency cores, 16 GB), shared with other work, and one run per task.
- Two generator families, with Γ and the radius of Panel L only.
- One MILP formulation.
- Gurobi is not tuned beyond its defaults. A tuned Gurobi could do better.

## Amendments

None.
