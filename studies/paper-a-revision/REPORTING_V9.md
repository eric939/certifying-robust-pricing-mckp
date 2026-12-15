# Reporting addendum for protocol nine, 16 December 2026

Written at about 00:20 CET on 16 December 2026, before any v9 task ran. Protocol eight was in its last pairs and none of its results had been read. The addendum applies PROTOCOL_V9.md with amendments 1–3 (public commit 85653a9). It fixes how the analysis is computed where the protocol leaves details open. It changes no method, instance, limit, prediction or category rule. `report_v9.py` implements it.

## Reference value and outcomes

- Z\* of a pair is the largest exactly checked feasible value returned by any of its three v9 runs. With none, the pair has no Z\*. Every solved claim on it is then unresolved, and the pair cannot enter B.
- A decision is evaluated from the v9 instance file with the standalone verifier's pricing reader. Its exact value must equal the value the run recorded.
- **Solved:** DNC status OPTIMAL, or Gurobi status 2, with an exactly feasible decision. A false claim is a solved run with (Z\* − v)/Z\* > 10⁻⁶.
- **PIPE** is certified when it returns an exactly feasible decision with its interval: H is its exact value, and U is the recorded binary64 upper bound. Its width is w = (U − H)/U. If U is below Z\*, its interval contradicts a known value. This is counted, and the pair's anytime comparison counts as a Gurobi win.

## Gurobi's progress

- From the callback rows (Runtime, kind, best objective, best bound), the proven gap is |bound − best| / |best|. It needs a finite incumbent, with |best| < 10⁹⁹.
- t_MT(g) is the first Runtime at which the gap is at most g. If no row reaches g but the run ended with status 2, t_MT(g) is the run's Runtime for every g ≥ 10⁻⁶. Otherwise g is "not reached".
- At t_MT(10⁻⁴), the incumbent's binary64 objective b is compared with Z\*. If (Z\* − b)/Z\* > 10⁻⁴, it is a false claim at 10⁻⁴. That pair is then not in B for the 10⁻⁴ comparison, and the claim is reported.

## The three comparisons

Each uses the categories A–E, the small-B rule and the least-favourable rule of INTERPRETATION_V8.md, applied with `interpret_v8.category` and `interpret_v8.worst`. Each is computed per band of 8 pairs (n ≤ 500, n ∈ {1000, 2000}, n ≥ 5000) and per n (4 pairs).

1. **DNC vs GRB-MT.** B is the pairs where both are solved and neither is a false claim. The times are DNC's library timer and Gurobi's Runtime.
2. **DNC vs t_MT(10⁻⁴).** B is the pairs where DNC is solved and is not a false claim, and GRB-MT reached 10⁻⁴ without a false claim at 10⁻⁴.
3. **Anytime: PIPE vs t_MT(max(w, 10⁻⁶)).** Every pair of the band counts:
   - PIPE certified and Gurobi reached the gap: the ratio of the times.
   - PIPE certified and Gurobi did not reach the gap: a PIPE win. The ratio uses Gurobi's final Runtime, a lower bound on its time, so it is reported as "not reached".
   - PIPE not certified, or its interval contradicted: a Gurobi win with ratio 0.
   - The small-B rule uses the pairs where PIPE is certified.

## Robustness variants

The category of a comparison is the one least favourable to the faster method under test (DNC or PIPE). It is taken over the variants whose pairs are at least half the band or n. Variant 1 below half gives "not determined".

1. **Protocol clocks.**
2. **End-to-end.**
   - DNC and PIPE: the task duration, from start to finish of the record.
   - GRB-MT: the Java worker's whole-process wall time.
   - For t_MT(g): t_MT(g) plus that process's overhead, wall − Runtime.
3. **Without stalled pairs.** Protocol eight's rule: a run is stalled if its protocol time exceeds its reference by more than 1 s and by more than 50 %.
   - The reference is the library CPU time for DNC and PIPE, and the work units in Gurobi's log for GRB-MT.
   - A pair with a stalled run is left out.
4. **Without uncalm pairs.** A pair is left out if any of its tasks started without calm (`calm` false in `pauses.jsonl`), i.e. with other work above its gate limit, measured from CPU idle just before the task.
   - Protocol eight used the one-minute load before and after each task. That is not used here: after a GRB-MT task the load average includes Gurobi's own threads on all cores.

## Crossover, predictions and agreement

- **Crossover:** for each comparison, the smallest n from which that n and every larger n are in category A or B. "Not determined" counts as neither.
- **Predictions:**
  - P1: band n ≤ 500, comparison 1, in C, D or E.
  - P2: band n ≥ 5000, comparison 1, in A.
  - P3: band n ≥ 5000, comparison 2, in A or B.
  - P4: comparison 3, in A or B in both bands with n ≥ 1000.
  - Each is "met", "not met", or "not determined" (no band it needs is determined against it, but one is not determined).
- **Agreement with v8, at n ∈ {1000, 2000, 5000}.**
  - It compares DNC's and PIPE's results in v8's Panel L and in v9: solved or certified counts, and median library times.
  - It is descriptive, because the instances differ.
- **Online Resource:** every pair where a Gurobi time is below the DNC or PIPE time it is compared with is listed.
