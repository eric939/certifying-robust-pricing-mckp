# Protocol v10 — TOP second-revision study (Paper A): Panel L on a quiet machine, two Gurobi models

Frozen on 22 December 2026, before any v10 task was run. Protocols v1 to v9 and their evidence are unchanged, and v10 writes nothing into them.

**Implementation.** `study/protocol_v10.py` (the task list as a pure function), `study/gurobi_v10.py`, `study/run_task_v10.py`, `study/run_campaign_v10.py` and `study/report_v10.py`. They were written with this text and tested only on instances other than v10's (salt 20261222). Their SHA-256 digests are in the message of the commit that publishes this file. Any deviation from this text is recorded as a dated amendment at the end of this file, before the run stage, or is reported as a deviation with the results.

## Known when this was written

All results of protocols one to nine, in particular:

- Protocol eight, Panel L (54 pairs, one thread, 600 s): Gurobi on the compact model did not finish on 20 pairs with either setting, all with n = 5000 or (n, m) = (2000, 32). Thirty of the 40 runs had not returned when the harness stopped them at 840 s, with logs ending at the root node. The threshold DnC met its stopping test on all 54. On the 34 jointly solved pairs DnC was end to end a median 17 times faster.
- That campaign ran up to three pairs at once, on a machine shared with other work. Other load exceeded three on 42 of the 54 pairs. Gurobi's model had no upper bounds on the protection variables θ and π; the HiGHS model of protocol one had them, and HiGHS had solved 18 of those 20 pairs within 600 s there.
- Protocol nine (ten threads, new pairs, a calm gate): Gurobi did not finish on 10 of 24 pairs, all with n ≥ 5000 or (n, m) = (2000, 32).
- An audit of the manuscript on 22 December 2026 named the confounding of size, load and formulation as the main weakness of the speed claim. v10 was designed in response.

No v10 instance is new: the outcomes of both DnC and the first Gurobi method on these pairs under protocol eight are known. The second Gurobi model has not been run on any of them.

## Questions

1. **Host conditions.** Does single-threaded Gurobi on the compact model of protocol eight still not finish on these pairs when nothing else runs on the machine?
2. **Formulation.** Does it finish when θ and π carry the redundant upper bounds that the HiGHS model had?
3. **Speed.** On a quiet machine, how do the threshold DnC and Gurobi compare on Panel L under the rule of INTERPRETATION_V8.md?

## Instances

The 54 pairs of Panel L of protocol one (families regular and charm; n ∈ {1000, 2000, 5000}; m ∈ {8, 16, 32}; three replicates; Γ = ⌊√n⌋; radius 0.10), read from the sealed evidence of protocol one. Each file's SHA-256 is checked against that evidence's manifest at the freeze. No pair is selected or excluded.

## Methods (one thread, time limit 600 s for every method)

| Method | Description |
|---|---|
| DNC | Threshold DnC, exactly as in protocol eight: the working-tree library (its files are hashed at the freeze and compared with those frozen for protocol nine), relative tolerance 10⁻⁶, untimed warm-up, the library's own timer. |
| GRB-1 | Protocol eight's GRB-D: Gurobi 14.0.0 on the compact model of protocol seven, byte-identical LP text, Threads 1, MIPGap 10⁻⁶, MIPGapAbs 0, Seed 0, other parameters at their defaults, JVM flags and `gurobi.env` as there. It runs through the bridge of protocol nine (`java/BridgeV9.java`, variant 1), which differs from protocol eight's only by a callback that reads progress, the full log and the list of changed parameters. |
| GRB-1B | As GRB-1, with one change to the LP text: a `Bounds` section with θ ≤ t_max and π_i ≤ t_max for every product i, where t_max is the largest loss t_ij over all admissible options, written as the binary64 value. These bounds are valid for every optimal solution and are those of the HiGHS model of protocol one. |

54 × 3 = **162 tasks**. HullRound and the public branch-and-bound code are not rerun. HiGHS is not rerun.

- Every returned decision is checked in exact rational arithmetic, as in protocols eight and nine.
- Gurobi's log is kept in full with licence lines removed, and the callback's progress rows are kept.
- A Python alarm at 600 + 240 s is a safety net, as in protocol eight; the campaign kills a task's process group at 600 + 300 s.

## Conditions

- **One task at a time**, in the order of `study.protocol_v10.tasks()`: pairs by increasing n·m with ties in seeded random order (seed 20261222), and the three methods of a pair in seeded random order.
- **Gate before every task.** The campaign measures other work as the cores in use over a 10 s window, while no task of the campaign runs. A task starts only when other work is at most 1.0 core and the kernel's memory pressure is normal. Otherwise the campaign waits, measuring about every 30 s. **No task is started without a calm gate.** If the gate has not passed after 30 minutes, the session ends and a later session resumes at the same task.
- **Sampling.** While a task runs, the one-minute load average and the memory pressure are sampled every 5 s.
- **Disturbed task.** A task is disturbed if the largest sampled one-minute load average exceeds 2.5, or a sample shows memory pressure above normal. (The task itself contributes about one.) Disturbed tasks keep their records and are not rerun.
- **Local files.** The Python environment, the Java runtime and the evidence directory are on the internal disk during the run; each copy is checked against the hashes of its source. Protocols eight and nine started the JVM and wrote model files on a shared external disk.
- **Sessions.** A session starts no task after 4 hours and the stage is run again to resume. Every planned task keeps exactly one record and a task with a record is never rerun.
- **Machine.** The Apple M4 with 16 GB used for every earlier protocol. Times remain those of one machine.

## Outcomes

As in protocols eight and nine.

- **Solved:** an exactly feasible decision with the method's own optimality claim (DnC status OPTIMAL; Gurobi status 2).
- **Within tolerance:** the decision's exact revenue is within 10⁻⁶ of the optimum proved in protocol three (for a pair whose optimum is open, of the conservative bound used in protocol eight).
- **False claim:** solved but not within tolerance.
- **Failure:** time limit, alarm, kill, error, or a missing or infeasible decision. Failures count in every denominator.
- **Clocks.** Protocol clocks: the library timer for DnC and Gurobi's `Runtime`. Whole task: the recorded duration of the task process for every method, the same definition for all three.

## Analysis and wording, fixed in advance

Let U be the 20 pairs on which GRB-D did not finish in protocol eight, and for a Gurobi method G let u(G) be the number of pairs of U on which G is solved and within tolerance in v10.

1. **Host conditions (question 1), from u(GRB-1).**
   - u ≤ 5: "the non-finishes were reproduced on a quiet machine".
   - u ≥ 15: "most non-finishes of protocol eight did not recur on a quiet machine and are attributed to host conditions".
   - otherwise: "partly reproduced", with the counts.
2. **Formulation (question 2), from the pairs of the panel on which GRB-1 is not solved in v10, N of them.** If N ≥ 5: GRB-1B solving at least three quarters of them is reported as "the redundant bounds remove most non-finishes"; at most one quarter as "the redundant bounds do not remove them"; otherwise "partly". If N < 5 the question is reported as not determined, with the counts.
3. **Speed (question 3).** The categories A to E and the small-B rule of INTERPRETATION_V8.md, applied to Panel L for DnC against GRB-1 and against GRB-1B, with B the pairs on which both methods are solved and within tolerance. Variants: (1) protocol clocks; (2) whole-task times for both methods; (3) variant 1 without pairs that have a disturbed task. The category claimed is the least favourable to DnC among the variants that keep at least half the panel in B. Ratios are rounded down to two significant figures.
4. **Consequences for the paper, whichever way the results fall.**
   - The abstract, the introduction and the conclusion state the Panel L comparison from v10, with the less favourable of the two Gurobi models for DnC in both the reliability count and the speed factor. Protocol eight's Panel L numbers stay in Section 7.10 as the earlier run under load.
   - "Did not finish within 600 s" is never worded as "slower".
   - A statement that DnC is faster at scale needs category A against both GRB-1 and GRB-1B. With B it is stated as a median factor only. With C, D or E the paper says that Gurobi on the compact formulation was comparable or faster on Panel L and recommendation (i) is changed accordingly.
   - If u(GRB-1) ≥ 15 the sentence that the cause of the failures is open is replaced by the attribution to host conditions; if GRB-1B removes most non-finishes it is replaced by the attribution to the formulation, and the paper states that protocols seven to nine gave Gurobi the weaker model.
   - Every false claim by any method is reported.
5. **Descriptive, without a rule:** time to the first decision within tolerance and to gaps of 10⁻⁴ and 10⁻⁶ from the progress rows; Gurobi's work units; root-node status of unfinished runs; counts of disturbed tasks and gate waits; DnC's whole-task times.

Protocol nine's ten-thread comparison is not rerun. Its statements are unchanged, except that the paper will say whether v10 gives any reason to read its non-finishes differently.

## Size

162 tasks. A Gurobi task that does not finish takes up to 840 s, so the worst case is about 13 hours over four sessions; if the outcomes of protocol eight recur with GRB-1 and GRB-1B solves the same pairs as HiGHS did, about 9 hours. The DnC tasks take seconds.

## Amendments

None at the freeze.
