# Interpretation rule for protocol eight

Fixed on 15 December 2026, 11:34 CET, before any of its results were read. The campaign then had 1,830 of 1,950 records.

## What was known when this was written

- PROTOCOL_V8.md, its two pilot rounds on other instances, and the results of protocols one to seven.
- The status of the first 195 v8 records (Panel H pairs with n ≤ 100), seen at 02:17 by a progress check. All were solved.
- No time of any v8 record has been compared between methods, and no v8 outcome beyond those statuses has been read.

## Scope

This rule changes neither the protocol, its definitions and tables, nor the descriptive checks in REPORTING_V8.md. It fixes in advance which words the manuscript, the response and the cover letter may use for each possible result. "Solved", "failure", "false claim" and the protocol clocks are as defined in PROTOCOL_V8.md.

## Quantities

The comparison is made separately for each panel P (S, L, H) and each Gurobi variant G (GRB-D, GRB-T). DnC means the threshold DnC.

| Symbol | Meaning |
|---|---|
| s_D, s_G | Number of pairs of P solved by DnC and by G. |
| B | Pairs of P where both methods are solved and both decisions are within 10⁻⁶ of protocol three's optimum. For the two open pairs, within 10⁻⁶ of the conservative bound of REPORTING_V8.md. |
| r | Median over B of t_G / t_D, using the protocol clocks: Gurobi's `Runtime` and the library timer. |
| f | Share of B in which DnC is strictly faster. |

## Speed categories over B

Apply the first category that matches. The same rules apply to BGK in place of G.

| Category | Condition |
|---|---|
| A — DnC substantially faster | r ≥ 10 and f ≥ 0.9 |
| B — DnC faster | r ≥ 2 and f ≥ 0.75 |
| E — Gurobi substantially faster | r ≤ 0.1 and f ≤ 0.1 |
| D — Gurobi faster | r ≤ 0.5 and f ≤ 0.25 |
| C — comparable | everything else |

## Robustness

The category used in any claim is the one **least favourable to DnC** among the following variants. When the variants disagree, the text says so.
1. The protocol clocks.
2. End-to-end times: the task duration for DnC, and Gurobi's whole-process wall time.
3. Variant 1 without pairs that have a stalled run under the rule logged at 02:17 in CODEX_AUDIT_INTEGRATION.md.
4. Variant 1 without pairs in which any task recorded other load (one-minute load minus the campaign's own pairs in progress) above 3.0 before or after it, as when the work at 03:21–04:34 and the program start at 11:10 overlapped running tasks.

**Small B.** If |B| is below half the panel's pairs, the speed category is "not determined":
- the text gives the medians over B with their counts, plus the reliability statements below;
- a variant that leaves B below half the panel is reported, but does not set the category.

## Wording

1. **Reliability is stated apart from speed.** Report s_D and s_G for every panel and variant. A run stopped at the limit is described as "did not finish within the limit", never as "slower". Every false claim by any method is reported. A false claim by DnC is also reported in the abstract.
   - Reliability differences may be stated in the abstract whatever the speed category, as counts with DnC's largest time on the same pairs. Example: "Gurobi did not finish within 600 s on k of 54 pairs; DnC solved each in at most x s".
2. **"At scale" or "on the largest instances".** The abstract and conclusion may say DnC is faster than Gurobi there only if Panel L is in category A for both GRB-D and GRB-T. Then they say "a median r times faster" with the smaller r.
   - If Panel L is in category B, §7.10 states the median factor without "substantially" or "orders of magnitude". The abstract gives only the factor.
3. **Panels where Gurobi is not beaten.** For every panel in category C, D or E for either variant:
   - the abstract and conclusion say that, on that panel, Gurobi on our compact formulation was comparable or faster;
   - recommendation (i) names Gurobi on the compact model as an equally good or better choice for such instances.
4. **Protocol question 2.** "Is DnC still the fastest exact route?" is answered "yes" for a panel only if that panel is in category A or B for GRB-D, GRB-T and BGK. Otherwise it is answered "no" for that panel, with the categories.
5. **BGK.** Results describe our revenue-target search using the public code on our model. They make no statement about the BGK algorithm in its own setting.
6. **PIPE.** It is a heuristic, so it enters no optimality-speed claim. Its times may be compared with DnC's only descriptively.

## Framing of the contributions

- **Panel L in category A for both variants.** The contributions are stated in three parts:
  1. the robust counterpart gives a compact MILP that Gurobi solves quickly on small portfolios;
  2. threshold DnC remains fast at scale;
  3. HullRound's intervals give a certificate that a general solver does not provide.
- **Any other outcome on Panel L.** The contributions are stated as the robust counterpart, the structural guarantees and exact certification. Speed claims are limited to what the categories allow.

## Further experiments

Whatever the results, no v8 task is rerun, and no instance or method is added to v8. A further experiment would be a new protocol, reported as post hoc.
