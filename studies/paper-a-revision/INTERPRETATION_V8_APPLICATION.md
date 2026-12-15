# How the interpretation rule for protocol eight is applied

Written on 16 December 2026 at about 00:35 CET, while protocol eight's run was in its last pairs (1,935 of 1,950 records) and before any of its results was read. It changes nothing in INTERPRETATION_V8.md (15 December, 11:34 CET, commit e577eda). It records how the reporting code applies the rule where the rule leaves a detail open. Every choice here was made without knowledge of the outcome.

## Quantities

- **Clocks.** r and f need both protocol clocks: the library timer for DnC, Gurobi's `Runtime`, and the BGK search wall time.
  - A pair of B with a missing protocol clock is left out of r and f, and counted.
  - The small-B test uses the pairs that remain.
- **Zero times.** A pair with t_D = 0 and t_G > 0 has ratio +∞, and DnC counts as faster. If both are 0, the pair is a tie with ratio 1.

## Robustness variants

1. **Protocol clocks.**
2. **End-to-end times.** DnC uses its task duration: finish minus start of its record. GRB-D, GRB-T and BGK use the Java worker's whole-process wall time. A missing value leaves the pair out and is counted.
3. **Without stalled pairs.** This is the stall rule logged on 15 December at 02:17 and quoted in commit e577eda. A run is stalled if its protocol time exceeds its reference by more than 1 s and by more than 50 %. The reference is:
   - for DNC and PIPE, the library's CPU time;
   - for GRB-D and GRB-T, the work units in Gurobi's log (the last "(… work units)");
   - for BGK, the task's CPU time, Python and JVM.

   A pair is left out if any of its five runs is stalled. A run with no reference or no protocol clock is counted as undetermined and is not left out.
4. **Without pairs run under other load above 3.0.**
   - Other load at a task's start or end is its recorded one-minute load average minus the campaign's pairs then in progress.
   - A pair counts as in progress from the earliest start to the latest finish of its five tasks, reconstructed from the records' clocks.
   - A pair is left out if any of its five tasks recorded other load above 3.0 before or after it.
   - A missing load is counted, not left out.

## Claims

- **Claimed category.** The claimed category is the one least favourable to DnC, in the order A, B, C, D, E. It is taken among the variants whose remaining pairs are at least half the panel. If variant 1 is below half, the category is "not determined". When the variants disagree, the report says so.
- **"At scale."** Wording rule 2 uses the less favourable of Panel L's categories against GRB-D and GRB-T. "At scale" requires A for both. The factor quoted ("a median r times faster") is the smallest r over GRB-D and GRB-T and over the variants that set the category, rounded down to two significant digits.
- **Wording rule 3** applies to every panel in category C, D or E against either Gurobi variant.
  - A panel that is "not determined" makes no speed claim. The text gives the medians over B with their counts.
- **Question 2** is answered "yes" for a panel only if it is in A or B against GRB-D, GRB-T and BGK. A "not determined" counts as "no".
- **Reliability (wording rule 1).** For each panel and method, the report counts the pairs the method did not solve, and how many of them ended at a limit. On the same pairs it gives the other method's solved count and its largest time.

## Protocol nine

Protocol nine applies the same categories, small-B rule and least-favourable rule. Its own details are in REPORTING_V9.md.
