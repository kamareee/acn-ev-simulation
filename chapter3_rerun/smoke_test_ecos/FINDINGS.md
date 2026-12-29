# What the ECOS reruns say about the Chapter 3 claims

Solver: ECOS (no MOSEK licence here). Treat these as indicative; rerun with
MOSEK for the thesis numbers. "pp" = percentage points.

Two session sets were used:

- **As-run day**: the 20 sessions from the CPESE notebook, Scenario 1 priority
  five, station draws 0 to 4.
- **10 random days**: GMM seeds 0 to 9, 20 sessions, 4 random priority EVs each,
  at 40, 60 and 85 kW (`seeds_10days_runs.csv`).

## Headline numbers

| | as-run day, 40 to 85 kW | 10 random days, mean |
| --- | --- | --- |
| priority energy, MPC without AQ | 99.6 to 99.9 % | 77 % (40, 60, 85 kW) |
| priority energy, AQ-MPC as run | same as without AQ | 80 / 82 / 89 % (40 / 60 / 85 kW) |
| priority energy, AQ with priority admission (new) | same | 99.7 to 99.8 % |
| fleet energy, MPC without AQ | 71.2 to 72.3 % | 82 % |
| fleet energy, AQ-MPC as run | 71.4 to 73.1 % | 84 / 86 / 93 % |
| total cost, AQ-MPC vs without AQ | 0 to +2.2 % | +2 / +4 / +14 % |
| cost per kWh, AQ-MPC vs without AQ | 0 to +0.4 % | +0.3 / +0.1 / +0.6 % |
| fleet energy, MPC with EDF queue | 95.2 % | 88 % |
| mean NEMA current unbalance, MPC vs uncontrolled | 0.34 to 0.41 vs 0.32 to 0.37 | 0.38 to 0.41 vs 0.40 |
| peak secondary current at 40 kW (limit 58 A) | MPC 47 A, uncontrolled 115 A | |
| MPC solve time, 8 chargers | mean 0.03 s, max 0.15 s | |

## Claim by claim

| Chapter 3 claim | Result |
| --- | --- |
| AQ-MPC delivers 10 to 15 % more energy to priority vehicles than MPC without AQ (Fig 3.3: 80 to 98.5 % vs 76 to 83.5 %) | **Not supported** on the as-run day: the five priority EVs arrive among the first eight, get a charger straight away and receive about 99.8 % under both controllers. **Partly supported** on random days: +3 / +5 / +12 pp on average at 40 / 60 / 85 kW, ranging from 0 to 67 pp, so the 10 to 15 % figure holds only near 85 kW. With priority admission (a small change to the queue) the gain is +23 pp at every capacity. |
| The gain comes from the queue, not the optimiser | **Supported**. Both controllers solve the same MPC; only the queue differs, and queue order (FCFS, EDF, AQ) moves results far more than capacity, sigma or tariff. |
| The AQ advantage is largest when transformer capacity is constrained | **Not supported**. On random days the AQ gain grows with capacity (3 pp at 40 kW, 12 pp at 85 kW). On the as-run day fleet energy is flat from 40 to 85 kW because the limit is 8 chargers for 20 EVs, not the transformer. |
| Both methods improve as capacity increases | **Weak**. MPC without AQ is flat (71 to 72 % as-run, 82 % on random days). AQ-MPC rises only on random days. |
| Slightly higher charging cost | **Supported**. Cost per kWh is within 1 %; total cost is higher because more energy is delivered. |
| Cost per vehicle about 0.78 to 0.83 AUD (Fig 3.4) | **Not reproducible**. The runs used the SCE tariff in USD (about 0.55 USD per session). With the Fig 3.2 AUD prices the cost is about 1.7 to 1.8 AUD per session. |
| Lower transformer current imbalance than uncontrolled charging | **Not supported** as stated. Mean NEMA unbalance is about the same or slightly higher for MPC. What is supported: MPC keeps every phase current inside its limit, while uncontrolled charging exceeds the 40 kW secondary limit about twofold. |
| The smoothing regulariser produces graduated rate changes (Fig 3.5) | **Not tested by the as-run code**, which used equal_share. The thesis_variant mode runs the smoothing term. |
| Fast enough for repeated solution in real time | **Supported** for 8 chargers: under 0.2 s per solve with ECOS. |
| Results are robust to sigma between 700 and 1050 | **Supported**: under 0.1 pp change. |

## Suggested rewording directions

1. State the priority gain as a range that depends on arrival order and
   capacity, for example "up to 12 pp on average and up to 67 pp on individual
   days", or rerun with priority admission and report that.
2. Replace "largest when constrained" with what the runs show: queue order
   matters most when chargers, not transformer capacity, are the bottleneck.
3. Replace the imbalance claim with "keeps phase currents within limits".
4. Say the CPESE runs used the SCE tariff, or rerun with the AUD tariff.
