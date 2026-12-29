# Chapter 3 final results (ECOS, 27 December 2026)

Output of `uv run python run_ch3.py --mode final --solver ECOS`: 243 runs, none
failed. Settings, code commit, package versions and file checksums are in
`manifest.json`. All data are simulated.

## Set-up

- One depot, 8 chargers, 20 EVs a day. Steps of 5 minutes. The optimiser is
  solved again at every step.
- Chargers allow 32 A at 415 V (about 13.3 kW); each EV takes at most 11 kW.
- Prices (AUD/kWh): 0.18 from 22:00 to 07:00; 0.21 from 07:00 to 15:00 and 21:00
  to 22:00; 0.32 from 15:00 to 21:00. Part B uses Californian SCE prices in USD.
- The random days and priority EVs are in `../data/random_days_30.csv`.
  This run uses days 0 to 9.

## Files

| file | one row is |
| --- | --- |
| `runs.csv` | one simulated day under one method (main file) |
| `sessions.csv` | one EV in one run |
| `solves.csv` | one optimiser solve (time in seconds) |
| `phase_currents.csv` | transformer currents in one 5-minute step (parts C and D) |
| `charging_rates.csv` | current of one connected EV in one step (parts C and D) |
| `comparison_to_notebooks.csv` | part B next to the results saved in the original notebooks |
| `extra_30days_30kW_runs.csv` | same layout as `runs.csv`: all 30 days at 30 kW only, from an earlier run of the same code. Its rows for days 0 to 9 repeat rows in `runs.csv`, so do not add the two files together |
| `failed_runs.csv` | failed runs (empty: none) |
| `tables/ch3_table_main.csv` | mean and 95 % interval per method, capacity and priority share |
| `tables/ch3_table_paired.csv` | AQ-MPC minus another rule on the same days |
| `tables/ch3_table_sensitivity.csv` | part C means |
| `figures/` | drawn by `../plot_ch3_figures.py` from these CSV files |

## Parts (`part` in `runs.csv`)

| part | content |
| --- | --- |
| A | main comparison: 10 days x 30, 45, 60, 85 kW x 20 % and 35 % priority |
| B | the original conference-paper day, original prices and code, 40 and 85 kW |
| C | time-of-use (`aud_ch4`) against flat price, sigma 700 and 1050, 3 days, 45 kW |
| D | phase currents at 45 kW: original day and random day 0 |
| X | even-sharing term switched off, same 3 days as C |

## Methods (`algorithm` and `queue`)

| algorithm, queue | meaning |
| --- | --- |
| `mpc`, `aq_priority` | **AQ-MPC as the thesis text describes it**: a waiting priority EV gets a charger at once, if needed by unplugging a non-priority EV |
| `mpc`, `aq` | AQ-MPC as coded for the conference paper: priority EVs only keep their charger, they do not get one sooner |
| `mpc`, `fcfs` | same optimiser, first come, first served |
| `mpc`, `edf` | same optimiser, earliest departure first |
| `unctrl` | full power at once, no transformer limit |
| `llf`, `rr` | least laxity first and round robin (part B only) |

## Main columns of `runs.csv`

| column | meaning |
| --- | --- |
| `scenario` | priority share: 20 % (4 EVs) or 35 % (7 EVs); `S1` is the paper's five EVs |
| `session_set` | the day |
| `priority_`, `nonpriority_`, `fleet_energy_pct` | energy delivered / energy requested, in % |
| `fleet_delivered_kwh`, `total_cost`, `cost_per_kwh` | for all EVs together |
| `kwh_peak`, `kwh_shoulder`, `kwh_offpeak` | energy by price period of the AUD tariff |
| `priority_preemptions` | EVs unplugged to give a priority EV a charger |
| `aq_unplugs` | EVs unplugged because less than 0.30 % of their energy was left |
| `max_primary_a`, `max_secondary_a` and `..._limit_a` | highest phase current and its limit |
| `current_unbalance_nema_mean` | mean imbalance index (NEMA), lower is better |

## Before analysing

1. `fcfs`, `edf` and `unctrl` ignore the priority list. Each is simulated once and
   reported twice in part A, for 20 % and 35 %. Do not count these as separate runs.
2. The methods run on the same days, so compare them day by day, not as
   independent samples. Days differ a lot and there are only 10.
3. `unctrl` ignores the transformer limit and is not a usable schedule when over it.
4. Compare cost per kWh together with energy delivered.
5. Do not compare costs in part B (USD) with the other parts (AUD).
6. `fcfs`, `edf` and `aq_priority` may differ in more than priority EVs: look at
   `nonpriority_energy_pct` and `fleet_energy_pct` as well.
