# Chapter 3 rerun (AQ-MPC, CPESE 2024)

One script, `run_ch3.py`, reruns the Chapter 3 simulation (AQ-MPC vs MPC without
the adaptive queue) from the code that produced the CPESE paper, and writes tidy
CSVs. Defaults reproduce the notebooks as they were run. Everything the thesis
text describes but the notebooks did not do is available as an opt-in option.

The final results (CSV files, figures and a column guide) are in
[`final_results_ecos/`](final_results_ecos/README.md).

## Final thesis runs (Windows)

You need Git, [uv](https://docs.astral.sh/uv/) and a MOSEK licence file at
`C:\Users\<you>\mosek\mosek.lic`. uv installs Python 3.9 by itself. In PowerShell:

```powershell
winget install --id=astral-sh.uv -e      # once; then open a new PowerShell window
git clone --branch ch3-rerun-script https://github.com/kamareee/acn-ev-simulation.git
cd acn-ev-simulation\chapter3_rerun
uv sync                                                # installs everything
uv run python run_ch3.py --mode final --quick          # short test
uv run python run_ch3.py --mode final                  # full run
uv run python plot_ch3_figures.py                      # figures and tables
```

- The script first checks that MOSEK works and stops with a message if it does not.
- Ctrl+C stops it. The same command continues from where it stopped, and also
  retries failed runs. Do not `git pull` or edit files halfway: runs made with
  different code or settings are done again.
- `--workers 4` sets how many runs go at the same time (default: half the CPU
  threads, at most 8).
- The end result is one file, `..\results\ch3_rerun\ch3_final_MOSEK.zip`. If its
  name has `INCOMPLETE` in it, some runs failed.
- The same commands work on Linux and Intel Macs. On Apple Silicon, `ecos`,
  `pandas`, `osqp` and `scs` have no ready-made builds, so use an Intel Python:
  `uv sync --python cpython-3.9-macos-x86_64-none`.

What `--mode final` runs (settings: `final_mode` in `ch3_config.json`):

| part | what |
| --- | --- |
| A | the first 10 random days in `data/random_days_30.csv` x 4 capacities x 3 queue rules (plus the old rule at 45 kW), 20 % and 35 % priority. FCFS, EDF and uncontrolled ignore the priority list, so one run is reported for both shares |
| B | the original CPESE day with the original SCE prices at 40 and 85 kW, Scenario 1 only |
| C | time-of-use against flat price x sigma 700, 1050 on 3 random days at 45 kW |
| D | phase currents and per-EV rates at 45 kW |
| X | even-sharing term off, same days as C |

A, C, D and X use the Chapter 4 tariff (`aud_ch4`): 0.18 AUD/kWh 22:00-07:00,
0.21 07:00-15:00 and 21:00-22:00, 0.32 15:00-21:00. "AQ-MPC" in the figures is
the `aq_priority` queue, which is the method the thesis text describes.

## Earlier modes

```bash
uv run python run_ch3.py --mode asrun --with-heuristics   # as in the notebooks
uv run python run_ch3.py --mode all                       # every older mode below
```

No MOSEK licence? Add `--solver ECOS` (or `SCS`). Numbers move by up to about
1 percentage point because the solver and the station draw differ.
`--quick` runs two capacities only. `--capacities 40 60` and
`--station-seeds 0 1 2` override the config.

Outputs go to `../results/ch3_rerun/<mode>_<timestamp>/` (git-ignored):

| file | what is in it |
| --- | --- |
| `runs.csv` | one row per run: fleet / priority / non-priority energy delivered %, sessions met %, total cost, cost per kWh, cost per session, cost per charged EV, peak kW, utilisation, NEMA current unbalance, limits and max currents, AQ unplugs, priority preemptions, MPC solve count and times |
| `sessions.csv` | one row per EV per run (requested, delivered, met, priority flag, unplugged by AQ, preempted) |
| `phase_currents.csv` | primary and secondary phase current magnitudes at 45 kW, with limits, for Fig 3.6 (asrun and thesis_variant modes) |
| `solves.csv` | time of every MPC solve and number of active EVs |
| `comparison_to_notebooks.csv` | asrun mode only: rerun fleet energy, cost and peak next to the numbers stored in the notebooks |
| `config_used.json` | config and command-line options for the run |

## Modes

| mode | what it runs | brief item |
| --- | --- | --- |
| `asrun` | 20 sessions from the notebook, capacities 30 to 85 kW, Uncontrolled + MPC-withoutAQ + AQ-MPC, Scenario 1 and a placeholder Scenario 2. `--with-heuristics` adds LLF and RR with and without AQ, as in the notebooks | main rerun |
| `edf` | same MPC with four queue rules: FCFS, earliest-deadline-first, AQ as run, AQ with priority admission | S3-2 |
| `seeds` | 10 GMM days (seeds 0 to 9) at 40, 60, 85 kW, 20 % priority drawn per seed | S3-3 |
| `sensitivity` | tariff (SCE as run, AUD Fig 3.2, flat) x sigma (700, 875, 1050) at 40, 45, 60 kW | S3-4 |
| `thesis_variant` | the method as the thesis text describes it: tiered sigma (1050 / 700), smoothing regulariser, 30 % unplug threshold, AUD tariff | checks the text |

The offline MIQP benchmark (S3-5) is not included. ACN-Sim has no hook for a
whole-day mixed-integer model with the queue, and writing one is a separate
piece of work.

## Where each part came from

| part | source |
| --- | --- |
| AQ simulator | `modified_simulator.py` at commit `0fe273c` (26 Apr 2024), copied to `asrun_0fe273c/aq_simulator.py` with three marked `CH3-RERUN` edits: the 0.30 threshold is a setting, and each AQ unplug is logged. Logic unchanged. |
| MPC (adacharge) | `modified_adacharge/*` at `0fe273c`, frozen in `asrun_0fe273c/adacharge/`. Later commits (from `09d8e8c`) changed this module for Chapters 4 and 5. |
| AQ-MPC run | `Simulation_paper_8_EV_chargers.ipynb` at `0fe273c` |
| MPC-withoutAQ run | `Simulation_paper_8_EV_chargers_withoutAQ.ipynb` at `daa68ab` (13 Jul 2024), stock `acnsim.Simulator` |
| sessions | `data/sessions_asrun_20.csv`, rebuilt from the notebook's printed event list. Total 211.53 kWh, same as the notebook's uncontrolled run. |
| notebook numbers | `data/notebook_stored_metrics.csv`: every metric table printed in the two notebooks |
| new options | `ch3_extensions.py` (tariffs, queue orders, priority admission, tiered sigma, smoothing, solve timer) |

At HEAD the AQ notebook has been reused for a 9-charger PV study, so it no
longer runs the Chapter 3 setup. The result folders the notebooks wrote
(`results/sims/paper_results_withAQ_1`, `..._withoutAQ`) are git-ignored and
were never pushed.

## Differences from the notebooks, and why

1. Station assignment is seeded (`random.seed(station_seed)`). The notebooks
   used an unseeded `random.choice`, so their exact draw cannot be recovered.
   This is the main reason reruns differ from stored numbers.
2. Sessions are read from a CSV instead of `%store -r events_20_ev`.
3. Priority-subset energy is computed in code. The notebooks never computed it.
4. MPC-withoutAQ and AQ-MPC run in one script with the same events and seed,
   so the only difference between them is the queue.
5. The solver can be swapped from the command line.

## Differences between the code and the thesis text

These hold for the as-run code. The thesis-text version of each is an option.

| thesis says | code did | option |
| --- | --- | --- |
| 22 kW chargers, 16 to 90 kWh batteries | AeroVironment EVSE (32 A), battery max 11 kW, battery size = requested energy | not changed |
| AUD TOU tariff (Fig 3.2) | SCE `tou_ev_4_march_2019`, USD, winter weekday prices | config `tariff`: `aud_fig32`, `flat` |
| smoothing regulariser (Eq reg-smooth), omega 1e-10 to 1e-13 | `equal_share`, omega 1e-11 | `regulariser: smooth` |
| tiered sigma_high / medium / low (Eq rq1-cost-aq) | one sigma = 1000 for all EVs | `sigma_high` |
| sigma 700 to 1050 | 1000 | `sigma` |
| affine constraint | SOC constraint | not changed |
| ADJUST_PRIORITY unplugs an "already charged" vehicle for the next arrival (no threshold given) | unplugs a non-priority EV with under 0.30 % of its request left (`< 0.30` on a percentage). Fully charged EVs are already unplugged by the network, so this rarely fires. | `unplug_threshold_pct` |
| AQ admits priority vehicles | AQ only exempts priority vehicles from being unplugged. When a charger frees, the head of the FCFS queue gets it. | `aq_priority` queue |
| up to 10 % type III standby | not modelled | not changed |
| minimum session (Eq 3.8) | not modelled | not changed |
| 30 to 90 kW | 35 to 85 kW (AQ), 40 to 85 kW (no AQ) | `capacities_kw` |
| Scenario 2 (30 to 35 % priority) | not run | placeholder, see below |
| Fig 3.6 limit lines | hard-coded 50 A and 25 A; real limits at 45 kW are 65.2 A (secondary, 230 V) and 36.1 A (primary, 415 V) | `phase_currents.csv` has the real limits |

## Open questions for Kamar

Answered in December 2026: Scenario 2 is dropped, 0.30 % is kept, and the final
runs use the Chapter 4 tariff. The notes below are kept as a record.

1. **Scenario 2 list.** No Scenario 2 priority list exists in the repo. The
   script draws a placeholder (35 % of sessions, seed 2024, keeping the
   Scenario 1 five). Replace `scenario2` in `ch3_config.json` if you have the
   real list.
2. **0.30 % or 30 %?** The code compares a percentage with 0.30. If 30 % was
   meant, set `unplug_threshold_pct` to 30.
3. **Tariff.** The CPESE runs used the SCE tariff in USD. The AUD steps in
   `ch3_extensions.py` were read off Fig 3.2 by eye; check them against
   Nimalsiri et al. (2021) before using them.
4. **Old result folders.** If `results/sims/paper_results_withAQ_1` or the
   IPython `%store` database still exist on your machine, they hold the exact
   station draw behind the paper figures.

## Smoke test (ECOS, this container)

Every mode ran end to end with ECOS. The outputs are in `smoke_test_ecos/`,
and `smoke_test_ecos/FINDINGS.md` sets out what they say about each Chapter 3
claim. MPC fleet energy reruns within 0.8 percentage points of the numbers
stored in the notebooks (`smoke_test_ecos/comparison_to_notebooks.csv`).
Final numbers need a MOSEK run: `uv run python run_ch3.py --mode final`.
