"""Draw the Chapter 3 figures (R3-E) from the results of `run_ch3.py --mode final`.

    uv run python plot_ch3_figures.py                       # MOSEK results, if you ran them
    uv run python plot_ch3_figures.py --results FOLDER      # any other results folder

Every value comes from the saved CSV files or ch3_config.json; nothing is typed
in here. Output: figures/ch3_*.png (300 DPI) and two tables (CSV) with the
numbers behind Fig 3.3 and the cost table.
"""
import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import t as student_t  # noqa: E402

import ch3_extensions as ext  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
INK, INK2, GRID = "#191919", "#666666", "#e3e3e3"
QUEUES = [  # key, name, colour, marker, line style: fixed for every figure
    ("fcfs", "MPC without the adaptive queue", "#257de0", "o", "-"),
    ("edf", "MPC, earliest departure first", "#f47230", "s", "--"),
    ("aq_priority", "AQ-MPC", "#00b894", "D", "-"),
]
PHASES = [("A", "#257de0", "-"), ("B", "#f47230", "--"), ("C", "#00b894", "-.")]

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.linewidth": 0.8, "lines.linewidth": 1.8, "legend.frameon": False, "savefig.dpi": 300,
})


def save(fig, out, name):
    fig.savefig(os.path.join(out, name), bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("  " + name)


def mean_ci(x):
    """Mean and half-width of the 95 % confidence interval over the days."""
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if len(x) < 2:
        return x.mean(), np.nan
    return x.mean(), student_t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))


def fig_tariff(out):
    steps = ext.AUD_CH4_STEPS
    h = [s for s, _ in steps] + [24]
    p = [v for _, v in steps]
    fig, ax = plt.subplots(figsize=(5.6, 2.6))
    ax.step(h, p + [p[-1]], where="post", color=QUEUES[0][2])
    ax.set(xlim=(0, 24), ylim=(0, 0.36), xlabel="Time of day (hour)", ylabel="Price (AUD/kWh)", xticks=range(0, 25, 3))
    ax.set_xticklabels([f"{x:02d}:00" for x in range(0, 25, 3)])
    for name, x in (("Off-peak", 3.5), ("Shoulder", 11), ("Peak", 18)):
        v = [q for s, q in steps if s <= x][-1]
        ax.text(x, v + 0.008, f"{name}, {v:.2f}", ha="center", va="bottom", color=INK)
    save(fig, out, "ch3_tou_price.png")


def fig_demand(runs, out):
    """Fig 3.3: energy delivered to priority and to other EVs, mean and 95 % CI over the days."""
    a = runs[(runs.part == "A") & (runs.algorithm == "mpc")]
    shares = sorted(a.scenario.unique())
    fig, axes = plt.subplots(2, len(shares), figsize=(3.3 * len(shares), 5.0), sharex=True, sharey=True, squeeze=False)
    for j, sh in enumerate(shares):
        for i, (col, who) in enumerate((("priority_energy_pct", "Priority vehicles"), ("nonpriority_energy_pct", "Non-priority vehicles"))):
            ax = axes[i][j]
            for k, (q, name, c, mk, ls) in enumerate(QUEUES):
                g = a[(a.scenario == sh) & (a.queue == q)].groupby("capacity_kw")[col]
                caps = sorted(g.groups)
                m, ci = zip(*[mean_ci(g.get_group(x)) for x in caps])
                x = np.array(caps) + (k - 1) * 0.8  # small shift so error bars do not overlap
                ax.errorbar(x, m, yerr=None if np.isnan(ci).all() else ci, color=c, marker=mk, ls=ls, ms=5.5, mec="white",
                            mew=0.8, elinewidth=1, capsize=2, label=name)
            ax.set_title(f"{who} ({sh} marked as priority)", fontsize=9, color=INK, loc="left")
            ax.set_ylim(0, 105)
            ax.set_xticks(caps)
        axes[1][j].set_xlabel("Transformer capacity (kW)")
    for r in axes:
        r[0].set_ylabel("Energy delivered (%)")
    h, l = axes[0][0].get_legend_handles_labels()
    fig.legend(h, l, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.03))
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    save(fig, out, "ch3_demand_met.png")


def fig_cost(runs, out):
    """Fig 3.4 (optional: the thesis plan uses the table instead)."""
    a = runs[(runs.part == "A") & (runs.algorithm == "mpc")]
    sh = sorted(a.scenario.unique())[0]
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.8))
    for ax, col, lab in ((axes[0], "fleet_delivered_kwh", "Energy delivered (kWh/day)"),
                         (axes[1], "cost_per_kwh", "Cost (AUD per kWh delivered)")):
        for k, (q, name, c, mk, ls) in enumerate(QUEUES):
            g = a[(a.scenario == sh) & (a.queue == q)].groupby("capacity_kw")[col]
            caps = sorted(g.groups)
            m, ci = zip(*[mean_ci(g.get_group(x)) for x in caps])
            ax.errorbar(np.array(caps) + (k - 1) * 0.8, m, yerr=None if np.isnan(ci).all() else ci, color=c, marker=mk,
                        ls=ls, ms=5.5, mec="white", mew=0.8, elinewidth=1, capsize=2, label=name)
        ax.set(xlabel="Transformer capacity (kW)", ylabel=lab, xticks=caps)
        ax.set_ylim(0, None)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.07))
    fig.tight_layout()
    save(fig, out, "ch3_cost.png")


def fig_rate(rates, sessions, out):
    """Fig 3.5: current of one EV, uncontrolled and AQ-MPC, random day 0 at 45 kW.

    The EV is chosen by a fixed rule: of the EVs that got at least 95 % of their
    energy under AQ-MPC, the one with the largest request.
    """
    ids = {"Uncontrolled": "D_day00_unctrl", "AQ-MPC": "D_day00_mpc"}
    s = sessions[sessions.run_id.str.startswith(ids["AQ-MPC"] + "|")]
    s = s[s.delivered_pct >= 95].sort_values("requested_kwh", ascending=False).iloc[0]
    fig, axes = plt.subplots(2, 1, figsize=(6.0, 3.6), sharex=True, sharey=True)
    start = pd.Timestamp("2024-02-28")
    step = pd.Timedelta(minutes=5)
    tariff, _ = ext.make_tariff("aud_ch4")
    for ax, (name, rid) in zip(axes, ids.items()):
        r = rates[rates.run_id.str.startswith(rid + "|") & (rates.session_id == s.session_id)]
        cur = dict(zip(r.t, r.current_a))
        ts = list(range(int(s.arrival_period) - 3, int(s.departure_period) + 4))
        x = [start + step * t for t in ts]
        ax.step(x, [cur.get(t, 0.0) for t in ts], where="post", color=QUEUES[0][2] if name != "AQ-MPC" else QUEUES[2][2])
        peak = np.array([tariff.get_tariff(v) >= 0.32 for v in x])
        if peak.any():
            ax.axvspan(x[int(np.argmax(peak))], x[len(peak) - 1 - int(np.argmax(peak[::-1]))] + step, color="#efefef", zorder=0, lw=0)
            ax.text(x[int(np.argmax(peak))], 33.5, " peak price", color=INK2, va="top", fontsize=8)
        for t, lab in ((s.arrival_period, "arrives"), (s.departure_period, "leaves")):
            ax.axvline(start + step * int(t), color=INK2, lw=0.8)
        ax.set_title(name, loc="left", fontsize=9, color=INK)
        ax.set(ylabel="Current (A)", ylim=(0, 35))
    axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    axes[1].set_xlabel("Time of day (vertical lines: arrival and departure)")
    fig.tight_layout()
    save(fig, out, "ch3_charging_rate.png")
    print(f"    EV shown: {s.session_id}, {s.requested_kwh:.1f} kWh requested, priority={s.priority}")


def fig_currents(cur, out):
    """Fig 3.6: transformer phase currents at 45 kW with the limits the optimiser used."""
    cols = [("Uncontrolled", "D_day00_unctrl"), ("AQ-MPC", "D_day00_mpc")]
    fig, axes = plt.subplots(2, 2, figsize=(6.8, 4.6), sharex=True, sharey="row")
    for j, (name, rid) in enumerate(cols):
        d = cur[cur.run_id.str.startswith(rid + "|")]
        x = pd.to_datetime(d.clock)
        for i, side in enumerate(("Primary", "Secondary")):
            ax = axes[i][j]
            for p, c, ls in PHASES:
                ax.step(x, d[f"{side} {p} (A)"], where="post", color=c, ls=ls, lw=1.4, label=f"Phase {p}")
            lim = d[f"{side.lower()}_limit_a"].iloc[0]
            ax.axhline(lim, color=INK2, lw=1.2, ls=(0, (6, 4)))
            if j == 1:
                ax.text(x.iloc[-1], lim, f"limit {lim:.1f} A", ha="right", va="bottom", color=INK, fontsize=8)
            ax.set_ylim(0, None)
            ax.xaxis.set_major_locator(mdates.HourLocator(interval=3))
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
        axes[0][j].set_title(name, loc="left", fontsize=9, color=INK)
        axes[1][j].set_xlabel("Time of day")
    axes[0][0].set_ylabel("Primary current (A)")
    axes[1][0].set_ylabel("Secondary current (A)")
    h, l = axes[0][0].get_legend_handles_labels()
    fig.legend(h, l, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.03))
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    save(fig, out, "ch3_phase_currents.png")


def tables(runs, out):
    a = runs[runs.part == "A"]
    cols = ["priority_energy_pct", "nonpriority_energy_pct", "fleet_energy_pct", "fleet_delivered_kwh", "total_cost",
            "cost_per_kwh", "kwh_peak", "priority_preemptions", "aq_unplugs", "left_without_charge",
            "current_unbalance_nema_mean", "solve_time_mean_s", "solve_time_max_s"]
    rows = []
    for key, g in a.groupby(["scenario", "capacity_kw", "algorithm", "queue"]):
        row = dict(zip(("priority_share", "capacity_kw", "algorithm", "queue"), key), days=len(g))
        for c in cols:
            m, ci = mean_ci(g[c])
            row[c], row[c + "_ci95"] = round(m, 4), round(ci, 4)
        rows.append(row)
    pd.DataFrame(rows).to_csv(os.path.join(out, "ch3_table_main.csv"), index=False)
    # Same day, same EVs: AQ-MPC minus each comparison rule, in percentage points.
    m = a[a.algorithm == "mpc"]
    rows = []
    for (sh, cap), g in m.groupby(["scenario", "capacity_kw"]):
        for c in ("priority_energy_pct", "nonpriority_energy_pct", "fleet_energy_pct", "cost_per_kwh"):
            w = g.pivot(index="session_set", columns="queue", values=c)
            for q in [q for q in w.columns if q != "aq_priority"]:
                d = (w["aq_priority"] - w[q]).dropna()
                mean, ci = mean_ci(d)
                rows.append(dict(priority_share=sh, capacity_kw=cap, measure=c, compared_with=q, days=len(d),
                                 mean_difference=round(mean, 4), ci95=round(ci, 4), smallest=round(d.min(), 4),
                                 largest=round(d.max(), 4), days_aq_mpc_higher=int((d > 1e-6).sum())))
    pd.DataFrame(rows).to_csv(os.path.join(out, "ch3_table_paired.csv"), index=False)
    c = runs[runs.part == "C"].groupby(["capacity_kw", "tariff", "sigma"])[
        ["fleet_delivered_kwh", "priority_energy_pct", "total_cost", "cost_per_kwh", "kwh_peak"]].mean().round(4)
    c.to_csv(os.path.join(out, "ch3_table_sensitivity.csv"))
    print("  ch3_table_main.csv, ch3_table_paired.csv, ch3_table_sensitivity.csv")


def main():
    base = os.path.join(os.path.dirname(HERE), "results", "ch3_rerun")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default=os.path.join(base, "final_MOSEK"))
    ap.add_argument("--out", default=None, help="default: a figures folder inside the results folder")
    args = ap.parse_args()
    if not os.path.exists(os.path.join(args.results, "runs.csv")):
        ap.error(f"no runs.csv in {args.results}. Run `run_ch3.py --mode final` first, or give --results")
    out = args.out or os.path.join(args.results, "figures")
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(args.results, "manifest.json")) as fh:
        man = json.load(fh)
    print(f"Results: {man['solver']}, {man['runs_ok']} of {man['runs_expected']} runs. Figures in {out}")
    if "quick" in os.path.basename(os.path.normpath(args.results)) or man["runs_failed"]:
        print("  NOTE: test or incomplete results. Do not use these figures in the thesis.")
    runs, sess, cur, rates = (pd.read_csv(os.path.join(args.results, f))
                              for f in ("runs.csv", "sessions.csv", "phase_currents.csv", "charging_rates.csv"))
    fig_tariff(out)
    fig_demand(runs, out)
    fig_cost(runs, out)
    fig_rate(rates, sess, out)
    fig_currents(cur, out)
    tables(runs, out)


if __name__ == "__main__":
    main()
