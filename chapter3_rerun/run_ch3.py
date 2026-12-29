"""Rerun the Chapter 3 (RQ1, AQ-MPC / CPESE 2024) simulations and write tidy CSVs.

Run from the chapter3_rerun/ folder:

    python run_ch3.py --mode final            # the thesis runs (R3-A to R3-D), one zip at the end
    python run_ch3.py --mode asrun            # as-run setup, Scenario 1 (+ placeholder Scenario 2)
    python run_ch3.py --mode edf              # S3-2: FCFS vs EDF vs AQ queues, same MPC
    python run_ch3.py --mode seeds            # S3-3: 10 GMM seeds x 3 capacities
    python run_ch3.py --mode sensitivity      # S3-4: tariff x sigma
    python run_ch3.py --mode thesis_variant   # what the thesis text describes (new code)
    python run_ch3.py --mode all

Add --solver ECOS to run without a MOSEK licence (results will differ a little),
and --quick for a 2-capacity smoke test.

Defaults reproduce the as-run notebooks; every change from them is listed in
README.md. Outputs go to <out>/<mode>_<timestamp>/.
"""
import argparse
import copy
import csv
import json
import os
import pickle
import random
import sys
import time
import traceback
import warnings
from datetime import datetime, timedelta

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import numpy as np  # noqa: E402
import pytz  # noqa: E402
import sklearn  # noqa: E402
import sklearn.mixture  # noqa: E402

from acnportal import acnsim, algorithms  # noqa: E402
from acnportal.acnsim import analysis  # noqa: E402
from acnportal.acnsim.events import EventQueue, PluginEvent, GaussianMixtureEvents  # noqa: E402
from acnportal.acnsim.models import EV, Battery  # noqa: E402
from acnportal.acnsim.models.evse import get_evse_by_type  # noqa: E402

from asrun_0fe273c.adacharge import modified_adacharge as ada  # noqa: E402
from asrun_0fe273c.aq_simulator import Simulator as AQSimulator  # noqa: E402
import ch3_extensions as ext  # noqa: E402

QUEUE_LABEL = {
    "fcfs": "MPC-withoutAQ (FCFS queue)",
    "aq": "AQ-MPC (as run)",
    "edf": "MPC + EDF queue",
    "aq_priority": "AQ-MPC priority admission (new)",
}
ALG_LABEL = {"unctrl": "Uncontrolled", "llf": "LLF", "rr": "Round Robin", "mpc": "MPC"}


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------
def load_config(path):
    with open(path) as fh:
        return json.load(fh)


def sessions_from_csv(path):
    with open(path) as fh:
        rows = list(csv.DictReader(fh))
    return [
        dict(
            session_id=r["session_id"],
            arrival=int(r["arrival_period"]),
            departure=int(r["departure_period"]),
            requested_kwh=float(r["requested_kwh"]),
        )
        for r in rows
    ]


class _JPLUnpickler(pickle.Unpickler):
    # Same shim as the notebooks: the model was pickled with sklearn 0.20.2.
    def find_class(self, module, name):
        if name in ("GaussianMixture",) or module == "sklearn.mixture.gaussian_mixture":
            return sklearn.mixture.GaussianMixture
        return super().find_class(module, name)


def sessions_from_gmm(cfg, n_per_day, seed):
    """Draw one weekday of sessions the way the notebook did, but seeded."""
    repo_root = os.path.dirname(HERE)
    with open(os.path.join(repo_root, "data", "jpl_weekday_40.pkl"), "rb") as fh:
        gmm = _JPLUnpickler(fh).load()
    gmm.random_state = seed
    np.random.seed(seed)
    gen = GaussianMixtureEvents(pretrained_model=gmm, duration_min=0.08334)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        q = gen.generate_events([0, 0, n_per_day], cfg["period_min"], cfg["voltage_v"], cfg["battery_max_kw"])
    out = []
    for _, ev_event in q.queue:
        ev = ev_event.ev
        out.append(dict(session_id=ev.session_id, arrival=ev.arrival, departure=ev.departure,
                        requested_kwh=float(ev.requested_energy)))
    return sorted(out, key=lambda s: (s["arrival"], s["session_id"]))


def build_events(sessions, cfg):
    evs = []
    for i, s in enumerate(sessions):
        # Same EV/Battery construction as GaussianMixtureEvents._convert_ev_matrix
        battery = Battery(s["requested_kwh"], 0, cfg["battery_max_kw"])
        evs.append(EV(s["arrival"], s["departure"], s["requested_kwh"], f"station_{i}", s["session_id"], battery))
    return EventQueue([PluginEvent(ev.arrival, ev) for ev in evs])


def pick_priority(sessions, base, fraction, seed):
    ids = [s["session_id"] for s in sessions]
    target = int(round(fraction * len(ids)))
    chosen = [b for b in base if b in ids][:target]
    rng = random.Random(seed)
    rest = [i for i in ids if i not in chosen]
    rng.shuffle(rest)
    return chosen + rest[: max(0, target - len(chosen))]


# ---------------------------------------------------------------------------
# Model pieces
# ---------------------------------------------------------------------------
def build_network(cfg, capacity_kw, order="fcfs", priority_sessions=()):
    """Same network as ev_fleet_level_2_network() in the notebook @0fe273c."""
    if order == "fcfs":
        from acnportal.contrib.acnsim import StochasticNetwork

        network = StochasticNetwork(early_departure=True)
    else:
        network = ext.OrderedQueueNetwork(order=order, priority_sessions=priority_sessions, early_departure=True)
    voltage = cfg["voltage_v"]
    n = cfg["evse_per_line"]
    ids = {k: [f"{k}-{i}" for i in range(n[k])] for k in ("AB", "BC", "CA")}
    for k, phase in (("AB", 30), ("BC", -90), ("CA", 150)):
        for evse_id in ids[k]:
            network.register_evse(get_evse_by_type(evse_id, cfg["evse_type"]), voltage, phase)
    AB, BC, CA = (acnsim.Current(ids[k]) for k in ("AB", "BC", "CA"))
    I3a, I3b, I3c = AB - CA, BC - AB, CA - BC
    I2a, I2b, I2c = (1 / 4) * (I3a - I3c), (1 / 4) * (I3b - I3a), (1 / 4) * (I3c - I3b)
    # As run: primary uses 415 V, secondary uses 230 V.
    primary = capacity_kw * 1000 / 3 / 415
    secondary = capacity_kw * 1000 / 3 / 230
    for name, cur in (("A", I3a), ("B", I3b), ("C", I3c)):
        network.add_constraint(cur, secondary, name=f"Secondary {name}")
    for name, cur in (("A", I2a), ("B", I2b), ("C", I2c)):
        network.add_constraint(cur, primary, name=f"Primary {name}")
    return network, primary, secondary


def build_algorithm(alg, spec, cfg):
    if alg == "unctrl":
        a = algorithms.UncontrolledCharging()
    elif alg == "llf":
        a = algorithms.SortedSchedulingAlgo(algorithms.least_laxity_first)
    elif alg == "rr":
        a = algorithms.RoundRobin(algorithms.first_come_first_served, continuous_inc=1)
    elif alg == "mpc":
        obj = []
        if spec["sigma_high"] is None:
            obj.append(ada.ObjectiveComponent(ada.total_energy, spec["sigma"]))
        else:
            obj.append(ada.ObjectiveComponent(
                ext.tiered_total_energy, 1,
                dict(priority_sessions=tuple(spec["priority"]), sigma_high=spec["sigma_high"], sigma_low=spec["sigma"])))
        obj.append(ada.ObjectiveComponent(ada.tou_energy_cost))
        if spec["regulariser"] == "equal_share":
            obj.append(ada.ObjectiveComponent(ada.equal_share, spec["omega"]))
        elif spec["regulariser"] == "smooth":
            obj.append(ada.ObjectiveComponent(ext.smooth_rate_change, spec["omega"]))
        elif spec["regulariser"] != "none":
            raise ValueError(spec["regulariser"])
        a = ext.TimedAdaptiveSchedulingAlgorithm(
            obj, constraint_type=cfg["constraint_type"], solver=spec["solver"], quantize=cfg["quantize"],
            reallocate=cfg["reallocate"], peak_limit=cfg["peak_limit_a"], max_recompute=1)
    else:
        raise ValueError(alg)
    # As run: set on every algorithm (only MPC uses them).
    a.max_rate_estimator = algorithms.SimpleRampdown()
    a.estimate_max_rate = True
    return a


# ---------------------------------------------------------------------------
# One simulation
# ---------------------------------------------------------------------------
def run_one(spec, cfg, log_occupancy=False):
    tz = pytz.timezone(cfg["timezone"])
    start = tz.localize(datetime.strptime(cfg["start_date"], "%Y-%m-%d"))
    queue = spec["queue"]
    order = {"fcfs": "fcfs", "aq": "fcfs", "edf": "edf", "aq_priority": "priority"}[queue]
    network, primary_lim, secondary_lim = build_network(cfg, spec["capacity_kw"], order, spec["priority"])
    alg = build_algorithm(spec["algorithm"], spec, cfg)
    events = build_events(spec["sessions"], cfg)
    tariff, currency = ext.make_tariff(spec["tariff"], spec.get("flat_price"))
    signals = {"tariff": tariff}

    if queue in ("fcfs", "edf"):
        sim = acnsim.Simulator(network, alg, events, start, period=cfg["period_min"], signals=signals, verbose=False)
    else:
        cls = AQSimulator if queue == "aq" else ext.PriorityAdmissionSimulator
        sim = cls(network, alg, events, start, period=cfg["period_min"], signals=signals, verbose=False)
        sim.high_priority_ev_sessions = list(spec["priority"])  # simulator mutates this list
        sim.unplug_threshold_pct = spec["unplug_threshold_pct"]

    if log_occupancy:
        ext.log_occupancy(sim)
    random.seed(spec["station_seed"])  # StochasticNetwork picks a free EVSE with random.choice
    t0 = time.perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sim.run()
    run_time = time.perf_counter() - t0
    return sim, run_time, primary_lim, secondary_lim, currency


def summarise(run_id, spec, sim, run_time, primary_lim, secondary_lim, currency):
    prio = set(spec["priority"])
    evs = list(sim.ev_history.values())
    req = sum(ev.requested_energy for ev in evs)
    dlv = sum(ev.energy_delivered for ev in evs)
    p_req = sum(ev.requested_energy for ev in evs if ev.session_id in prio)
    p_dlv = sum(ev.energy_delivered for ev in evs if ev.session_id in prio)
    np_req, np_dlv = req - p_req, dlv - p_dlv
    met = [ev.remaining_demand < 0.1 for ev in evs]  # acnsim proportion_of_demands_met threshold
    p_met = [ev.remaining_demand < 0.1 for ev in evs if ev.session_id in prio]
    agg = analysis.aggregate_power(sim)
    cost = float(analysis.energy_cost(sim))
    cc = analysis.constraint_currents(sim, return_magnitudes=True)
    max_sec = max(float(np.max(np.abs(cc[f"Secondary {p}"]))) for p in "ABC")
    max_pri = max(float(np.max(np.abs(cc[f"Primary {p}"]))) for p in "ABC")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        unb = float(np.nanmean(analysis.current_unbalance(sim, [f"Secondary {p}" for p in "ABC"], "NEMA")))
    solves = getattr(sim.scheduler, "solve_log", [])
    st = [s[2] for s in solves]
    charged = sum(1 for ev in evs if ev.energy_delivered > 1e-6)
    return {
        "run_id": run_id,
        "mode": spec["mode"],
        "label": ALG_LABEL[spec["algorithm"]] if spec["algorithm"] != "mpc" else QUEUE_LABEL[queue_key(spec)],
        "algorithm": spec["algorithm"],
        "queue": spec["queue"],
        "capacity_kw": spec["capacity_kw"],
        "scenario": spec["scenario"],
        "session_set": spec["session_set"],
        "station_seed": spec["station_seed"],
        "n_sessions": len(evs),
        "n_priority": len(prio),
        "tariff": spec["tariff"],
        "currency": currency,
        "sigma": spec["sigma"],
        "sigma_high": spec["sigma_high"],
        "omega": spec["omega"],
        "regulariser": spec["regulariser"],
        "unplug_threshold_pct": spec["unplug_threshold_pct"],
        "solver": spec["solver"] if spec["algorithm"] == "mpc" else "",
        "fleet_requested_kwh": round(req, 4),
        "fleet_delivered_kwh": round(dlv, 4),
        "fleet_energy_pct": round(100 * dlv / req, 3) if req else np.nan,
        "fleet_sessions_met_pct": round(100 * np.mean(met), 3),
        "priority_requested_kwh": round(p_req, 4),
        "priority_delivered_kwh": round(p_dlv, 4),
        "priority_energy_pct": round(100 * p_dlv / p_req, 3) if p_req else np.nan,
        "priority_sessions_met_pct": round(100 * np.mean(p_met), 3) if p_met else np.nan,
        "nonpriority_energy_pct": round(100 * np_dlv / np_req, 3) if np_req else np.nan,
        "total_cost": round(cost, 4),
        "cost_per_kwh": round(cost / dlv, 5) if dlv else np.nan,
        "cost_per_session": round(cost / len(evs), 4),
        "cost_per_charged_ev": round(cost / charged, 4) if charged else np.nan,
        "evs_charged": charged,
        "peak_kw": round(float(np.max(agg)), 3),
        "max_utilisation_pct": round(100 * float(np.max(agg)) / spec["capacity_kw"], 3),
        "current_unbalance_nema_mean": round(unb, 4),
        "primary_limit_a": round(primary_lim, 3),
        "secondary_limit_a": round(secondary_lim, 3),
        "max_primary_a": round(max_pri, 3),
        "max_secondary_a": round(max_sec, 3),
        "aq_unplugs": len(getattr(sim, "aq_unplug_log", [])),
        "priority_preemptions": len(getattr(sim, "preempt_log", [])),
        "left_without_charge": len(evs) - charged,
        "n_solves": len(st),
        "solve_time_total_s": round(sum(st), 3) if st else 0,
        "solve_time_mean_s": round(float(np.mean(st)), 4) if st else 0,
        "solve_time_max_s": round(float(np.max(st)), 4) if st else 0,
        "run_time_s": round(run_time, 3),
        "status": "ok",
    }


def queue_key(spec):
    return spec["queue"]


def session_rows(run_id, spec, sim):
    prio = set(spec["priority"])
    aq = {x[1] for x in getattr(sim, "aq_unplug_log", [])}
    pre = {x[1] for x in getattr(sim, "preempt_log", [])}
    out = []
    for ev in sim.ev_history.values():
        out.append({
            "run_id": run_id,
            "session_id": ev.session_id,
            "priority": int(ev.session_id in prio),
            "arrival_period": ev.arrival,
            "departure_period": ev.departure,
            "requested_kwh": round(ev.requested_energy, 4),
            "delivered_kwh": round(ev.energy_delivered, 4),
            "delivered_pct": round(100 * ev.energy_delivered / ev.requested_energy, 3),
            "met": int(ev.remaining_demand < 0.1),
            "last_station": ev.station_id,
            "aq_unplugged": int(ev.session_id in aq),
            "preempted": int(ev.session_id in pre),
        })
    return out


def current_rows(run_id, spec, sim, primary_lim, secondary_lim):
    cc = analysis.constraint_currents(sim, return_magnitudes=True)
    agg = analysis.aggregate_power(sim)
    arr = [s["arrival"] for s in spec["sessions"]]
    dep = [s["departure"] for s in spec["sessions"]]
    t0, t1 = max(0, min(arr) - 6), min(len(agg), max(dep) + 6)
    rows = []
    for t in range(t0, t1):
        clock = sim.start + timedelta(minutes=sim.period * t)
        r = {"run_id": run_id, "t": t, "clock": clock.strftime("%Y-%m-%d %H:%M"), "aggregate_kw": round(float(agg[t]), 4)}
        for side in ("Primary", "Secondary"):
            for p in "ABC":
                r[f"{side} {p} (A)"] = round(float(np.abs(cc[f"{side} {p}"][t])), 4)
        r["primary_limit_a"], r["secondary_limit_a"] = round(primary_lim, 3), round(secondary_lim, 3)
        rows.append(r)
    return rows


# ---------------------------------------------------------------------------
# Run matrices for each mode
# ---------------------------------------------------------------------------
def base_spec(cfg, args):
    return dict(
        solver=args.solver or cfg["solver"], tariff=cfg["tariff"], flat_price=cfg.get("flat_price"),
        sigma=cfg["sigma"], sigma_high=cfg["sigma_high"], omega=cfg["omega"], regulariser=cfg["regulariser"],
        unplug_threshold_pct=cfg["unplug_threshold_pct"],
    )


def specs_for_mode(mode, cfg, args):
    b = base_spec(cfg, args)
    sessions = sessions_from_csv(os.path.join(HERE, cfg["session_file"]))
    s1 = list(cfg["priority_scenario1"])
    caps = args.capacities or cfg["capacities_kw"]
    seeds = args.station_seeds if args.station_seeds is not None else cfg["station_seeds"]
    specs = []

    def add(**kw):
        d = dict(b)
        d.update(kw)
        d["mode"] = mode
        specs.append(d)

    if mode == "asrun":
        scen = [("S1", s1)]
        if cfg["scenario2"]["enabled"]:
            s2 = pick_priority(sessions, s1, cfg["scenario2"]["fraction"], cfg["scenario2"]["seed"])
            scen.append(("S2-placeholder", s2))
        for seed in seeds:
            for cap in caps:
                add(algorithm="unctrl", queue="fcfs", capacity_kw=cap, scenario="S1", priority=s1,
                    sessions=sessions, session_set="asrun_20", station_seed=seed)
                for name, pr in scen:
                    for q in ("fcfs", "aq"):
                        add(algorithm="mpc", queue=q, capacity_kw=cap, scenario=name, priority=pr,
                            sessions=sessions, session_set="asrun_20", station_seed=seed)
                if args.with_heuristics:
                    for alg in ("llf", "rr"):
                        for q in ("fcfs", "aq"):
                            add(algorithm=alg, queue=q, capacity_kw=cap, scenario="S1", priority=s1,
                                sessions=sessions, session_set="asrun_20", station_seed=seed)
    elif mode == "edf":
        for seed in seeds:
            for cap in caps:
                for q in cfg["edf_mode"]["queues"]:
                    add(algorithm="mpc", queue=q, capacity_kw=cap, scenario="S1", priority=s1,
                        sessions=sessions, session_set="asrun_20", station_seed=seed)
    elif mode == "seeds":
        m = cfg["seeds_mode"]
        for seed in m["seeds"]:
            ss = sessions_from_gmm(cfg, m["sessions_per_day"], seed)
            pr = pick_priority(ss, [], m["priority_fraction"], seed)
            for cap in (args.capacities or m["capacities_kw"]):
                add(algorithm="unctrl", queue="fcfs", capacity_kw=cap, scenario="S1-like", priority=pr,
                    sessions=ss, session_set=f"gmm_seed{seed}", station_seed=seed)
                for q in m["queues"]:
                    add(algorithm="mpc", queue=q, capacity_kw=cap, scenario="S1-like", priority=pr,
                        sessions=ss, session_set=f"gmm_seed{seed}", station_seed=seed)
    elif mode == "sensitivity":
        m = cfg["sensitivity_mode"]
        for cap in (args.capacities or m["capacities_kw"]):
            for tariff in m["tariffs"]:
                for sigma in m["sigmas"]:
                    for q in m["queues"]:
                        add(algorithm="mpc", queue=q, capacity_kw=cap, scenario="S1", priority=s1,
                            sessions=sessions, session_set="asrun_20", station_seed=seeds[0],
                            tariff=tariff, sigma=sigma)
    elif mode == "thesis_variant":
        m = cfg["thesis_variant_mode"]
        for seed in seeds:
            for cap in caps:
                for q in m["queues"]:
                    add(algorithm="mpc", queue=q, capacity_kw=cap, scenario="S1", priority=s1,
                        sessions=sessions, session_set="asrun_20", station_seed=seed,
                        sigma=m["sigma"], sigma_high=m["sigma_high"], regulariser=m["regulariser"],
                        omega=m["omega"], unplug_threshold_pct=m["unplug_threshold_pct"], tariff=m["tariff"])
    else:
        raise ValueError(mode)
    return specs


def write_csv(path, rows):
    if not rows:
        return
    cols = []
    for r in rows:
        for k in r:
            if k not in cols:
                cols.append(k)
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


def compare_to_notebooks(runs, out_path):
    """Join rerun fleet results to the metrics stored in the notebooks."""
    nb_path = os.path.join(HERE, "data", "notebook_stored_metrics.csv")
    with open(nb_path) as fh:
        nb = list(csv.DictReader(fh))
    key_map = {("mpc", "aq"): ("modified (AQ)", "MPC"), ("mpc", "fcfs"): ("acnsim stock (no AQ)", "MPC_withoutAQ"),
               ("unctrl", "fcfs"): ("modified (AQ)", "Unctrl"), ("llf", "aq"): ("modified (AQ)", "LLF"),
               ("rr", "aq"): ("modified (AQ)", "RR"), ("llf", "fcfs"): ("acnsim stock (no AQ)", "LLF"),
               ("rr", "fcfs"): ("acnsim stock (no AQ)", "RR")}
    rows = []
    for r in runs:
        if r.get("status") != "ok" or r["scenario"] != "S1":
            continue
        k = key_map.get((r["algorithm"], r["queue"]))
        if not k:
            continue
        match = [n for n in nb if n["simulator"] == k[0] and n["Algorithm"] == k[1] and int(n["capacity"]) == r["capacity_kw"]]
        if not match:
            continue
        n = match[0]
        rows.append({
            "label": r["label"], "algorithm": r["algorithm"], "queue": r["queue"], "capacity_kw": r["capacity_kw"],
            "station_seed": r["station_seed"], "solver": r["solver"],
            "rerun_fleet_energy_pct": r["fleet_energy_pct"], "notebook_fleet_energy_pct": float(n["Energy Delivered (%)"]),
            "diff_pp": round(r["fleet_energy_pct"] - float(n["Energy Delivered (%)"]), 3),
            "rerun_cost": r["total_cost"], "notebook_cost": float(n["energy_cost"]),
            "rerun_peak_kw": r["peak_kw"], "notebook_peak_kw": float(n["Peak (kW)"]),
        })
    write_csv(out_path, rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", default="asrun",
                    choices=["asrun", "edf", "seeds", "sensitivity", "thesis_variant", "all", "final"])
    ap.add_argument("--config", default=os.path.join(HERE, "ch3_config.json"))
    ap.add_argument("--solver", default=None, help="override solver, e.g. ECOS or CLARABEL")
    ap.add_argument("--capacities", type=int, nargs="+", default=None)
    ap.add_argument("--station-seeds", type=int, nargs="+", default=None)
    ap.add_argument("--with-heuristics", action="store_true", help="asrun mode: also LLF and RR, as in the notebooks")
    ap.add_argument("--quick", action="store_true", help="smoke test: capacities 40 and 60 only")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(HERE), "results", "ch3_rerun"))
    ap.add_argument("--workers", type=int, default=None, help="final mode: runs at the same time (default: half the CPU threads, at most 8)")
    args = ap.parse_args()
    cfg = load_config(args.config)
    if args.mode == "final":
        if args.capacities or args.station_seeds or args.with_heuristics:
            ap.error("--mode final takes its settings from ch3_config.json; only --solver, --workers, --quick and --out can be added")
        import ch3_final

        sys.exit(ch3_final.run_final(args, cfg))
    if args.quick and not args.capacities:
        args.capacities = [40, 60]

    modes = ["asrun", "edf", "seeds", "sensitivity", "thesis_variant"] if args.mode == "all" else [args.mode]
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    for mode in modes:
        if args.quick and mode == "seeds":
            cfg = copy.deepcopy(cfg)
            cfg["seeds_mode"]["seeds"] = cfg["seeds_mode"]["seeds"][:2]
        specs = specs_for_mode(mode, cfg, args)
        out_dir = os.path.join(args.out, f"{mode}_{stamp}")
        os.makedirs(out_dir, exist_ok=True)
        runs, sess, curr, solves = [], [], [], []
        print(f"[{mode}] {len(specs)} runs -> {out_dir}")
        for i, spec in enumerate(specs):
            run_id = f"{mode}-{i:03d}"
            tag = f"{spec['algorithm']}/{spec['queue']}/{spec['capacity_kw']}kW/{spec['scenario']}/seed{spec['station_seed']}"
            try:
                sim, rt, pl, sl, cur = run_one(spec, cfg)
                row = summarise(run_id, spec, sim, rt, pl, sl, cur)
                runs.append(row)
                sess += session_rows(run_id, spec, sim)
                if spec["capacity_kw"] == cfg["currents_capacity_kw"] and mode in ("asrun", "thesis_variant"):
                    curr += current_rows(run_id, spec, sim, pl, sl)
                for t, n_act, secs in getattr(sim.scheduler, "solve_log", []):
                    solves.append({"run_id": run_id, "t": t, "n_active": n_act, "seconds": round(secs, 5)})
                print(f"  {run_id} {tag}: fleet {row['fleet_energy_pct']}%, priority {row['priority_energy_pct']}%, "
                      f"cost {row['total_cost']} {row['currency']}, {rt:.1f}s")
            except Exception as e:  # keep going; record the failure
                runs.append({"run_id": run_id, "mode": mode, "algorithm": spec["algorithm"], "queue": spec["queue"],
                             "capacity_kw": spec["capacity_kw"], "scenario": spec["scenario"],
                             "station_seed": spec["station_seed"], "status": f"error: {type(e).__name__}: {e}"})
                print(f"  {run_id} {tag}: ERROR {type(e).__name__}: {e}")
                traceback.print_exc(limit=2)
        write_csv(os.path.join(out_dir, "runs.csv"), runs)
        write_csv(os.path.join(out_dir, "sessions.csv"), sess)
        write_csv(os.path.join(out_dir, "phase_currents.csv"), curr)
        write_csv(os.path.join(out_dir, "solves.csv"), solves)
        if mode == "asrun":
            compare_to_notebooks(runs, os.path.join(out_dir, "comparison_to_notebooks.csv"))
        with open(os.path.join(out_dir, "config_used.json"), "w") as fh:
            json.dump({"config": cfg, "args": vars(args)}, fh, indent=2, default=str)
        print(f"[{mode}] done")


if __name__ == "__main__":
    main()
