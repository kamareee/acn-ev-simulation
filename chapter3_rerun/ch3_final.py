"""The final Chapter 3 runs (plan items R3-A to R3-D), for the thesis.

Start it through run_ch3.py:

    uv run python run_ch3.py --mode final

What it runs (settings are in ch3_config.json, block "final_mode"):

  R3-A  10 random days x 4 capacities x 3 queue rules, 20 % and 35 % priority,
        plus the old queue rule at one capacity
  R3-B  the original CPESE day with the original (California) prices
  R3-C  time-of-use prices against a flat price, for two values of sigma, 3 days
  R3-D  phase currents at 45 kW with the true limits
  R3-X  even-sharing term switched off (the "on" case is already in R3-A)

Each finished run is saved in its own file straight away. If the run stops
(power cut, Ctrl+C), start the same command again: finished runs are kept, and
only missing, failed or out-of-date ones are run.
"""
import csv
import gzip
import hashlib
import json
import multiprocessing
import os
import platform
import signal
import subprocess
import sys
import time
import traceback
import zipfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timedelta

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import numpy as np  # noqa: E402

import run_ch3 as R  # noqa: E402

DAYS_FILE = os.path.join("data", "random_days_30.csv")
CODE_FILES = ["run_ch3.py", "ch3_extensions.py", "ch3_final.py", DAYS_FILE,
              os.path.join("data", "sessions_asrun_20.csv"),
              os.path.join("asrun_0fe273c", "aq_simulator.py"),
              os.path.join("asrun_0fe273c", "adacharge", "modified_adacharge.py"),
              os.path.join("asrun_0fe273c", "adacharge", "modified_adaptive_charging_optimization.py"),
              os.path.join("asrun_0fe273c", "adacharge", "modified_postprocessing.py"),
              os.path.join("asrun_0fe273c", "adacharge", "modified_utils.py")]


# ---------------------------------------------------------------------------
# Random days (fixed in a CSV so every computer uses exactly the same days)
# ---------------------------------------------------------------------------
def make_days(cfg, path):
    """Draw the random days and their priority EVs. Only needed once."""
    m = cfg["final_mode"]
    rows = []
    for seed in range(m["days_in_file"]):
        ss = R.sessions_from_gmm(cfg, m["sessions_per_day"], seed)
        pr = {int(100 * f): set(R.pick_priority(ss, [], f, seed)) for f in m["priority_shares"]}
        for s in ss:
            rows.append(dict(day=seed, session_id=s["session_id"], arrival_period=s["arrival"],
                             departure_period=s["departure"], requested_kwh=repr(s["requested_kwh"]),
                             **{f"priority_{k}": int(s["session_id"] in v) for k, v in pr.items()}))
    R.write_csv(path, rows)


def load_days(path):
    days = {}
    with open(path) as fh:
        for r in csv.DictReader(fh):
            d = days.setdefault(int(r["day"]), dict(sessions=[], priority={}))
            d["sessions"].append(dict(session_id=r["session_id"], arrival=int(r["arrival_period"]),
                                      departure=int(r["departure_period"]), requested_kwh=float(r["requested_kwh"])))
            for k in r:
                if k.startswith("priority_"):
                    lst = d["priority"].setdefault(int(k.split("_")[1]), [])
                    if int(r[k]):
                        lst.append(r["session_id"])
    return days


# ---------------------------------------------------------------------------
# List of runs
# ---------------------------------------------------------------------------
def build_jobs(cfg, args):
    m = cfg["final_mode"]
    days = load_days(os.path.join(HERE, DAYS_FILE))
    n_days, caps, asrun_caps = m["days"], m["capacities_kw"], m["asrun_capacities_kw"]
    sens, asrun_seeds = m["sensitivity"], m["asrun_station_seeds"]
    if args.quick:
        n_days, caps, asrun_caps, asrun_seeds = 2, [40, 85], [40], [0]
        sens = dict(sens, days=1, capacities_kw=[40])
    b = R.base_spec(cfg, args)
    b.update(tariff=m["tariff"], flat_price=None)
    jobs = []

    def add(part, name, reports, save_traces=False, **kw):
        # reports: list of (label, priority list). FCFS, EDF and uncontrolled do
        # not use the priority list, so one run is reported for both shares.
        spec = dict(b, algorithm="mpc", mode=f"final_{part}", scenario=reports[0][0], priority=reports[0][1])
        spec.update(kw)
        jobs.append(dict(job_id=f"{part}_{name}", part=part, spec=spec, reports=reports, save_traces=save_traces))

    # R3-A
    for d in range(n_days):
        day = days[d]
        shares = [(f"{k}%", v) for k, v in sorted(day["priority"].items())]
        common = dict(sessions=day["sessions"], session_set=f"day{d:02d}", station_seed=d)
        for cap in caps:
            tag = f"day{d:02d}_{cap}kW"
            add("A", f"{tag}_unctrl", shares, algorithm="unctrl", queue="fcfs", capacity_kw=cap, **common)
            for q in ("fcfs", "edf"):
                add("A", f"{tag}_{q}", shares, queue=q, capacity_kw=cap, **common)
            for sh in shares:
                add("A", f"{tag}_aq_priority_{sh[0][:-1]}", [sh], queue="aq_priority", capacity_kw=cap, **common)
            if cap in m["old_queue_capacities_kw"]:  # queue as coded for the CPESE paper, for the footnote
                add("A", f"{tag}_aq_20", shares[:1], queue="aq", capacity_kw=cap, **common)

    # R3-B: original day, original prices, original code
    s0 = R.sessions_from_csv(os.path.join(HERE, cfg["session_file"]))
    s1 = [("S1", list(cfg["priority_scenario1"]))]
    for seed in asrun_seeds:
        common = dict(sessions=s0, session_set="asrun_20", station_seed=seed, tariff="sce")
        for cap in asrun_caps:
            tag = f"seed{seed}_{cap}kW"
            add("B", f"{tag}_unctrl", s1, algorithm="unctrl", queue="fcfs", capacity_kw=cap, **common)
            for alg in ("mpc", "llf", "rr"):
                for q in ("fcfs", "aq"):
                    add("B", f"{tag}_{alg}_{q}", s1, algorithm=alg, queue=q, capacity_kw=cap, **common)

    # R3-C: prices x sigma, thesis method, 20 % priority
    for d in range(sens["days"]):
        day = days[d]
        sh = [("20%", day["priority"][20])]
        for cap in sens["capacities_kw"]:
            for tariff in (m["tariff"], "flat"):
                for sigma in sens["sigmas"]:
                    add("C", f"day{d:02d}_{cap}kW_{tariff}_sigma{sigma}", sh, queue="aq_priority", capacity_kw=cap,
                        sessions=day["sessions"], session_set=f"day{d:02d}", station_seed=d, sigma=sigma,
                        tariff=tariff, flat_price=m["flat_price"] if tariff == "flat" else None, save_traces=True)

    # R3-D: phase currents and per-EV rates, original day and random day 0
    day0 = days[0]
    for label, ss, rep, seed in (("asrun_20", s0, s1, 0), ("day00", day0["sessions"], [("20%", day0["priority"][20])], 0)):
        for alg, q in (("unctrl", "fcfs"), ("mpc", "aq_priority")):
            add("D", f"{label}_{alg}", rep, algorithm=alg, queue=q, capacity_kw=cfg["currents_capacity_kw"],
                sessions=ss, session_set=label, station_seed=seed, save_traces=True)

    # R3-X: even-sharing term off
    for d in range(sens["days"]):
        day = days[d]
        for cap in sens["capacities_kw"]:
            add("X", f"day{d:02d}_{cap}kW_nosharing", [("20%", day["priority"][20])], queue="aq_priority",
                capacity_kw=cap, sessions=day["sessions"], session_set=f"day{d:02d}", station_seed=d,
                regulariser="none")
    return jobs


# ---------------------------------------------------------------------------
# One run (executed in a worker process)
# ---------------------------------------------------------------------------
def init_worker():
    """One solver thread per process, so several processes do not compete."""
    import cvxpy as cp

    if getattr(cp.Problem.solve, "_ch3_wrapped", False):
        return
    original = cp.Problem.solve

    def solve(self, *a, **kw):
        if kw.get("solver") == "MOSEK":
            kw.setdefault("mosek_params", {"MSK_IPAR_NUM_THREADS": 1})
        return original(self, *a, **kw)

    solve._ch3_wrapped = True
    cp.Problem.solve = solve


def energy_by_band(sim):
    """kWh drawn in the peak, shoulder and off-peak hours of the Chapter 4 tariff."""
    names = {0.32: "peak", 0.21: "shoulder", 0.18: "offpeak"}
    tariff, _ = R.ext.make_tariff("aud_ch4")
    out = dict.fromkeys(names.values(), 0.0)
    for t, kw in enumerate(R.analysis.aggregate_power(sim)):
        price = tariff.get_tariff(sim.start + timedelta(minutes=sim.period * t))
        out[names[price]] += float(kw) * sim.period / 60
    return {f"kwh_{k}": round(v, 4) for k, v in out.items()}


def rate_rows(run_id, sim):
    """Charging current of every EV in every 5-minute step it was charging."""
    rows, where = [], {}
    ids = sim.network.station_ids
    # Which EV sat at which charger is rebuilt from the simulator's own log.
    for t, station, session in sim.occupancy_log:
        where[(t, station)] = session
    for t in range(sim.charging_rates.shape[1]):
        for i, st in enumerate(ids):
            ses = where.get((t, st))
            if ses is not None:
                clock = sim.start + timedelta(minutes=sim.period * t)
                rows.append(dict(run_id=run_id, t=t, clock=clock.strftime("%Y-%m-%d %H:%M"), station_id=st,
                                 session_id=ses, current_a=round(float(sim.charging_rates[i, t]), 4)))
    return rows


def init_pool_worker():
    # Ctrl+C is handled by the main process, which then stops the workers.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    init_worker()


def run_job(job):
    spec = job["spec"]
    out = dict(job_id=job["job_id"], fingerprint=job["fingerprint"], status="ok")
    try:
        sim, rt, pl, sl, cur = R.run_one(spec, job["cfg"], log_occupancy=job["save_traces"])
        runs, sess = [], []
        bands = energy_by_band(sim)
        for label, prio in job["reports"]:
            sp = dict(spec, scenario=label, priority=prio)
            rid = f"{job['job_id']}|{label}"
            row = R.summarise(rid, sp, sim, rt, pl, sl, cur)
            row.update(job_id=job["job_id"], part=job["part"], flat_price=spec["flat_price"], **bands)
            runs.append(row)
            sess += R.session_rows(rid, sp, sim)
        out.update(runs=runs, sessions=sess,
                   solves=[dict(job_id=job["job_id"], t=int(t), n_active=int(n), seconds=round(s, 5))
                           for t, n, s in getattr(sim.scheduler, "solve_log", [])])
        if job["save_traces"]:
            out["currents"] = R.current_rows(runs[0]["run_id"], spec, sim, pl, sl)
            out["rates"] = rate_rows(runs[0]["run_id"], sim)
    except Exception as e:  # keep going; the failure is recorded and retried next time
        out.update(status="error", error=f"{type(e).__name__}: {e}", trace=traceback.format_exc()[-3000:])
    path = job["path"]
    with gzip.open(path + ".tmp", "wt", encoding="utf-8") as fh:
        json.dump(out, fh, default=float)
    os.replace(path + ".tmp", path)
    return dict(job_id=job["job_id"], status=out["status"], error=out.get("error"))


def read_part(path):
    try:
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, EOFError, ValueError):
        return None


# ---------------------------------------------------------------------------
# Checks before the run
# ---------------------------------------------------------------------------
def check_solver(solver):
    """Solve a tiny problem of the same kind. Stop with a clear message if it fails."""
    import cvxpy as cp

    init_worker()
    x = cp.Variable(2)
    prob = cp.Problem(cp.Maximize(cp.sum(x) - 1e-3 * cp.sum_squares(x)), [cp.norm(x) <= 1, x >= 0])
    try:
        prob.solve(solver=solver)
        ok = prob.status in ("optimal", "optimal_inaccurate") and abs(float(x.value[0]) - 0.7071) < 1e-2
        why = f"status {prob.status}"
    except Exception as e:
        ok, why = False, f"{type(e).__name__}: {e}"
    if ok:
        print(f"Solver check: {solver} works.")
        return
    print(f"\nSolver check FAILED for {solver}. Nothing was run.\n  {why}\n")
    if solver == "MOSEK":
        lic = os.environ.get("MOSEKLM_LICENSE_FILE") or os.path.join(os.path.expanduser("~"), "mosek", "mosek.lic")
        print(f"  Licence file expected at: {lic}")
        print(f"  File found there: {'yes (it may have expired, or be for another computer or version)' if os.path.exists(lic) else 'no'}")
        print("  Free academic licence: https://www.mosek.com/products/academic-licenses/")
    sys.exit(2)


def file_hash(path):
    # Line endings are ignored: Git on Windows may change them.
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read().replace(b"\r\n", b"\n")).hexdigest()


def git_commit():
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=HERE, capture_output=True, text=True).stdout.strip()
    except OSError:
        return ""


def versions():
    from importlib import metadata

    out = {"python": platform.python_version()}
    for p in ("acnportal", "adacharge", "cvxpy", "mosek", "ecos", "numpy", "scipy", "pandas", "scikit-learn"):
        try:
            out[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            out[p] = None
    return out


# ---------------------------------------------------------------------------
# Whole run
# ---------------------------------------------------------------------------
def run_final(args, cfg):
    solver = args.solver or cfg["solver"]
    check_solver(solver)
    jobs = build_jobs(cfg, args)
    name = f"final_{solver}{'_quick' if args.quick else ''}"
    out_dir = os.path.join(args.out, name)
    parts = os.path.join(out_dir, "parts")
    os.makedirs(parts, exist_ok=True)

    code = {f.replace(os.sep, "/"): file_hash(os.path.join(HERE, f)) for f in CODE_FILES}
    todo = []
    for j in jobs:
        key = json.dumps([j["spec"], j["reports"], j["save_traces"], cfg, code], sort_keys=True)
        j.update(cfg=cfg, fingerprint=hashlib.sha256(key.encode()).hexdigest()[:16],
                 path=os.path.join(parts, j["job_id"] + ".json.gz"))
        old = read_part(j["path"]) if os.path.exists(j["path"]) else None
        if not (old and old["status"] == "ok" and old["fingerprint"] == j["fingerprint"]):
            todo.append(j)

    workers = args.workers or max(1, min(8, (os.cpu_count() or 2) // 2))
    n_mpc = sum(j["spec"]["algorithm"] == "mpc" for j in jobs)
    print(f"{len(jobs)} runs ({n_mpc} with the optimiser), {len(jobs) - len(todo)} already done, "
          f"{len(todo)} to do, {workers} at a time.\nResults: {out_dir}")
    # Optimiser runs take seconds, the others a fraction of one: count only the former for the time left.
    todo.sort(key=lambda j: j["spec"]["algorithm"] != "mpc")
    left = total = sum(j["spec"]["algorithm"] == "mpc" for j in todo)
    alg = {j["job_id"]: j["spec"]["algorithm"] for j in todo}
    t0, failed = time.time(), 0
    if todo:
        ctx = multiprocessing.get_context("spawn")  # same behaviour on Windows, Mac and Linux
        with ProcessPoolExecutor(workers, mp_context=ctx, initializer=init_pool_worker) as pool:
            futures = [pool.submit(run_job, j) for j in todo]
            try:
                for n, f in enumerate(as_completed(futures), 1):
                    r = f.result()
                    left -= alg[r["job_id"]] == "mpc"
                    if r["status"] != "ok":
                        failed += 1
                        print(f"  FAILED {r['job_id']}: {r['error']}", flush=True)
                        if failed >= 10 and failed == n:
                            print("The first 10 runs all failed, so stopping here.")
                            break
                    if n % 25 == 0 or n == len(todo):
                        el = time.time() - t0
                        eta = el / (total - left) * left if total > left else 0
                        print(f"  {n}/{len(todo)} done, {el / 60:.0f} min so far, about {eta / 60:.0f} min left", flush=True)
            except KeyboardInterrupt:
                print("\nStopped. Finished runs are saved; start the same command to continue.", flush=True)
                for p in list(pool._processes.values()):
                    p.terminate()
                os._exit(1)  # do not wait for the pool; it can hang after an interrupt
            for f in futures:
                f.cancel()
    return collect(jobs, out_dir, name, solver, workers, code, cfg, time.time() - t0, len(todo))


def collect(jobs, out_dir, name, solver, workers, code, cfg, seconds, n_run):
    tables = {k: [] for k in ("runs", "sessions", "solves", "currents", "rates")}
    failures = []
    for j in jobs:
        p = read_part(j["path"]) if os.path.exists(j["path"]) else None
        if p is None or p["status"] != "ok" or p["fingerprint"] != j["fingerprint"]:
            failures.append(dict(job_id=j["job_id"], error=(p or {}).get("error") or "not run",
                                 trace=(p or {}).get("trace", "")))
            continue
        for k in tables:
            tables[k] += p.get(k, [])
    files = {"runs": "runs.csv", "sessions": "sessions.csv", "solves": "solves.csv",
             "currents": "phase_currents.csv", "rates": "charging_rates.csv"}
    for k, f in files.items():
        R.write_csv(os.path.join(out_dir, f), tables[k])
    # Always written, so an empty file means "nothing failed".
    with open(os.path.join(out_dir, "failed_runs.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["job_id", "error", "trace"])
        w.writeheader()
        w.writerows(failures)
    R.compare_to_notebooks([r for r in tables["runs"] if r["part"] == "B"],
                           os.path.join(out_dir, "comparison_to_notebooks.csv"))
    manifest = dict(finished=datetime.now().isoformat(timespec="seconds"), solver=solver, workers=workers,
                    runs_expected=len(jobs), runs_ok=len(jobs) - len(failures), runs_failed=len(failures),
                    runs_in_last_session=n_run, minutes_in_last_session=round(seconds / 60, 1),
                    git_commit=git_commit(), system=f"{platform.system()} {platform.release()} {platform.machine()}",
                    cpu_count=os.cpu_count(), versions=versions(), file_sha256=code, config=cfg)
    with open(os.path.join(out_dir, "manifest.json"), "w") as fh:
        json.dump(manifest, fh, indent=2)
    tag = "INCOMPLETE_" if failures else ""
    zip_path = os.path.join(os.path.dirname(out_dir), f"ch3_{tag}{name}.zip")
    other = os.path.join(os.path.dirname(out_dir), f"ch3_{'' if failures else 'INCOMPLETE_'}{name}.zip")
    if os.path.exists(other):
        os.remove(other)  # never leave a complete and an incomplete zip side by side
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
        for f in list(files.values()) + ["failed_runs.csv", "comparison_to_notebooks.csv", "manifest.json"]:
            p = os.path.join(out_dir, f)
            if os.path.exists(p):
                z.write(p, f)
        z.write(os.path.join(HERE, DAYS_FILE), "random_days_30.csv")
    print(f"\n{len(jobs) - len(failures)} of {len(jobs)} runs finished without errors.")
    if failures:
        print("Some runs failed (see failed_runs.csv). Start the same command to try only those again.")
    print(f"Upload this file: {zip_path} ({os.path.getsize(zip_path) / 1e6:.1f} MB)")
    return 1 if failures else 0
