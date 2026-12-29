"""Additions used by run_ch3.py that are NOT part of the as-run Chapter 3 code.

Everything here is either
  * bookkeeping that does not change behaviour (timing, tariffs used only when
    asked for), or
  * an opt-in variant for the planned extra runs (EDF queue, priority-admission
    queue, tier-specific sigma, smoothing regulariser).

The defaults in run_ch3.py never touch the behavioural variants, so a default
run uses only the frozen as-run code in asrun_0fe273c/ plus acnportal.
"""
from collections import OrderedDict
from datetime import timedelta
import time

import cvxpy as cp
import numpy as np

from acnportal.acnsim.network.charging_network import ChargingNetwork
from acnportal.contrib.acnsim import StochasticNetwork

from asrun_0fe273c.adacharge import modified_adacharge as ada
from asrun_0fe273c.aq_simulator import Simulator as AQSimulator


# ---------------------------------------------------------------------------
# Tariffs
# ---------------------------------------------------------------------------
class StepTariff:
    """Daily step tariff in $/kWh, same every day, no demand charge.

    `steps` is a list of (hour_start, price). Prices hold until the next step.
    Implements the two methods ACN-Sim calls on signals['tariff'].
    """

    def __init__(self, name, steps):
        self.name = name
        self.steps = sorted(steps)

    def price_at_hour(self, h):
        price = self.steps[-1][1]
        for start, p in self.steps:
            if h >= start:
                price = p
        return price

    def get_tariffs(self, start, length, period):
        out = []
        for i in range(length):
            t = start + timedelta(minutes=period * i)
            out.append(self.price_at_hour(t.hour + t.minute / 60))
        return out

    def get_tariff(self, dt):
        return self.price_at_hour(dt.hour + dt.minute / 60)

    def get_demand_charge(self, start):
        return 0.0

    def daily_mean(self):
        return float(np.mean([self.price_at_hour(m / 60) for m in range(0, 1440, 5)]))


# Approximate step version of thesis Fig 3.2 (ch3_tou_price.png), read off the
# plot by eye. The plot draws ramps between levels and starts at 0 $/kWh at
# 12 pm, which looks like a plotting artefact. Confirm against Nimalsiri et
# al. (2021) before using these numbers in the thesis.
AUD_FIG32_STEPS = [
    (0.0, 0.15),   # 11 pm - 3 am plateau
    (3.5, 0.23),   # ~4 am - 12 pm
    (13.0, 0.21),  # ~1 pm - 5 pm shoulder
    (17.5, 0.54),  # ~6 pm - 9 pm peak
    (21.5, 0.21),  # ~10 pm
    (22.5, 0.15),
]


# The tariff used for the final Chapter 3 runs: the Chapter 4 tariff, so both
# chapters use the same prices. Source: kamareee/aqps-ev-simulation, commit
# 1e920c6, config/experiments.yaml; the paper there cites Nimalsiri et al. (2021).
# Hours are local clock hours of the simulated day. Same prices every day.
AUD_CH4_STEPS = [
    (0.0, 0.18),   # off-peak 22:00 - 07:00
    (7.0, 0.21),   # shoulder 07:00 - 15:00
    (15.0, 0.32),  # peak 15:00 - 21:00
    (21.0, 0.21),  # shoulder 21:00 - 22:00
    (22.0, 0.18),
]


def make_tariff(kind, flat_price=None):
    """Return (tariff_object, currency_label)."""
    if kind == "sce":
        # As run: acnportal's own tariff package at commit 0fe273c.
        from acnportal.signals.tariffs.tou_tariff import TimeOfUseTariff

        return TimeOfUseTariff("sce_tou_ev_4_march_2019"), "USD"
    if kind == "aud_ch4":
        return StepTariff("aud_ch4", AUD_CH4_STEPS), "AUD"
    if kind == "aud_fig32":
        return StepTariff("aud_fig32", AUD_FIG32_STEPS), "AUD"
    if kind == "flat":
        if flat_price is None:
            flat_price = StepTariff("tmp", AUD_FIG32_STEPS).daily_mean()
        return StepTariff("flat", [(0.0, flat_price)]), "AUD"
    raise ValueError(f"unknown tariff {kind}")


# ---------------------------------------------------------------------------
# Networks with different waiting-queue orders (new, opt-in)
# ---------------------------------------------------------------------------
class OrderedQueueNetwork(StochasticNetwork):
    """StochasticNetwork whose waiting queue is served in a chosen order.

    order = "fcfs"      -> identical to StochasticNetwork (as run)
    order = "edf"       -> earliest departure first        (S3-2 baseline)
    order = "priority"  -> priority sessions first, then FCFS
    """

    def __init__(self, order="fcfs", priority_sessions=(), **kwargs):
        super().__init__(**kwargs)
        self.order = order
        self.priority_sessions = set(priority_sessions)

    def _next_waiting_key(self):
        keys = list(self.waiting_queue.keys())
        if self.order == "fcfs" or len(keys) <= 1:
            return keys[0]
        if self.order == "edf":
            return min(keys, key=lambda k: (self.waiting_queue[k].departure, keys.index(k)))
        if self.order == "priority":
            return min(keys, key=lambda k: (k not in self.priority_sessions, keys.index(k)))
        raise ValueError(self.order)

    def unplug(self, station_id, session_id=None):
        if self.order == "fcfs":
            return super().unplug(station_id, session_id)
        if session_id in self.waiting_queue:
            del self.waiting_queue[session_id]
            self.never_charged += 1
        elif station_id in self._EVSEs:
            if session_id is None:
                raise ValueError("StochasticNetwork requires a session_id to unplug an EV.")
            evse = self._EVSEs[station_id]
            if evse.ev is not None and session_id == evse.ev.session_id:
                evse.unplug()
                if len(self.waiting_queue) > 0:
                    key = self._next_waiting_key()
                    next_ev = self.waiting_queue.pop(key)
                    next_ev.update_station_id(station_id)
                    ChargingNetwork.plugin(self, next_ev)
                    self.swaps += 1
        else:
            raise KeyError("Station {0} not found.".format(station_id))


class PriorityAdmissionSimulator(AQSimulator):
    """NEW variant (not as run): what the thesis text describes.

    On top of the as-run adaptive queue:
      * if a priority EV arrives and every EVSE is busy, the non-priority EV
        with the smallest remaining-demand fraction is taken off its EVSE and
        put back at the END of the waiting queue (it can resume later), and the
        priority EV takes the EVSE at once;
      * the waiting queue is served priority-first (network order="priority").
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.preempt_log = []

    def _process_event(self, event):
        if (
            getattr(event, "event_type", None) == "Plugin"
            and event.ev.session_id in self.high_priority_ev_sessions
            and len(self.network.available_evses()) == 0
        ):
            candidates = []
            for sid, evse in self.network._EVSEs.items():
                ev = evse.ev
                if ev is not None and ev.session_id not in self.high_priority_ev_sessions:
                    frac = ev.remaining_demand / ev.requested_energy
                    candidates.append((frac, sid, ev))
            if candidates:
                frac, sid, victim = min(candidates, key=lambda c: c[0])
                self.network._EVSEs[sid].unplug()
                victim.update_station_id(None)
                self.network.waiting_queue[victim.session_id] = victim
                self.network.waiting_queue.move_to_end(victim.session_id)
                event.ev.update_station_id(sid)
                ChargingNetwork.plugin(self.network, event.ev)
                self.preempt_log.append((event.timestamp, victim.session_id, sid, frac, event.ev.session_id))
                self.ev_history[event.ev.session_id] = event.ev
                from acnportal.acnsim.events import UnplugEvent

                self.event_queue.add_event(UnplugEvent(event.ev.departure, event.ev))
                self._resolve = True
                self._last_schedule_update = event.timestamp
                return
        return super()._process_event(event)


# ---------------------------------------------------------------------------
# Objective components (new, opt-in)
# ---------------------------------------------------------------------------
def tiered_total_energy(rates, infrastructure, interface, priority_sessions=(),
                        sigma_high=1000.0, sigma_low=1000.0, **kwargs):
    """sum_i sigma_tier(i) * energy_i  (thesis Eq. 3.9, two tiers).

    Use with coefficient 1: the sigmas carry the weight.
    """
    energy = ada.get_period_energy(rates, infrastructure, interface.period)
    w = np.full(rates.shape[0], float(sigma_low))
    pr = set(priority_sessions)
    for s in interface.active_sessions():
        if s.session_id in pr:
            w[infrastructure.get_station_index(s.station_id)] = float(sigma_high)
    return w @ cp.sum(energy, axis=1)


def smooth_rate_change(rates, infrastructure, interface, **kwargs):
    """-sum (r_t - r_{t-1})^2 inside the horizon (thesis Eq. 3.3 form).

    Does not link to the rate applied in the previous control step.
    """
    if rates.shape[1] < 2:
        return cp.Constant(0)
    return -cp.sum_squares(rates[:, 1:] - rates[:, :-1])


# ---------------------------------------------------------------------------
# Timing wrapper (bookkeeping only)
# ---------------------------------------------------------------------------
class TimedAdaptiveSchedulingAlgorithm(ada.AdaptiveSchedulingAlgorithm):
    """as-run AdaptiveSchedulingAlgorithm + wall-clock time per solve."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.solve_log = []

    def schedule(self, active_sessions):
        t0 = time.perf_counter()
        out = super().schedule(active_sessions)
        if len(active_sessions) > 0:
            self.solve_log.append(
                (self.interface.current_time, len(active_sessions), time.perf_counter() - t0)
            )
        return out


def log_occupancy(sim):
    """Record which EV is at which charger in each step (does not change the run)."""
    sim.occupancy_log = []
    original = sim.network.update_pilots

    def update_pilots(pilots, i, period):
        for sid, evse in sim.network._EVSEs.items():
            if evse.ev is not None:
                sim.occupancy_log.append((i, sid, evse.ev.session_id))
        return original(pilots, i, period)

    sim.network.update_pilots = update_pilots
