"""Triage queue (Part B, Baton 6.3): which case should the clinician see next?

A medical model should not treat every case as equally urgent. We keep the
waiting cases in a MAX-HEAP ordered by urgency (highest first) and simulate a
stream of test cases being read one at a time, FIFO order vs priority order.

The ageing rule (why it exists, plan Appendix D / Baltruschat et al. 2021):
prioritisation WITHOUT a maximum waiting time lets the model's mistakes wait
far longer than they would have under FIFO - a routine-looking case that is
actually urgent gets pushed to the back forever. So any case that has waited
at least `max_wait` steps is PROMOTED to the front of the queue (ahead of
everything not yet aged; among aged cases, first-come-first-served). This
does NOT cap any wait at `max_wait`: one case is served per step, so when
many cases age together the last of them still waits longer (10 routine
cases + 1 urgent, all at step 0, max_wait=3: the last case waits 10 steps).

The queue logic is pure Python (heapq + collections), no torch, so it can be
unit-tested and reused by the website without a model.
"""
import heapq
from collections import deque
from dataclasses import dataclass

import numpy as np

URGENT_THRESHOLD = 0.7   # cases with urgency >= this count as urgent
DEFAULT_MAX_WAIT = 3     # steps a case may wait before the ageing rule fires


@dataclass
class Case:
    """One test case in the worklist.

    urgency: 0.0 (routine) .. 1.0 (most urgent), higher = first.
    arrival: the step at which the case enters the queue.
    """
    case_id: str
    urgency: float
    arrival: float = 0.0

    def __post_init__(self):
        u = float(self.urgency)
        if not 0.0 <= u <= 1.0:
            raise ValueError(f"urgency must be in [0, 1], got {self.urgency}")
        self.urgency = u


@dataclass
class ServedCase:
    """A Case plus when it was served and how long it waited."""
    case: Case
    served_at: int
    position: int          # 1-based position in the reading order

    @property
    def wait(self):
        return self.served_at - self.case.arrival


def urgency_from_confidence(confidence):
    """Map model confidence to urgency: unsure cases go to the clinician first.

    This is our team choice (the plan leaves the urgency definition open):
    urgency = 1 - confidence, clipped to [0, 1]. Change it in ONE place here
    if the team agrees on something else (e.g. per-class urgency).
    """
    return float(np.clip(1.0 - float(confidence), 0.0, 1.0))


def simulate(cases, mode="priority", ageing=True, max_wait=DEFAULT_MAX_WAIT):
    """Read the cases one at a time and return them in the order served.

    mode="fifo":     first-come-first-served (arrival, then input order).
                     The ageing rule does not apply - FIFO already has the
                     strongest possible waiting-time guarantee. One case is
                     served per step and the serve clock never stops, so
                     serve times stay one step apart even when arrivals
                     start late or contain gaps.
    mode="priority": highest urgency first; ties -> earlier arrival, then
                     input order. With ageing=True, any case that has waited
                     >= max_wait steps is promoted ahead of the whole heap.
    Each service takes one step. If nothing has arrived yet, time jumps
    forward to the next arrival (no idle waiting is invented).
    """
    if mode not in ("fifo", "priority"):
        raise ValueError(f"Unknown mode: {mode!r} (use 'fifo' or 'priority')")
    if max_wait < 1:
        raise ValueError("max_wait must be at least 1 step")

    # seq = input order, the last tie-break so the simulation is deterministic.
    pending = deque(sorted(enumerate(cases), key=lambda p: (p[1].arrival, p[0])))
    if mode == "fifo":
        # The sorted order IS the serving order; we only add serve times,
        # and a case cannot be served before it arrives. The clock is a
        # RUNNING counter (not "position - 1"): after an idle gap it keeps
        # ticking, so three cases arriving at step 10 are served at steps
        # 10, 11, 12 - not all at step 10 (audit fix D-02).
        served = []
        clock = 0
        for position, (seq, case) in enumerate(pending, start=1):
            served_at = max(clock, case.arrival)
            served.append(ServedCase(case, int(served_at), position))
            clock = served_at + 1
        return served

    # ---- priority mode: a real max-heap with a lazy ageing rule ----
    now = 0
    served = []
    aged = deque()          # promoted cases, oldest arrival first
    heap = []               # (-urgency, arrival, seq, case) -> max-heap
    due_heap = []           # (arrival, seq, heap-entry): who will age, when
    promoted_seqs = set()   # seqs moved into `aged` (their heap copies are stale)
    served_seqs = set()     # seqs already served (their due_heap copies are stale)

    while pending or heap or aged or due_heap:
        # 1. Admit everything that has arrived by now. The bookkeeping keys
        #    every entry by its INPUT sequence number (audit fix F-02), not by
        #    the object's identity - two references to the same Case object
        #    are two worklist entries and must each be served once.
        while pending and pending[0][1].arrival <= now:
            seq, case = pending.popleft()
            entry = (-case.urgency, case.arrival, seq, case)
            heapq.heappush(heap, entry)
            if ageing:
                # due_heap must be ordered by ARRIVAL (min-heap), so the
                # ageing rule promotes first-come-first-served - NOT by the
                # urgency-ordered tuple the serving heap uses.
                heapq.heappush(due_heap, (case.arrival, seq, entry))
        # 2. Ageing: promote every case whose waiting time has hit max_wait.
        #    due_heap[0] is the longest-waiting case; promoted cases keep
        #    (arrival, seq) order, i.e. first-come-first-served among
        #    themselves. Cases already served from the heap are skipped
        #    (audit fix D-03: O(n log n) total, no per-step heap rebuild).
        if ageing:
            while due_heap and now - due_heap[0][0] >= max_wait:
                _, seq, entry = heapq.heappop(due_heap)
                if seq not in served_seqs:
                    aged.append(entry)
                    promoted_seqs.add(seq)
        # 3. Serve one case: aged first, else the heap's most urgent. Stale
        #    heap copies of already-promoted cases are discarded on pop.
        if aged:
            _, _, seq, case = aged.popleft()
            served_seqs.add(seq)
        else:
            entry = None
            while heap:
                top = heapq.heappop(heap)
                if (top[2] not in promoted_seqs
                        and top[2] not in served_seqs):
                    entry = top
                    break
            if entry is None:
                if not pending:
                    break            # only stale copies left: all served
                now = pending[0][1].arrival   # nothing waiting: jump ahead
                continue
            _, _, seq, case = entry
            served_seqs.add(seq)
        served.append(ServedCase(case, now, len(served) + 1))
        now += 1
    return served


def triage_metrics(served, urgent_threshold=URGENT_THRESHOLD):
    """The numbers the plan asks for, per reading order, plus the low-end cost.

    mean_position_of_urgent: how early the urgent cases actually get read
        (1 = first). Lower is better.
    max_wait: the longest ANY case had to wait. With a single worklist
        someone is always last, so compare orders on the low end too:
    mean_wait_low: average wait of the NON-urgent cases. This is where the
        appendix-D failure shows - priority WITHOUT ageing pushes the model's
        low-confidence (often wrongly dismissed) cases far beyond FIFO.
    """
    if not served:
        raise ValueError("no cases were served")
    urgent = [s for s in served if s.case.urgency >= urgent_threshold]
    low = [s for s in served if s.case.urgency < urgent_threshold]
    waits = [s.wait for s in served]
    return {
        "n_cases": len(served),
        "n_urgent": len(urgent),
        "mean_position_of_urgent": (float(np.mean([s.position for s in urgent]))
                                    if urgent else float("nan")),
        "max_wait": int(max(waits)),
        "max_wait_urgent": (int(max(s.wait for s in urgent)) if urgent
                            else 0),
        "mean_wait_low": (float(np.mean([s.wait for s in low])) if low
                          else float("nan")),
    }


def compare_orders(cases, ageing=True, max_wait=DEFAULT_MAX_WAIT,
                   urgent_threshold=URGENT_THRESHOLD):
    """FIFO vs priority (with ageing) vs priority (no ageing), side by side.

    The 'priority_no_ageing' column shows WHY the ageing rule exists: urgent
    cases are read early, but the lowest-urgency cases wait far longer than
    under FIFO. 'priority_ageing' keeps the early reading of urgent cases
    and promotes any case that has waited `max_wait` steps; it does not put
    a hard bound on the maximum wait (see the module docstring).
    """
    fifo = simulate(cases, mode="fifo")
    with_ageing = simulate(cases, mode="priority", ageing=ageing,
                           max_wait=max_wait)
    without_ageing = simulate(cases, mode="priority", ageing=False)
    return {
        "fifo": triage_metrics(fifo, urgent_threshold),
        "priority_ageing": triage_metrics(with_ageing, urgent_threshold),
        "priority_no_ageing": triage_metrics(without_ageing, urgent_threshold),
    }


def make_stream(n=30, seed=0, urgent_fraction=0.3, arrival_mode="worklist"):
    """A deterministic stream of synthetic cases for the simulation.

    Urgent cases (>= URGENT_THRESHOLD) are drawn around 0.85, routine ones
    around 0.3, both with noise, from a seeded numpy generator - so every run
    of the same seed gives the same worklist.

    arrival_mode:
    "worklist": all cases arrive at step 0 - one worklist, drained one case
                per step (what website Screen 2 shows).
    "stream":   one case per step - arrivals never outrun service, so waits
                stay near zero and ordering barely matters.
    "burst":    two cases per step - the clinic is overloaded, a backlog
                builds up. This is the regime where prioritisation pays off
                AND where the ageing rule is needed.
    """
    if arrival_mode not in ("worklist", "stream", "burst"):
        raise ValueError(f"Unknown arrival_mode: {arrival_mode!r}")
    rng = np.random.default_rng(seed)
    n_urgent = int(round(n * urgent_fraction))
    # Clip so the counts are exact: urgent draws stay >= URGENT_THRESHOLD,
    # routine draws stay below it (the docstring promises exactly this).
    urgencies = np.concatenate([
        np.clip(rng.normal(0.85, 0.08, n_urgent), URGENT_THRESHOLD, 1.0),
        np.clip(rng.normal(0.30, 0.15, n - n_urgent), 0.0, URGENT_THRESHOLD - 0.01),
    ])
    rng.shuffle(urgencies)
    if arrival_mode == "worklist":
        arrivals = np.zeros(n)
    elif arrival_mode == "stream":
        arrivals = np.arange(n, dtype=float)
    else:                                       # burst: two per step
        arrivals = np.floor(np.arange(n) / 2.0)
    return [Case(case_id=f"case-{i:03d}", urgency=float(u), arrival=float(a))
            for i, (u, a) in enumerate(zip(urgencies, arrivals))]


def plot_priority_vs_fifo(comparison, save_path=None):
    """Bar chart: mean urgent position and max wait for each reading order."""
    import os
    import matplotlib
    # Headless machines (Kaggle, this repo's tests) need Agg; but do NOT
    # switch away from a backend that can already display inline or on
    # screen - switching mid-session kills interactive plots (audit D-10).
    backend = matplotlib.get_backend().lower()
    if ("agg" not in backend and "inline" not in backend
            and not os.environ.get("DISPLAY")):
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    orders = list(comparison.keys())
    positions = [comparison[o]["mean_position_of_urgent"] for o in orders]
    max_waits = [comparison[o]["max_wait"] for o in orders]

    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    axes[0].bar(orders, positions, color=["#888", "#2a7", "#c33"])
    axes[0].set_title("Mean position of urgent cases\n(lower = read earlier)")
    axes[1].bar(orders, max_waits, color=["#888", "#2a7", "#c33"])
    axes[1].set_title("Maximum wait of any case\n(lower = nobody forgotten)")
    for ax in axes:
        ax.tick_params(axis="x", labelrotation=15)
        ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    if save_path:
        from pathlib import Path
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150)
    return fig
