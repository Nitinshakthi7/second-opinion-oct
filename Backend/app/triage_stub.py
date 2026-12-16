"""Fake triage queue for Screen 2. STUB: deleted on Days 6-7 when triage.py is merged.

Two queues get the same stream of cases:
  - FIFO: first come, first read.
  - Priority: the most urgent first, but a case that waits a long time
    moves up, so nobody waits for ever (this is called "ageing").

One case arrives per tick. One case is read every `serve_every` ticks, so a
queue builds up. Case number i arrives at tick i.
"""
import heapq

# How urgent each class is. "Urgent" means 3.
URGENCY = {"CNV": 3, "DME": 3, "DRUSEN": 2, "NORMAL": 1}
URGENT = 3


def simulate(labels, age_limit=15, serve_every=2):
    """labels: the label of case 0, 1, 2, ... in arrival order (e.g. "CNV").

    Returns {"stub", "params", "steps", "summary"}; one step per tick, until
    every case has been read.
    """
    if not labels or age_limit < 1 or serve_every < 1:
        raise ValueError("need at least one label; age_limit and serve_every must be at least 1")
    unknown = set(labels) - set(URGENCY)
    if unknown:
        raise ValueError(f"unknown label(s): {sorted(unknown)}")

    def priority(i, t):
        # Base urgency, plus 1 for every age_limit ticks the case has waited.
        return URGENCY[labels[i]] + (t - i) // age_limit

    def mean_pos(ids):
        # Mean place (1 = read next) of the urgent cases. None if there are none.
        pos = [k + 1 for k, i in enumerate(ids) if URGENCY[labels[i]] == URGENT]
        return round(sum(pos) / len(pos), 2) if pos else None

    n = len(labels)
    fifo = []         # case numbers, oldest first
    waiting = []      # case numbers waiting in the priority queue
    ever_promoted = set()
    steps = []
    order_fifo, order_priority = [], []

    t = 0
    while t < n or fifo or waiting:
        arrived = None
        if t < n:
            arrived = t
            fifo.append(t)
            waiting.append(t)

        served_fifo = served_priority = None
        if (t + 1) % serve_every == 0:
            if fifo:
                served_fifo = fifo.pop(0)
                order_fifo.append(served_fifo)
            if waiting:
                # ponytail: rebuild heap each tick, fine for 60 items; triage.py replaces this
                # Key is (-priority, arrival). Arrival equals the case number.
                heap = [(-priority(i, t), i) for i in waiting]
                heapq.heapify(heap)
                served_priority = heapq.heappop(heap)[1]
                waiting.remove(served_priority)
                order_priority.append(served_priority)

        # The priority queue as it looks now, next case first.
        ranked = sorted((-priority(i, t), i) for i in waiting)
        queue = [
            {
                "id": i,
                "label": labels[i],
                "priority": -neg,
                "promoted": -neg > URGENCY[labels[i]],
            }
            for neg, i in ranked
        ]
        ever_promoted.update(q["id"] for q in queue if q["promoted"])

        steps.append({
            "t": t,
            "arrived": arrived,
            "fifo": list(fifo),
            "priority": queue,
            "served_fifo": served_fifo,
            "served_priority": served_priority,
            "stats": {
                "urgent_mean_pos_fifo": mean_pos(fifo),
                "urgent_mean_pos_priority": mean_pos([q["id"] for q in queue]),
                "oldest_wait_fifo": t - fifo[0] if fifo else 0,
                "oldest_wait_priority": t - min(waiting) if waiting else 0,
                "promotions": len(ever_promoted),
            },
        })
        t += 1

    def average(key):
        vals = [s["stats"][key] for s in steps if s["stats"][key] is not None]
        return round(sum(vals) / len(vals), 2) if vals else None

    return {
        "stub": True,
        "params": {
            "age_limit": age_limit,
            "serve_every": serve_every,
            "urgency": URGENCY,
            "labels": list(labels),
        },
        "steps": steps,
        "summary": {
            "urgent_mean_pos_fifo": average("urgent_mean_pos_fifo"),
            "urgent_mean_pos_priority": average("urgent_mean_pos_priority"),
            "oldest_wait_fifo": max(s["stats"]["oldest_wait_fifo"] for s in steps),
            "oldest_wait_priority": max(s["stats"]["oldest_wait_priority"] for s in steps),
            "promotions": len(ever_promoted),
            "served_order_fifo": order_fifo,
            "served_order_priority": order_priority,
        },
    }
