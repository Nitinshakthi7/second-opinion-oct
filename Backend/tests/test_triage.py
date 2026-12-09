"""Tests for src/triage.py (Part B, Baton 6.3). Pure Python, no model needed.

Every ageing-rule scenario below was traced BY HAND step by step; the
expected serving orders and waits are written out in the comments so a
reviewer can check the trace against the code.

Run from the Backend/ folder:  python -m unittest discover -s tests -v
"""
import sys
import tempfile
import unittest
from pathlib import Path

BACKEND = Path(__file__).resolve().parents[1]
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

from src.triage import (Case, compare_orders, make_stream, simulate,
                        triage_metrics, urgency_from_confidence)


def case(name, urgency, arrival=0.0):
    return Case(case_id=name, urgency=urgency, arrival=arrival)


def order_of(served):
    return [s.case.case_id for s in served]


def wait_of(served, case_id):
    return [s for s in served if s.case.case_id == case_id][0].wait


class TestCaseAndUrgency(unittest.TestCase):
    def test_urgency_out_of_range_is_refused(self):
        with self.assertRaises(ValueError):
            case("bad", 1.5)
        with self.assertRaises(ValueError):
            case("bad", -0.1)

    def test_urgency_from_confidence(self):
        self.assertAlmostEqual(urgency_from_confidence(0.2), 0.8)
        self.assertAlmostEqual(urgency_from_confidence(0.0), 1.0)
        self.assertAlmostEqual(urgency_from_confidence(1.0), 0.0)
        # Values outside [0, 1] are clipped, not propagated.
        self.assertAlmostEqual(urgency_from_confidence(-0.5), 1.0)
        self.assertAlmostEqual(urgency_from_confidence(1.7), 0.0)


class TestServingOrder(unittest.TestCase):
    def test_priority_serves_urgent_first(self):
        cases = [case("A", 0.1), case("B", 0.9), case("C", 0.2)]
        self.assertEqual(order_of(simulate(cases, mode="priority")),
                         ["B", "C", "A"])

    def test_fifo_serves_by_arrival(self):
        cases = [case("A", 0.1), case("B", 0.9), case("C", 0.2)]
        self.assertEqual(order_of(simulate(cases, mode="fifo")), ["A", "B", "C"])

    def test_priority_ties_go_to_earlier_arrival(self):
        cases = [case("late", 0.5, arrival=1.0), case("early", 0.5, arrival=0.0)]
        self.assertEqual(order_of(simulate(cases, mode="priority")),
                         ["early", "late"])

    def test_input_order_breaks_full_ties(self):
        cases = [case("first", 0.5), case("second", 0.5)]
        self.assertEqual(order_of(simulate(cases, mode="priority")),
                         ["first", "second"])

    def test_urgent_case_is_not_served_before_it_arrives(self):
        # step 0: only the routine case is there, it is served; time jumps to
        # step 5, then the urgent case is served immediately (wait 0).
        cases = [case("late-urgent", 0.9, arrival=5.0), case("routine", 0.1)]
        served = simulate(cases, mode="priority")
        self.assertEqual(order_of(served), ["routine", "late-urgent"])
        self.assertEqual(served[1].served_at, 5)
        self.assertEqual(served[1].wait, 0)

    def test_served_positions_are_one_based_and_complete(self):
        served = simulate(make_stream(n=10, seed=3), mode="priority")
        self.assertEqual([s.position for s in served], list(range(1, 11)))
        self.assertEqual(len({s.case.case_id for s in served}), 10)

    def test_unknown_mode_raises(self):
        with self.assertRaises(ValueError):
            simulate([case("A", 0.5)], mode="lifo")

    def test_max_wait_must_be_at_least_one(self):
        with self.assertRaises(ValueError):
            simulate([case("A", 0.5)], max_wait=0)


class TestAgeingRule(unittest.TestCase):
    """Hand-traced scenarios. All arrivals marked; service = 1 case per step."""

    def test_ageing_promotes_a_low_case_that_reached_max_wait(self):
        # Trace, max_wait=1: t0 serve U1 (0.9). t1: L and U2 have both waited
        # 1 -> aged, first-come order is L (input order 0) then U2, so L
        # OVERTAKES the more urgent U2. Without ageing L would be last.
        cases = [case("L", 0.1), case("U1", 0.9), case("U2", 0.85)]
        aged = simulate(cases, mode="priority", ageing=True, max_wait=1)
        self.assertEqual(order_of(aged), ["U1", "L", "U2"])
        self.assertEqual(wait_of(aged, "L"), 1)

        plain = simulate(cases, mode="priority", ageing=False)
        self.assertEqual(order_of(plain), ["U1", "U2", "L"])
        self.assertEqual(wait_of(plain, "L"), 2)

    def test_aged_cases_keep_first_come_first_served_among_themselves(self):
        # Trace, max_wait=2: t0 B(0.9). t1 C(0.8). t2: A has waited 2 -> aged,
        # served ahead of E(0.85) which arrived later. t3 E. t4: D reaches 2
        # -> served. So the two LOW cases (A, D) are served exactly at
        # arrival + max_wait, in arrival order.
        cases = [case("A", 0.1, 0), case("B", 0.9, 0), case("C", 0.8, 1),
                 case("D", 0.2, 2), case("E", 0.85, 2)]
        out = simulate(cases, mode="priority", ageing=True, max_wait=2)
        self.assertEqual(order_of(out), ["B", "C", "A", "E", "D"])
        self.assertEqual(wait_of(out, "A"), 2)
        self.assertEqual(wait_of(out, "D"), 2)

    def test_ageing_off_is_the_appendix_d_failure_mode(self):
        # 10 urgent cases (urgency 0.9) arrive in pairs from step 0 to 4; one
        # low case (0.1) arrives at step 0 - say a subtle case the model
        # wrongly scores as routine. Without ageing it waits 10 steps,
        # longer than ANY case would wait under FIFO (6).
        cases = [case("L", 0.1, 0)] + [case(f"U{i}", 0.9, arrival=i // 2)
                                       for i in range(10)]
        fifo = simulate(cases, mode="fifo")
        no_ageing = simulate(cases, mode="priority", ageing=False)
        aged = simulate(cases, mode="priority", ageing=True, max_wait=3)

        self.assertEqual(wait_of(no_ageing, "L"), 10)   # forgotten at the back
        self.assertEqual(triage_metrics(fifo)["max_wait"], 6)
        self.assertGreater(triage_metrics(no_ageing)["max_wait"],
                           triage_metrics(fifo)["max_wait"])

        # Trace with ageing, max_wait=3: t0 U0, t1 U1, t2 U2, t3 L reaches 3
        # -> promoted and served AHEAD of the remaining urgents, wait exactly
        # 3. Then the rest follow in arrival order.
        self.assertEqual(order_of(aged),
                         ["U0", "U1", "U2", "L", "U3", "U4", "U5",
                          "U6", "U7", "U8", "U9"])
        self.assertEqual(wait_of(aged, "L"), 3)
        self.assertLess(triage_metrics(aged)["max_wait"],
                        triage_metrics(no_ageing)["max_wait"])

    def test_burst_backlog_ageing_promotes_waiting_cases(self):
        # Hand-traced overload: 2 cases arrive per step for 4 steps, service
        # takes 1 step. Trace with ageing (max_wait=2) gives the order below;
        # the lowest case L1 is served at 2 instead of 7 (no ageing).
        cases = [case("U1", 0.9, 0), case("L1", 0.1, 0),
                 case("U2", 0.85, 1), case("M1", 0.3, 1),
                 case("U3", 0.8, 2), case("L2", 0.2, 2),
                 case("U4", 0.75, 3), case("M2", 0.4, 3)]
        fifo = simulate(cases, mode="fifo")
        no_ageing = simulate(cases, mode="priority", ageing=False)
        aged = simulate(cases, mode="priority", ageing=True, max_wait=2)

        # Without ageing the model's mistake (L1) waits 7 steps - far longer
        # than it would wait under FIFO (1).
        self.assertEqual(wait_of(no_ageing, "L1"), 7)
        self.assertEqual(wait_of(fifo, "L1"), 1)
        self.assertGreater(triage_metrics(no_ageing)["max_wait"],
                           triage_metrics(fifo)["max_wait"])

        # With ageing: urgent cases first while fresh, then each case that
        # reaches max_wait is promoted. Here the max wait (4) equals FIFO's;
        # the +2 below is a check on this trace, not a general bound. Trace:
        # t0 U1, t1 U2, t2 L1 reaches 2 -> served ahead of everyone, t3 M1
        # reaches 2 -> served, t4: U3 and L2 (both arrived at step 2) reach
        # max_wait together and are served in input order (U3, L2), t5 U4,
        # t6 M2. Waits: L1 2, M1 2, U3 2, L2 3, U4 3, M2 4.
        self.assertEqual(order_of(aged),
                         ["U1", "U2", "L1", "M1", "U3", "L2", "U4", "M2"])
        self.assertLessEqual(triage_metrics(aged)["max_wait"],
                             triage_metrics(fifo)["max_wait"] + 2)

    def test_ageing_urgents_are_not_left_behind_either(self):
        # Hand-traced burst scenario: FIFO urgent positions are 1,3,5,7
        # (mean 4.0); with ageing they are 1,2,6,7 (mean 4.0) - the two
        # urgent cases that wait longer are exactly compensated by the two
        # that are pulled forward. So ageing here costs the urgent cases
        # nothing on average.
        cases = [case("U1", 0.9, 0), case("L1", 0.1, 0),
                 case("U2", 0.85, 1), case("M1", 0.3, 1),
                 case("U3", 0.8, 2), case("L2", 0.2, 2),
                 case("U4", 0.75, 3), case("M2", 0.4, 3)]
        fifo = triage_metrics(simulate(cases, mode="fifo"))
        aged = triage_metrics(simulate(cases, mode="priority", ageing=True,
                                       max_wait=2))
        self.assertLessEqual(aged["mean_position_of_urgent"],
                             fifo["mean_position_of_urgent"])

    def test_ageing_does_not_cap_the_wait_at_max_wait(self):
        # Docstring check: ageing PROMOTES, it does not bound the wait.
        # Trace, max_wait=3: t0 U (most urgent), t1 L0, t2 L1, t3 L2..L9 all
        # age together and are served one per step, so L9 is served at t10.
        cases = [case(f"L{i}", 0.1) for i in range(10)] + [case("U", 0.95)]
        aged = simulate(cases, mode="priority", ageing=True, max_wait=3)
        self.assertEqual(order_of(aged)[0], "U")
        self.assertEqual(triage_metrics(aged)["max_wait"], 10)


class TestWorklistMetrics(unittest.TestCase):
    """One worklist, drained one case per step (website Screen 2 regime)."""

    def test_priority_reads_urgent_cases_earlier_than_fifo(self):
        stream = make_stream(n=40, seed=3)          # worklist: all arrive 0
        fifo = triage_metrics(simulate(stream, mode="fifo"))
        no_ageing = triage_metrics(simulate(stream, mode="priority",
                                            ageing=False))
        aged = triage_metrics(simulate(stream, mode="priority", ageing=True,
                                       max_wait=3))
        self.assertLess(no_ageing["mean_position_of_urgent"],
                        fifo["mean_position_of_urgent"])
        # Ageing only pulls the 3 most urgent to the front and then follows
        # FIFO, so it can never be worse than FIFO for the urgent cases.
        self.assertLessEqual(aged["mean_position_of_urgent"],
                             fifo["mean_position_of_urgent"])
        self.assertLess(no_ageing["mean_position_of_urgent"],
                        aged["mean_position_of_urgent"])

    def test_worklist_max_wait_is_the_same_for_every_order(self):
        # With all cases arriving at step 0 and one served per step, the last
        # case always waits n-1 under ANY discipline. That is exactly why the
        # low-end metric (mean_wait_low) exists.
        stream = make_stream(n=20, seed=7)
        waits = [triage_metrics(simulate(stream, mode=m, ageing=a))["max_wait"]
                 for m, a in (("fifo", True), ("priority", False),
                              ("priority", True))]
        self.assertEqual(waits, [19, 19, 19])

    def test_no_ageing_pushes_low_urgency_cases_back(self):
        stream = make_stream(n=40, seed=3)
        fifo = triage_metrics(simulate(stream, mode="fifo"))
        no_ageing = triage_metrics(simulate(stream, mode="priority",
                                            ageing=False))
        self.assertGreater(no_ageing["mean_wait_low"], fifo["mean_wait_low"])

    def test_hand_computed_metrics(self):
        cases = [case("A", 0.1), case("B", 0.9), case("C", 0.2)]
        served = simulate(cases, mode="priority")   # B, C, A
        metrics = triage_metrics(served, urgent_threshold=0.7)
        self.assertEqual(metrics["n_cases"], 3)
        self.assertEqual(metrics["n_urgent"], 1)
        self.assertAlmostEqual(metrics["mean_position_of_urgent"], 1.0)
        self.assertEqual(metrics["max_wait"], 2)   # A served last, waited 2
        self.assertAlmostEqual(metrics["mean_wait_low"], 1.5)  # A:2, C:1

    def test_no_urgent_cases_gives_nan_position_not_a_crash(self):
        cases = [case("A", 0.1), case("B", 0.2)]
        metrics = triage_metrics(simulate(cases), urgent_threshold=0.7)
        self.assertTrue(str(metrics["mean_position_of_urgent"]).lower() == "nan")
        self.assertEqual(metrics["n_urgent"], 0)

    def test_empty_queue_is_refused(self):
        with self.assertRaises(ValueError):
            triage_metrics([])


class TestMakeStream(unittest.TestCase):
    def test_same_seed_same_stream(self):
        a = make_stream(n=20, seed=1)
        b = make_stream(n=20, seed=1)
        self.assertEqual([(c.case_id, c.urgency) for c in a],
                         [(c.case_id, c.urgency) for c in b])

    def test_urgent_count_is_exact(self):
        stream = make_stream(n=100, seed=0, urgent_fraction=0.3)
        self.assertEqual(sum(1 for c in stream if c.urgency >= 0.7), 30)

    def test_arrival_modes(self):
        worklist = make_stream(n=5, seed=0, arrival_mode="worklist")
        self.assertEqual([c.arrival for c in worklist], [0.0] * 5)
        stream = make_stream(n=5, seed=0, arrival_mode="stream")
        self.assertEqual([c.arrival for c in stream], [0.0, 1, 2, 3, 4])
        burst = make_stream(n=5, seed=0, arrival_mode="burst")
        self.assertEqual([c.arrival for c in burst], [0.0, 0.0, 1.0, 1.0, 2.0])

    def test_unknown_arrival_mode_raises(self):
        with self.assertRaises(ValueError):
            make_stream(n=5, arrival_mode="drip")


class TestCompareAndPlot(unittest.TestCase):
    def test_compare_orders_has_the_three_orders(self):
        comparison = compare_orders(make_stream(n=30, seed=5), max_wait=5)
        self.assertEqual(set(comparison),
                         {"fifo", "priority_ageing", "priority_no_ageing"})
        for metrics in comparison.values():
            self.assertIn("mean_position_of_urgent", metrics)
            self.assertIn("max_wait", metrics)
            self.assertIn("mean_wait_low", metrics)

    def test_urgent_read_earlier_under_priority_than_fifo(self):
        comparison = compare_orders(make_stream(n=50, seed=2), max_wait=5)
        self.assertLess(comparison["priority_ageing"]["mean_position_of_urgent"],
                        comparison["fifo"]["mean_position_of_urgent"])

    def test_plot_writes_a_real_file(self):
        import matplotlib
        matplotlib.use("Agg")
        from src.triage import plot_priority_vs_fifo
        comparison = compare_orders(make_stream(n=30, seed=5), max_wait=5)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "triage.png"
            plot_priority_vs_fifo(comparison, save_path=path)
            self.assertTrue(path.exists() and path.stat().st_size > 0)


class TestFifoServeClockAuditFix(unittest.TestCase):
    """Audit fix D-02: the FIFO serve clock is a running counter, so serve
    times stay one step apart across idle gaps instead of compressing."""

    def test_late_first_arrival_serves_one_step_apart(self):
        # Old bug: max(position - 1, arrival) served all three at step 10.
        # Fixed: the clock keeps ticking after it catches up.
        cases = [case("a", 0.5, arrival=10.0),
                 case("b", 0.4, arrival=10.0),
                 case("c", 0.3, arrival=10.0)]
        served = simulate(cases, mode="fifo")
        self.assertEqual([s.served_at for s in served], [10, 11, 12])
        self.assertEqual([s.wait for s in served], [0, 1, 2])

    def test_clock_jumps_to_next_arrival_then_ticks(self):
        cases = [case("early", 0.9, arrival=0.0),
                 case("mid", 0.5, arrival=5.0),
                 case("mid2", 0.4, arrival=5.0)]
        served = simulate(cases, mode="fifo")
        self.assertEqual([s.served_at for s in served], [0, 5, 6])
        self.assertEqual([s.wait for s in served], [0, 0, 1])

    def test_worklist_and_stream_unchanged_by_the_fix(self):
        # The regimes the team actually uses must give identical numbers
        # before and after the fix.
        stream = simulate(make_stream(n=20, seed=3, arrival_mode="stream"),
                          mode="fifo")
        self.assertEqual([s.wait for s in stream], [0] * 20)
        burst = simulate(make_stream(n=12, seed=3, arrival_mode="burst"),
                         mode="fifo")
        self.assertEqual([s.served_at for s in burst],
                         list(range(12)))   # one case per step, no gaps


class TestDuplicateInputAuditFix(unittest.TestCase):
    """Audit fix F-02: the lazy-deletion bookkeeping used to key entries by
    object identity (id(case)), so the SAME Case object passed twice was
    silently served once. Entries are now keyed by their input sequence
    number - every input entry is served exactly once."""

    def test_same_object_twice_is_served_twice(self):
        twin = Case(case_id="twin", urgency=0.5)
        served = simulate([twin, twin], mode="priority")
        self.assertEqual(len(served), 2)
        self.assertEqual([s.position for s in served], [1, 2])
        self.assertEqual([s.served_at for s in served], [0, 1])

    def test_same_object_twice_in_fifo_is_unchanged(self):
        twin = Case(case_id="twin", urgency=0.9)
        served = simulate([twin, twin], mode="fifo")
        self.assertEqual(len(served), 2)

    def test_mixed_duplicates_and_distinct_cases(self):
        # One object referenced twice plus distinct cases: each input entry
        # gets exactly one position, in urgency order for the priority queue.
        a = case("a", 0.1)
        b = case("b", 0.9)
        served = simulate([a, b, a, b], mode="priority")
        self.assertEqual(len(served), 4)
        self.assertEqual([s.position for s in served], [1, 2, 3, 4])
        self.assertEqual(order_of(served), ["b", "b", "a", "a"])


if __name__ == "__main__":
    unittest.main()
