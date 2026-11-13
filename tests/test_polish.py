"""
Tests for the planner's candidate set, compiled reachability engine, and gates.

The 5-Layer Surrogate-to-Truth pipeline and the post-solve gradient polish
(Q16) are gone. The compiled reachability engine (float64, in parity with
the validator) and the unified planner gate evaluation stay here.
"""

import json
import unittest

import jax
import jax.numpy as jnp
import numpy as np

from overboard.core.optimizer import TrajectoryOptimizer
from overboard.core.unified_planner import UnifiedPathEngine
from overboard.models.jax_robot_model import JAXRobotConfig
from overboard.models.robot_model import RobotConfig
from overboard.verification.immrax_validator import ImmraxValidator
from overboard.verification.reachability_engine import (
    CompiledReachabilityEngine,
    _extract_state_and_dt_arrays,
)


class TestPlannerCandidateSet(unittest.TestCase):
    """The planner owns the candidate set, and the set is the homotopy triad."""

    def setUp(self):
        with open("examples/fll_choreo.json", "r", encoding="utf-8") as handle:
            self.config = RobotConfig(json.load(handle))

    def test_the_set_is_the_triad_plus_the_q17_tail(self):
        planner = UnifiedPathEngine(self.config)

        specs = planner.candidate_specs()

        self.assertEqual([s["guess_style"] for s in specs],
                         ["frontier_sprint", "frontier_sweeper",
                          "frontier_exploratory", "frontier_sprint_mirror",
                          "frontier_spline", "frontier_reverse"])
        for spec in specs:
            # The per-segment model is the general one (KI-022).
            self.assertTrue(spec["per_segment_dt"])
            self.assertEqual(spec["cost_metric"], "discretization")
            self.assertTrue(spec["epigraph_constraints"])

    def test_the_set_can_be_cut_short(self):
        planner = UnifiedPathEngine(self.config)

        self.assertEqual(len(planner.candidate_specs(count=2)), 2)
        self.assertEqual(len(planner.candidate_specs(count=1)), 1)

    def test_one_weight_for_the_whole_set(self):
        planner = UnifiedPathEngine(self.config)

        specs = planner.candidate_specs(accuracy_weight=0.007)

        self.assertEqual([s["accuracy_weight"] for s in specs], [0.007] * 6)


class TestReachabilityEngine(unittest.TestCase):
    """The compiled engine: float64, and in parity with the validator."""

    @classmethod
    def setUpClass(cls):
        with open("examples/fll_choreo.json", "r", encoding="utf-8") as handle:
            cls.config = RobotConfig(json.load(handle))
        cls.jax_cfg = JAXRobotConfig(cls.config)
        cls.validator = ImmraxValidator(cls.jax_cfg)
        cls.engine = CompiledReachabilityEngine(cls.validator)

    def test_float64_and_parity_with_the_validator(self):
        self.assertTrue(jax.config.read("jax_enable_x64"))

        wps = [(0.0, 0.0, 0.0), (0.3, 0.0, 0.0)]
        optimizer = TrajectoryOptimizer(self.config)
        samples, stats = optimizer.solve(
            wps, num_samples_per_segment=5, verbose=False,
            per_segment_dt=True, cost_metric="discretization",
            epigraph_constraints=True)
        self.assertTrue(stats["converged"])

        seg_samples = stats["segment_samples"]
        num_segments = len(wps) - 1
        sample_to_segment = list(
            np.repeat(np.arange(num_segments), seg_samples))
        states, dts = _extract_state_and_dt_arrays(
            samples, num_segments, seg_samples)
        self.assertEqual(states.dtype, jnp.float64)
        self.assertEqual(dts.dtype, jnp.float64)

        scan_out = self.engine.evaluate_states(states, dts, sample_to_segment)
        compiled = self.engine.build_immrax_report(samples, scan_out)

        u = self.config.uncertainties
        reference = self.validator.compute_reachability(
            samples, u["gear_backlash_m"], u["track_width_range"],
            u["wheel_radius_range"], u["cof"], u["torque_headroom"],
            u["inertia_kg_m2"])

        self.assertAlmostEqual(compiled["max_tracking_error_m"],
                               reference["max_tracking_error_m"], places=6)
        self.assertAlmostEqual(compiled["max_envelope_radius_m"],
                               reference["max_envelope_radius_m"], places=6)
        self.assertTrue(compiled["passed"])

    def test_the_batch_evaluation_answers_for_every_candidate(self):
        wps = [(0.0, 0.0, 0.0), (0.8, 0.0, 0.0)]
        optimizer = TrajectoryOptimizer(self.config)
        first, first_stats = optimizer.solve(
            wps, verbose=False, cost_metric="discretization",
            epigraph_constraints=True)
        second, _ = optimizer.solve(
            wps, accuracy_weight=0.01, verbose=False,
            cost_metric="discretization", epigraph_constraints=True)

        seg_samples = first_stats["segment_samples"]
        sample_to_segment = list(np.repeat(np.arange(1), seg_samples))
        states1, dts1 = _extract_state_and_dt_arrays(first, 1, seg_samples)
        states2, dts2 = _extract_state_and_dt_arrays(second, 1, seg_samples)

        batch = self.engine.evaluate_batch_vmap(
            jnp.stack([states1, states2], axis=0),
            jnp.stack([dts1, dts2], axis=0), sample_to_segment)

        self.assertEqual(batch["max_tracking_error_m"].shape, (2,))
        self.assertEqual(batch["max_envelope_radius_m"].shape, (2,))


class _StubEngine:
    """A reachability engine that reports the numbers it is given.

    The rule under test is the gate, not the rollout, so the numbers are
    fabricated: it lets a test say "a divergent rollout that reports 4 mm".
    """

    def __init__(self, tracking_m, envelope_m, diverged=False):
        self._report = {
            "max_tracking_error_m": tracking_m,
            "max_envelope_radius_m": envelope_m,
            "diverged": diverged,
        }

    def evaluate_states(self, states, dts, sample_to_segment):
        return self._report


class TestPlanGates(unittest.TestCase):
    """A plan is judged by one rule in ``UnifiedPathEngine._evaluate``."""

    # One straight segment: three samples, one second end to end.
    SAMPLES = [
        {"t": 0.0, "x": 0.0, "y": 0.0, "heading": 0.0, "vl": 0.0, "vr": 0.0},
        {"t": 0.5, "x": 0.1, "y": 0.0, "heading": 0.0, "vl": 0.2, "vr": 0.2},
        {"t": 1.0, "x": 0.2, "y": 0.0, "heading": 0.0, "vl": 0.2, "vr": 0.2},
    ]

    @classmethod
    def setUpClass(cls):
        with open("examples/fll_choreo.json", "r", encoding="utf-8") as handle:
            cls.config = RobotConfig(json.load(handle))
        cls.planner = UnifiedPathEngine(cls.config)

    def _evaluate(self, tracking_m, envelope_m, diverged=False, engine=True):
        planner = UnifiedPathEngine(self.config)
        stub = _StubEngine(tracking_m, envelope_m, diverged) if engine else None
        planner._ensure_validator = lambda: stub
        return planner._evaluate(self.SAMPLES, 1, [3])

    def test_a_plan_inside_both_gates_costs_its_duration_and_no_more(self):
        evaluation = self._evaluate(0.004, 0.010)

        self.assertTrue(evaluation.passed_gates)
        self.assertAlmostEqual(evaluation.duration_s, 1.0)
        self.assertAlmostEqual(evaluation.score, 1.0)

    def test_a_gate_overflow_is_priced_into_the_score(self):
        # 120 s per metre of tracking error, 60 s per metre of envelope.
        for tracking_m, envelope_m, penalty in [
                (0.006, 0.010, 120.0 * 0.001),
                (0.004, 0.021, 60.0 * 0.001),
        ]:
            with self.subTest(tracking_m=tracking_m, envelope_m=envelope_m):
                evaluation = self._evaluate(tracking_m, envelope_m)

                self.assertFalse(evaluation.passed_gates)
                self.assertAlmostEqual(evaluation.score, 1.0 + penalty)

    def test_a_diverged_rollout_passes_no_gate_whatever_it_reports(self):
        evaluation = self._evaluate(0.0, 0.0, diverged=True)

        self.assertTrue(evaluation.diverged)
        self.assertFalse(evaluation.passed_gates)

    def test_without_the_engine_nothing_is_certified(self):
        # No validator means no measurement. The old rule certified the
        # declared 0.45 / 1.20 cm instead, which printed CERTIFIED on a
        # machine where nothing had been checked (KI-020).
        evaluation = self._evaluate(0.0, 0.0, engine=False)

        self.assertFalse(evaluation.passed_gates)
        self.assertIn(evaluation.tracking_cm, (float("inf"),))
        self.assertIn(evaluation.envelope_cm, (float("inf"),))
        self.assertEqual(evaluation.score, float("inf"))
