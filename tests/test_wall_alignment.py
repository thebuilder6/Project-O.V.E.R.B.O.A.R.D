"""
Unit tests for Wave 2 wall-alignment datum projection, obstacle avoidance wiring,
interaction-force feedforward & traction audit, and Pybricks 1D validator dispatch.
"""

from __future__ import annotations

import math
import unittest

import numpy as np

from overboard.core.optimizer import TrajectoryOptimizer
from overboard.models.robot_model import RobotConfig

try:
    import jax  # noqa: F401
    from immrax import Interval
    from overboard.models.jax_robot_model import JAXRobotConfig
    from overboard.verification.immrax_validator import (
        PROPAGATIONS,
        ImmraxValidator,
        _wall_params_from_sample,
        project_wall_datum_interval,
    )

    HAS_IMMRAX = True
except ImportError:
    HAS_IMMRAX = False


def _straight_samples(length: float = 0.5, v: float = 0.4, n: int = 10):
    """Build a straight constant-velocity sample list for validator checks."""
    out = []
    dt = (length / v) / n
    for k in range(n + 1):
        out.append({
            "t": k * dt,
            "x": v * k * dt,
            "y": 0.0,
            "heading": 0.0,
            "v": v,
            "omega": 0.0,
            "vl": v,
            "vr": v,
            "al": 0.0,
            "ar": 0.0,
            "fl": 0.0,
            "fr": 0.0,
            "segment_index": 0,
        })
    return out


class TestWallAlignment(unittest.TestCase):
    """Tests for P_wall projection, pybricks_1d dispatch, DOB forces, and wall_align NLP."""

    def setUp(self) -> None:
        self.robot_cfg = RobotConfig({})

    @unittest.skipUnless(HAS_IMMRAX, "requires jax and immrax")
    def test_project_wall_datum_interval_axis_aligned_box_and_interval(self) -> None:
        """P_wall collapses normal & heading error to tolerances while keeping tangential spread."""
        self.assertIn("pybricks_1d", PROPAGATIONS)
        eps_mech = 0.001
        eps_theta = math.radians(0.5)

        box = {
            "x_min": 0.45,
            "x_max": 0.55,
            "y_min": -0.05,
            "y_max": 0.08,
            "theta_min": -0.10,
            "theta_max": 0.10,
        }
        proj = project_wall_datum_interval(
            box,
            wall_normal_rad=0.0,
            wall_datum_coord=0.50,
            wall_heading_rad=0.0,
            eps_mech_m=eps_mech,
            eps_theta_rad=eps_theta,
        )
        self.assertAlmostEqual(proj["x_min"], 0.50 - eps_mech, places=6)
        self.assertAlmostEqual(proj["x_max"], 0.50 + eps_mech, places=6)
        self.assertGreaterEqual(proj["y_max"] - proj["y_min"], 0.13 - 1e-6)
        self.assertAlmostEqual(proj["theta_max"] - proj["theta_min"], 2.0 * eps_theta, places=6)

        iv = Interval(
            np.array([0.45, -0.05, -0.10, 0.05, 0.20]),
            np.array([0.55, 0.08, 0.10, 0.15, 0.50]),
        )
        proj_iv = project_wall_datum_interval(
            iv,
            wall_normal_rad=0.0,
            wall_datum_coord=0.50,
            wall_heading_rad=0.0,
            eps_mech_m=eps_mech,
            eps_theta_rad=eps_theta,
        )
        self.assertIsInstance(proj_iv, Interval)
        self.assertAlmostEqual(float(proj_iv.lower[0]), 0.50 - eps_mech, places=6)
        self.assertAlmostEqual(float(proj_iv.upper[0]), 0.50 + eps_mech, places=6)
        self.assertAlmostEqual(float(proj_iv.lower[1]), -0.05, places=6)
        self.assertAlmostEqual(float(proj_iv.upper[1]), 0.08, places=6)
        self.assertAlmostEqual(float(proj_iv.upper[2] - proj_iv.lower[2]), 2.0 * eps_theta, places=6)
        self.assertAlmostEqual(float(proj_iv.lower[3]), 0.0, places=6)
        self.assertAlmostEqual(float(proj_iv.upper[3]), 0.0, places=6)
        self.assertAlmostEqual(float(proj_iv.lower[4]), 0.0, places=6)
        self.assertAlmostEqual(float(proj_iv.upper[4]), 0.0, places=6)

    @unittest.skipUnless(HAS_IMMRAX, "requires jax and immrax")
    def test_project_wall_datum_interval_y_and_rotated_wall(self) -> None:
        """P_wall handles pi/2 y-walls and arbitrary rotated wall normals."""
        eps_mech = 0.0015
        eps_theta = math.radians(0.5)

        y_box = {
            "x_min": 0.10,
            "x_max": 0.25,
            "y_min": 0.70,
            "y_max": 0.90,
            "theta_min": 1.40,
            "theta_max": 1.70,
        }
        proj_y = project_wall_datum_interval(
            y_box,
            wall_normal_rad=math.pi / 2.0,
            wall_datum_coord=0.80,
            wall_heading_rad=math.pi / 2.0,
            eps_mech_m=eps_mech,
            eps_theta_rad=eps_theta,
        )
        self.assertAlmostEqual(proj_y["y_min"], 0.80 - eps_mech, places=6)
        self.assertAlmostEqual(proj_y["y_max"], 0.80 + eps_mech, places=6)
        self.assertGreaterEqual(proj_y["x_max"] - proj_y["x_min"], 0.15 - 1e-6)
        self.assertAlmostEqual(proj_y["theta_max"] - proj_y["theta_min"], 2.0 * eps_theta, places=6)

        diag_box = {
            "x_min": 0.20,
            "x_max": 0.60,
            "y_min": 0.20,
            "y_max": 0.60,
            "theta_min": 0.50,
            "theta_max": 1.00,
        }
        proj_diag = project_wall_datum_interval(
            diag_box,
            wall_normal_rad=math.pi / 4.0,
            wall_datum_coord=0.50,
            wall_heading_rad=math.pi / 4.0,
            eps_mech_m=eps_mech,
            eps_theta_rad=eps_theta,
        )
        cx = 0.5 * (proj_diag["x_min"] + proj_diag["x_max"])
        cy = 0.5 * (proj_diag["y_min"] + proj_diag["y_max"])
        normal_proj = cx * math.cos(math.pi / 4.0) + cy * math.sin(math.pi / 4.0)
        self.assertAlmostEqual(normal_proj, 0.50, places=5)
        self.assertAlmostEqual(
            proj_diag["theta_max"] - proj_diag["theta_min"], 2.0 * eps_theta, places=6
        )

    @unittest.skipUnless(HAS_IMMRAX, "requires jax and immrax")
    def test_wall_params_from_sample_honors_datum_and_heading(self) -> None:
        """_wall_params_from_sample reads wall_datum_coord and wall_heading_rad when present."""
        normal, datum, heading = _wall_params_from_sample({
            "x": 0.1,
            "y": 0.2,
            "heading": 0.3,
            "contact_mode": "wall_align",
            "wall_normal_rad": 0.0,
            "wall_datum_coord": 0.55,
            "wall_heading_rad": 0.02,
        })
        self.assertAlmostEqual(normal, 0.0, places=6)
        self.assertEqual(datum, 0.55)
        self.assertAlmostEqual(heading, 0.02, places=6)

    @unittest.skipUnless(HAS_IMMRAX, "requires jax and immrax")
    def test_immrax_validator_pybricks_1d_dispatch(self) -> None:
        """ImmraxValidator(..., propagation='pybricks_1d') runs dual-1D reachability."""
        jax_cfg = JAXRobotConfig(self.robot_cfg)
        validator = ImmraxValidator(jax_cfg, control_dt=0.02, propagation="pybricks_1d")
        samples = _straight_samples(length=0.4, v=0.4, n=10)
        unc = self.robot_cfg.uncertainties
        report = validator.validate_trajectory(
            samples,
            unc["cof"],
            unc["torque_headroom"],
            unc["gear_backlash_m"],
            unc["track_width_range"],
            unc["wheel_radius_range"],
            unc["inertia_kg_m2"],
        )
        self.assertEqual(report.get("propagation"), "pybricks_1d")
        env = report.get("reachability", {}).get("envelope", [])
        self.assertEqual(len(env), len(samples))
        self.assertIsInstance(report.get("passed"), bool)

    @unittest.skipUnless(HAS_IMMRAX, "requires jax and immrax")
    def test_immrax_validator_interaction_forces_audit(self) -> None:
        """Excessive interaction_forces trip motor/traction interval checks in ImmraxValidator."""
        jax_cfg = JAXRobotConfig(self.robot_cfg)
        validator = ImmraxValidator(jax_cfg, control_dt=0.02, propagation="plant")
        samples = _straight_samples(length=0.4, v=0.35, n=8)
        unc = self.robot_cfg.uncertainties

        base_report = validator.validate_trajectory(
            samples,
            unc["cof"],
            unc["torque_headroom"],
            unc["gear_backlash_m"],
            unc["track_width_range"],
            unc["wheel_radius_range"],
            unc["inertia_kg_m2"],
        )
        self.assertTrue(base_report["passed"])

        heavy_forces = [
            {
                "segment_index": 0,
                "force_n": 40.0,
                "force_uncertainty_n": 5.0,
                "moment_arm_m": 0.0,
            }
        ]
        overloaded_report = validator.validate_trajectory(
            samples,
            unc["cof"],
            unc["torque_headroom"],
            unc["gear_backlash_m"],
            unc["track_width_range"],
            unc["wheel_radius_range"],
            unc["inertia_kg_m2"],
            interaction_forces=heavy_forces,
        )
        self.assertFalse(overloaded_report["passed"])
        self.assertGreater(
            max(
                float(overloaded_report.get("max_motor_violation_N", 0.0)),
                float(overloaded_report.get("max_traction_violation_N", 0.0)),
            ),
            0.0,
        )

    def test_optimizer_avoid_obstacles_and_waiver(self) -> None:
        """TrajectoryOptimizer routes around obstacles when avoid_obstacles=True unless waived."""
        opt = TrajectoryOptimizer(self.robot_cfg)
        waypoints = [(0.0, 0.0, 0.0), (0.8, 0.0, 0.0)]
        obstacles = [
            {
                "name": "center_block",
                "x": 0.4,
                "y": 0.0,
                "width": 0.14,
                "length": 0.14,
                "margin": 0.01,
            }
        ]
        samples_avoid, stats_avoid = opt.solve(
            waypoints,
            num_samples_per_segment=10,
            obstacles=obstacles,
            avoid_obstacles=True,
            per_segment_dt=True,
        )
        self.assertTrue(stats_avoid.get("converged"), stats_avoid.get("error"))
        max_abs_y_avoid = max(abs(float(s["y"])) for s in samples_avoid)
        self.assertGreater(max_abs_y_avoid, 0.05)

        samples_waived, stats_waived = opt.solve(
            waypoints,
            num_samples_per_segment=10,
            obstacles=obstacles,
            avoid_obstacles=True,
            allow_contact_obstacles=["center_block"],
            per_segment_dt=True,
        )
        self.assertTrue(stats_waived.get("converged"), stats_waived.get("error"))
        max_abs_y_waived = max(abs(float(s["y"])) for s in samples_waived)
        self.assertLess(max_abs_y_waived, 0.02)

    def test_optimizer_interaction_forces_feedforward(self) -> None:
        """Feedforward interaction_forces shift solved wheel forces upward to overcome drag/push."""
        opt = TrajectoryOptimizer(self.robot_cfg)
        waypoints = [(0.0, 0.0, 0.0), (0.6, 0.0, 0.0)]
        _, stats_free = opt.solve(waypoints, num_samples_per_segment=8, per_segment_dt=True)
        self.assertTrue(stats_free.get("converged"))

        samples_free, _ = opt.solve(waypoints, num_samples_per_segment=8, per_segment_dt=True)
        samples_push, stats_push = opt.solve(
            waypoints,
            num_samples_per_segment=8,
            per_segment_dt=True,
            interaction_forces=[
                {
                    "segment_index": 0,
                    "force_n": 1.5,
                    "force_uncertainty_n": 0.1,
                    "moment_arm_m": 0.0,
                }
            ],
        )
        self.assertTrue(stats_push.get("converged"), stats_push.get("error"))
        mean_force_free = float(np.mean([s["fl"] + s["fr"] for s in samples_free]))
        mean_force_push = float(np.mean([s["fl"] + s["fr"] for s in samples_push]))
        self.assertGreater(mean_force_push, mean_force_free + 0.5)

    def test_optimizer_wall_align_contact_mode_and_ki024(self) -> None:
        """wall_align enforces gentle <=0.08 m/s contact & +-8 deg alignment while keeping KI-024."""
        opt = TrajectoryOptimizer(self.robot_cfg)
        waypoints = [(0.0, 0.0, 0.0), (0.35, 0.0, None), (0.70, 0.0, 0.0)]
        # KI-024: non-stop intermediate waypoint stays linked rather than splitting
        pinned = [(0.0, 0.0, 0.0), (0.35, 0.0, 0.0), (0.70, 0.0, 0.0)]
        self.assertEqual(
            opt.merge_conditions(waypoints, stop_waypoint_indices=[]),
            opt.merge_conditions(waypoints, stop_waypoint_indices=None),
        )
        self.assertNotEqual(
            opt.merge_conditions(pinned, stop_waypoint_indices=[1]),
            opt.merge_conditions(pinned, stop_waypoint_indices=[]),
        )

        meta = [
            {"x": 0.0, "y": 0.0, "heading": 0.0, "stop": False},
            {"x": 0.35, "y": 0.0, "heading": 0.0, "stop": False},
            {"x": 0.70, "y": 0.0, "heading": 0.0, "stop": True, "contact_mode": "wall_align"},
        ]
        samples, stats = opt.solve(
            waypoints,
            num_samples_per_segment=8,
            waypoint_metadata=meta,
            per_segment_dt=True,
        )
        self.assertTrue(stats.get("converged"), stats.get("error"))
        last = samples[-1]
        v_end = 0.5 * (float(last["vl"]) + float(last["vr"]))
        self.assertLessEqual(abs(v_end), 0.08 + 1e-4)
        self.assertLessEqual(abs(float(last["heading"])), math.radians(8.0) + 1e-3)

    def test_cli_mission_meta_roundtrip_and_gui_command_flags(self) -> None:
        """_load_waypoints extracts Wave 2 metadata and gui_server.build_command forwards flags."""
        import json
        import tempfile
        from pathlib import Path
        from overboard.gui_server import build_command, mission_document, mission_extras, mission_parts
        from overboard.main import _load_waypoints

        mission = {
            "waypoints": [
                {"x": 0.0, "y": 0.0, "heading": 0.0},
                {
                    "x": 0.5,
                    "y": 0.0,
                    "heading": 0.0,
                    "stop": True,
                    "contact_mode": "wall_align",
                    "wall_normal_rad": 0.0,
                    "wall_datum_coord": 0.5,
                    "allow_contact_obstacles": ["south_wall"],
                },
            ],
            "scoring": {"target_time_s": 1.0, "max_time_s": 3.0},
            "obstacles": [{"name": "south_wall", "x": 0.55, "y": 0.0, "width": 0.05, "length": 0.5}],
            "allow_contact_obstacles": ["south_wall"],
            "interaction_forces": [{"segment_index": 0, "force_n": 0.5, "force_uncertainty_n": 0.1}],
        }
        wps, scoring = mission_parts(mission)
        extras = mission_extras(mission)
        rebuilt = mission_document(wps, scoring, extras=extras)
        self.assertEqual(rebuilt["obstacles"], mission["obstacles"])
        self.assertEqual(rebuilt["allow_contact_obstacles"], mission["allow_contact_obstacles"])
        self.assertEqual(rebuilt["interaction_forces"], mission["interaction_forces"])

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            mission_file = tmp_path / "mission.json"
            mission_file.write_text(json.dumps(rebuilt), encoding="utf-8")

            loaded_wps, _ev, _th, stops, loaded_scoring, meta = _load_waypoints(
                str(mission_file), with_scoring=True, with_mission_meta=True
            )
            self.assertEqual(len(loaded_wps), 2)
            self.assertEqual(stops, [1])
            self.assertEqual(loaded_scoring["target_time_s"], 1.0)
            self.assertEqual(meta["obstacles"], mission["obstacles"])
            self.assertEqual(meta["allow_contact_obstacles"], mission["allow_contact_obstacles"])
            self.assertEqual(meta["interaction_forces"], mission["interaction_forces"])
            self.assertEqual(meta["waypoint_metadata"][1]["contact_mode"], "wall_align")
            self.assertEqual(meta["waypoint_metadata"][1]["wall_datum_coord"], 0.5)

            cmd = build_command(
                tmp_path,
                tmp_path / "cfg.json",
                mission_file,
                tmp_path / "out.traj",
                {
                    "avoid_obstacles": True,
                    "propagation": "pybricks_1d",
                    "validate": False,
                },
            )
            self.assertIn("--avoid-obstacles", cmd)
            self.assertIn("--propagation", cmd)
            self.assertIn("pybricks_1d", cmd)


if __name__ == "__main__":
    unittest.main()
