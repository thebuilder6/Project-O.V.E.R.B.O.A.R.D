"""
Unit tests for the Pybricks DriveBase Script Importer & Dual-1D Motion Profile Synthesizer.

Covers:
  - AST + sandboxed mock-device recording for straight, turn, curve, arc, settings,
    use_gyro, loops, functions, async/run_task, arithmetic, and variable assignments.
  - Sensor-wait loop fallbacks and attachment motor actuation action-stroke boundaries.
  - #Alignment: metadata comment extraction and speed-split deceleration sequence detection.
  - Pybricks v4.1.1 50 Hz (dt = 20 ms) 1D trapezoidal/triangular profile synthesis,
    settling pauses, and stop-and-spin time waste computation.
  - Dual-1D decoupled PID closed-loop step (zero cross-track feedback d(omega)/d(e_y) == 0),
    Immrax mjac/jac/nat inclusion compatibility, and Decision Score audit.
"""

from __future__ import annotations

import math
import unittest

import jax
import jax.numpy as jnp
import numpy as np

from overboard.importers import (
    PybricksScriptError,
    import_pybricks_script,
    parse_alignment_comments,
    record_pybricks_script,
)
from overboard.models.pybricks_drivebase import (
    PybricksPIDGains,
    build_pybricks_1d_tick_map,
    compute_1d_trapezoid_profile,
    compute_pybricks_1d_reachability,
    compute_unobservable_lateral_spread,
    dual_1d_pid_command,
    eval_1d_trapezoid,
    pybricks_1d_closed_loop_step,
    score_pybricks_script_audit,
    synthesize_pybricks_trajectory,
)
from overboard.models.robot_model import RobotConfig
from overboard.verification.validator import forward_integrate, validate_samples


class TestPybricksScriptImporter(unittest.TestCase):
    """Tests for AST validation, mock-device recording, #Alignment:, and speed splits."""

    def test_records_primitives_settings_and_speed_splits(self) -> None:
        script = """
#Alignment: the right corner of the robot, third thick line from the blue arc, facing north
from pybricks.hubs import PrimeHub
from pybricks.pupdevices import Motor
from pybricks.parameters import Port, Direction, Stop
from pybricks.robotics import DriveBase

hub = PrimeHub()
left = Motor(Port.F, Direction.COUNTERCLOCKWISE)
right = Motor(Port.B, Direction.CLOCKWISE)
drivebase = DriveBase(left, right, wheel_diameter=56, axle_track=114)

drivebase.use_gyro(True)
drivebase.settings(straight_speed=300, straight_acceleration=500, turn_rate=180, turn_acceleration=500)
drivebase.straight(575)
drivebase.turn(-90)
drivebase.straight(450)
drivebase.turn(-45)
drivebase.straight(-150)
drivebase.settings(straight_speed=75)
drivebase.straight(-100)  # gentle mission push
drivebase.curve(200, 45)
drivebase.arc(-150, 30)
"""
        res = record_pybricks_script(script)
        self.assertEqual(res.wheel_diameter_mm, 56.0)
        self.assertEqual(res.axle_track_mm, 114.0)
        self.assertTrue(res.final_settings.use_gyro)
        self.assertEqual(res.final_settings.straight_speed_mm_s, 75.0)

        # Alignment comment parsed
        self.assertEqual(len(res.alignment.comments), 1)
        self.assertIn("right_launch_area (blue)", res.alignment.clues)
        self.assertIn("line_offset=3", res.alignment.clues)
        self.assertAlmostEqual(res.start_pose[2], math.pi / 2.0, places=6)

        # Motion primitives recorded in exact order
        motion_types = [c.command for c in res.motion_commands]
        self.assertEqual(
            motion_types,
            ["straight", "turn", "straight", "turn", "straight", "straight", "curve", "arc"],
        )
        self.assertAlmostEqual(res.motion_commands[0].args["distance_mm"], 575.0)
        self.assertAlmostEqual(res.motion_commands[1].args["angle_deg"], -90.0)
        self.assertAlmostEqual(res.motion_commands[6].args["radius_mm"], 200.0)
        self.assertAlmostEqual(res.motion_commands[6].args["angle_deg"], 45.0)
        self.assertAlmostEqual(res.motion_commands[7].args["radius_mm"], -150.0)
        self.assertAlmostEqual(res.motion_commands[7].args["angle_deg"], 30.0)

        # Speed-split deceleration sequence detected: straight(-150) @ 300 -> straight(-100) @ 75
        self.assertEqual(len(res.speed_split_sequences), 1)
        split = res.speed_split_sequences[0]
        self.assertEqual(split["direction"], "backward")
        self.assertAlmostEqual(split["initial_speed_mm_s"], 300.0)
        self.assertAlmostEqual(split["final_speed_mm_s"], 75.0)
        self.assertAlmostEqual(split["total_distance_mm"], -250.0)
        self.assertTrue(res.motion_commands[4].is_speed_split)
        self.assertTrue(res.motion_commands[5].is_speed_split)
        self.assertEqual(res.motion_commands[5].stroke_role, "action")
        self.assertEqual(res.motion_commands[5].boundary_reason, "speed_split_push")

    def test_loops_functions_arithmetic_and_async_run_task(self) -> None:
        script = """
from pybricks.tools import run_task, wait

def square_leg(step_mm, deg_turn):
    drivebase.straight(step_mm)
    drivebase.turn(deg_turn)

async def main():
    base = 100
    for i in range(3):
        square_leg(base + i * 50, 90)
    await wait(40)

run_task(main())
"""
        res = record_pybricks_script(script)
        motion = res.motion_commands
        self.assertEqual(len(motion), 7)
        self.assertEqual([c.command for c in motion], ["straight", "turn"] * 3 + ["wait"])
        self.assertEqual(
            [c.args["distance_mm"] for c in motion if c.command == "straight"],
            [100.0, 150.0, 200.0],
        )
        self.assertEqual(
            [c.args["angle_deg"] for c in motion if c.command == "turn"],
            [90.0, 90.0, 90.0],
        )

    def test_sensor_wait_loop_fallback_and_attachment_boundaries(self) -> None:
        script = """
from pybricks.pupdevices import Motor, ColorSensor
from pybricks.parameters import Port

arm = Motor(Port.C)
sensor = ColorSensor(Port.E)

drivebase.straight(400)
while sensor.reflection() > 15:
    drivebase.drive(120, 0)
drivebase.stop()
arm.run_angle(500, 180)
drivebase.straight(-200)
"""
        res = record_pybricks_script(script, max_sensor_wait_iterations=1)
        commands = [c.command for c in res.commands]
        self.assertIn("sensor_wait", commands)
        self.assertIn("motor_action", commands)
        reasons = [b["reason"] for b in res.action_boundaries]
        self.assertIn("sensor_wait", reasons)
        self.assertIn("attachment_actuation", reasons)
        # Final retreat after attachment actuation is marked as action boundary
        self.assertEqual(res.motion_commands[-1].stroke_role, "action")

    def test_explicit_alignment_coordinates_and_security_rejection(self) -> None:
        meta = parse_alignment_comments("# Alignment: x=0.35, y=0.22, heading=45deg")
        self.assertEqual(meta.confidence, "explicit")
        self.assertAlmostEqual(meta.start_pose[0], 0.35)
        self.assertAlmostEqual(meta.start_pose[1], 0.22)
        self.assertAlmostEqual(meta.start_pose[2], math.radians(45.0))

        with self.assertRaises(PybricksScriptError):
            record_pybricks_script("import os\nos.system('echo unsafe')")

        with self.assertRaises(PybricksScriptError):
            record_pybricks_script("x = ().__class__.__bases__")


class TestPybricksMotionSynthesizerAndDual1D(unittest.TestCase):
    """Tests for 50 Hz profile synthesis, stop-and-spin waste, and Dual-1D PID reachability."""

    def test_1d_trapezoidal_and_triangular_profiles(self) -> None:
        # Trapezoidal case: 1.0 m at v_max=0.4 m/s, a=0.8 m/s^2
        # d_accel = 0.4^2 / (2*0.8) = 0.1 m, d_decel = 0.1 m, d_cruise = 0.8 m
        prof_trap = compute_1d_trapezoid_profile(1.0, v_max=0.4, accel=0.8)
        self.assertFalse(prof_trap["is_triangular"])
        self.assertAlmostEqual(prof_trap["v_peak"], 0.4)
        self.assertAlmostEqual(prof_trap["d_cruise"], 0.8)
        self.assertAlmostEqual(prof_trap["total_time_s"], 0.5 + 2.0 + 0.5)
        pos_end, vel_end, _ = eval_1d_trapezoid(prof_trap, prof_trap["total_time_s"])
        self.assertAlmostEqual(pos_end, 1.0)
        self.assertAlmostEqual(vel_end, 0.0)

        # Triangular case: short 0.05 m move cannot reach v_max=0.4 m/s at a=0.8 m/s^2
        prof_tri = compute_1d_trapezoid_profile(0.05, v_max=0.4, accel=0.8)
        self.assertTrue(prof_tri["is_triangular"])
        self.assertLess(prof_tri["v_peak"], 0.4)
        self.assertAlmostEqual(prof_tri["t_cruise"], 0.0)
        pos_mid, vel_mid, _ = eval_1d_trapezoid(prof_tri, prof_tri["t_accel"])
        self.assertAlmostEqual(pos_mid, 0.025)
        self.assertAlmostEqual(vel_mid, prof_tri["v_peak"])

    def test_50hz_trajectory_synthesis_and_waste_metrics(self) -> None:
        script = """
#Alignment: x=0.0, y=0.0, heading=0deg
drivebase.settings(straight_speed=250, straight_acceleration=500, turn_rate=180, turn_acceleration=500)
drivebase.straight(500)
drivebase.turn(-90)
drivebase.straight(300)
drivebase.settings(straight_speed=80)
drivebase.straight(100)  # gentle push
"""
        bundle = import_pybricks_script(script, dt=0.02, settle_time_s=0.08)
        samples = bundle["samples"]
        waste = bundle["waste_metrics"]
        rc = bundle["robot_config"]

        self.assertGreater(len(samples), 20)
        # Strictly monotone timestamps at ~20 ms
        ts = [s["t"] for s in samples]
        dts = np.diff(ts)
        self.assertTrue(np.all(dts > 0.0))
        self.assertAlmostEqual(float(np.median(dts)), 0.02, places=4)

        # Required OVERBOARD sample keys present on every sample
        required_keys = {
            "t", "x", "y", "heading", "theta", "v", "omega",
            "vl", "vr", "v_L", "v_R", "al", "ar", "fl", "fr", "stroke_role",
        }
        for s in samples:
            self.assertTrue(required_keys.issubset(s.keys()))

        # Pose geometry: 0.5 m along +x, turn -90 deg (CCW +90 deg -> +y), then 0.3 + 0.1 = 0.4 m along +y
        last = samples[-1]
        self.assertAlmostEqual(last["x"], 0.50, places=3)
        self.assertAlmostEqual(last["y"], 0.40, places=3)
        self.assertAlmostEqual(last["heading"], math.pi / 2.0, places=3)
        self.assertAlmostEqual(last["vl"], 0.0, places=6)
        self.assertAlmostEqual(last["vr"], 0.0, places=6)

        # Forward integration check agrees with synthesized samples
        _, errs = forward_integrate(samples, rc, fine_dt=0.001)
        self.assertLess(errs["max_pos_error_m"], 0.002)
        self.assertLess(errs["final_pos_error_m"], 0.002)

        # Stop-and-spin waste metrics populated and positive
        self.assertEqual(waste["num_stops"], 4)
        self.assertEqual(waste["num_turns"], 1)
        self.assertEqual(waste["num_straights"], 3)
        self.assertAlmostEqual(waste["settle_time_s"], 4 * 0.08, places=5)
        self.assertGreater(waste["spin_time_s"], 0.5)
        self.assertGreater(waste["stop_and_spin_waste_s"], waste["settle_time_s"])
        self.assertGreater(waste["stop_and_spin_waste_pct"], 10.0)
        self.assertIn("spent stopped/spinning", waste["summary_label"])

    def test_curve_and_arc_sign_conventions(self) -> None:
        # Forward-right curve: radius=+200 mm, angle=+90 deg -> x > 0, y < 0, heading = -pi/2
        syn_fr = synthesize_pybricks_trajectory(
            [{"command": "curve", "args": {"radius_mm": 200.0, "angle_deg": 90.0}}],
            start_pose=(0.0, 0.0, 0.0),
            settle_time_s=0.0,
        )
        end_fr = syn_fr["samples"][-1]
        self.assertAlmostEqual(end_fr["x"], 0.20, places=3)
        self.assertAlmostEqual(end_fr["y"], -0.20, places=3)
        self.assertAlmostEqual(end_fr["heading"], -math.pi / 2.0, places=3)

        # Forward-left arc: radius=-200 mm, angle=+90 deg -> x > 0, y > 0, heading = +pi/2
        syn_fl = synthesize_pybricks_trajectory(
            [{"command": "arc", "args": {"radius_mm": -200.0, "angle_deg": 90.0}}],
            start_pose=(0.0, 0.0, 0.0),
            settle_time_s=0.0,
        )
        end_fl = syn_fl["samples"][-1]
        self.assertAlmostEqual(end_fl["x"], 0.20, places=3)
        self.assertAlmostEqual(end_fl["y"], 0.20, places=3)
        self.assertAlmostEqual(end_fl["heading"], math.pi / 2.0, places=3)

    def test_dual_1d_pid_zero_cross_track_feedback_and_immrax_reachability(self) -> None:
        gains = PybricksPIDGains()
        # Verify d(v_cmd, omega_cmd) / d(x, y) == 0 via JAX autodiff on pybricks_1d_closed_loop_step
        u_ref = jnp.array([0.20, 0.0, 0.25, 0.0, 0.02], dtype=jnp.float64)
        w = jnp.array([0.45, 0.85, 0.0002, 0.0965, 0.028, 0.0024, 1.0, 0.0], dtype=jnp.float64)
        state = jnp.array([0.18, 0.05, 0.0, 0.18, 0.0, 0.0, 0.0], dtype=jnp.float64)

        jac = jax.jacrev(
            lambda st: pybricks_1d_closed_loop_step(st, u_ref, w, nom_track_width=0.0965, gains=gains)
        )(state)
        # Next heading theta (index 2) and odometry states (indices 3..6) have ZERO derivative w.r.t. x (0) and y (1)!
        self.assertAlmostEqual(float(jnp.max(jnp.abs(jac[2:, 0:2]))), 0.0, places=12)
        # Position (x, y) has unit identity sensitivity to initial (x, y) offset (eigenvalue 1, zero contraction!)
        self.assertAlmostEqual(float(jac[0, 0]), 1.0, places=12)
        self.assertAlmostEqual(float(jac[1, 1]), 1.0, places=12)

        # Run full Immrax mjac reachability on a multi-leg script and verify monotonic tube growth
        script = """
drivebase.settings(straight_speed=300, straight_acceleration=600, turn_rate=180, turn_acceleration=600)
drivebase.straight(600)
drivebase.turn(-90)
drivebase.straight(500)
"""
        bundle = import_pybricks_script(script, start_pose=(0.2, 0.2, 0.0))
        reach = compute_pybricks_1d_reachability(
            bundle["samples"],
            bundle["robot_config"],
            inclusion="mjac",
        )
        self.assertEqual(reach["propagation"], "pybricks_1d")
        self.assertFalse(reach["diverged"])
        self.assertEqual(len(reach["envelope"]), len(bundle["samples"]))
        # Terminal spread must be strictly larger than initial spread because e_y is unobservable
        init_env = reach["envelope"][0]
        init_rad = math.hypot(
            0.5 * (init_env["x_max"] - init_env["x_min"]),
            0.5 * (init_env["y_max"] - init_env["y_min"]),
        )
        self.assertGreater(reach["terminal_spread_m"], init_rad * 2.5)
        self.assertGreater(reach["unobservable_lateral_spread_m"], init_rad)

        # Verify Decision Score (score_version: 1) and Audit Card generation
        scored = score_pybricks_script_audit(bundle, reachability_report=reach)
        self.assertEqual(scored["score_version"], 1)
        self.assertIn("physical", scored["categories"])
        self.assertIn("accuracy", scored["categories"])
        self.assertIn("quality", scored["categories"])
        self.assertIn("duration", scored["categories"])
        self.assertIn("audit_card", scored)
        self.assertGreater(scored["audit_card"]["total_run_time_s"], 1.0)


if __name__ == "__main__":
    unittest.main()
