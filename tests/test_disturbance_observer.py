"""
Unit tests for the In-Situ Disturbance Observer (DOB) and 50 Hz telemetry analyzer (KI-064).
"""

import math
import os
import tempfile
import unittest

import numpy as np

from overboard.deploy.hub_deploy import write_telemetry_csv
from overboard.models.robot_model import RobotConfig
from overboard.sysid.disturbance_observer import (
    DisturbanceObserver,
    bake_interaction_forces,
    butterworth_2nd_order_coeffs,
    compare_plan_vs_reality,
    compute_motor_tractive_forces,
     estimate_accelerations,
    format_interaction_card,
    ingest_telemetry,
    zero_phase_butterworth_lpf,
)


class TestDisturbanceObserver(unittest.TestCase):
    """Tests for 50 Hz telemetry ingestion, Butterworth filter, DOB wrench, and Plan vs. Reality."""

    def setUp(self):
        self.robot_cfg = RobotConfig({
            "mass": 0.80,
            "inertia": 0.0030,
            "track_width": 0.12,
            "wheel_radius": 0.028,
            "t_max_nm": 0.18,
            "v_max_rad_s": 20.0,
            "gearing": 1.0,
            "gearbox_coulomb_nm": 0.0,
            "gearbox_viscous_nm_s": 0.0,
        })

    def test_butterworth_2nd_order_matches_scipy_and_attenuates_high_freq_noise(self):
        b, a = butterworth_2nd_order_coeffs(cutoff_hz=10.0, fs_hz=50.0)
        self.assertEqual(len(b), 3)
        self.assertEqual(len(a), 3)
        self.assertAlmostEqual(float(a[0]), 1.0, places=12)
        # Unity DC gain: sum(b) == sum(a)
        self.assertAlmostEqual(float(np.sum(b)), float(np.sum(a)), places=12)

        t = np.arange(0.0, 2.0, 0.02)  # 50 Hz, 100 samples
        clean = np.sin(2.0 * np.pi * 1.0 * t)
        noisy = clean + 0.5 * np.sin(2.0 * np.pi * 22.0 * t)
        filtered = zero_phase_butterworth_lpf(noisy, cutoff_hz=10.0, fs_hz=50.0)

        # Interior RMS error against clean 1 Hz wave should be small (zero phase shift)
        interior_rmse = float(np.sqrt(np.mean((filtered[15:-15] - clean[15:-15]) ** 2)))
        self.assertLess(interior_rmse, 0.05)

        try:
            from scipy.signal import butter, filtfilt

            b_sp, a_sp = butter(2, 10.0 / 25.0, btype="low")
            np.testing.assert_allclose(b, b_sp, rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(a, a_sp, rtol=1e-12, atol=1e-12)
            ref = filtfilt(b_sp, a_sp, noisy)
            np.testing.assert_allclose(filtered, ref, rtol=1e-10, atol=1e-10)
        except ImportError:
            pass

    def test_motor_tractive_forces_stall_noload_and_gearing(self):
        t_stall = 0.18
        w_noload = 20.0
        r_w = 0.028
        gearing = 1.5

        # At stall (v = 0, duty = 1.0): F = gearing * T_stall / r_w
        fl, fr = compute_motor_tractive_forces(
            v_L=[0.0],
            v_R=[0.0],
            duty_L=[1.0],
            duty_R=[0.5],
            t_stall_nm=t_stall,
            omega_no_load_rad_s=w_noload,
            wheel_radius_l_m=r_w,
            wheel_radius_r_m=r_w,
            gearing=gearing,
        )
        expected_stall = gearing * t_stall / r_w
        self.assertAlmostEqual(float(fl[0]), expected_stall, places=9)
        self.assertAlmostEqual(float(fr[0]), 0.5 * expected_stall, places=9)

        # At no-load wheel speed (omega_motor = gearing * v / r_w = w_noload) and duty = 1.0: F = 0
        v_nl = w_noload * r_w / gearing
        fl_nl, fr_nl = compute_motor_tractive_forces(
            v_L=[v_nl],
            v_R=[v_nl],
            duty_L=[1.0],
            duty_R=[1.0],
            t_stall_nm=t_stall,
            omega_no_load_rad_s=w_noload,
            wheel_radius_l_m=r_w,
            wheel_radius_r_m=r_w,
            gearing=gearing,
        )
        self.assertAlmostEqual(float(fl_nl[0]), 0.0, places=9)
        self.assertAlmostEqual(float(fr_nl[0]), 0.0, places=9)

    def test_dob_reconstructs_external_force_torque_arm_and_detects_interaction(self):
        # Simulate a 3.0 s run at 50 Hz (151 samples) with constant v = 0.30 m/s
        # across 3 segments of length 0.30 m each (total 0.90 m).
        # Between s = 0.52 m and s = 0.78 m (inside segment 2: [0.60, 0.90] or spanning seg 1-2),
        # let's set waypoints at (0,0), (0.25,0), (0.50,0), (0.90,0) so [0.52, 0.78] is in segment 2!
        waypoints = [
            {"x": 0.0, "y": 0.0},
            {"x": 0.25, "y": 0.0},
            {"x": 0.50, "y": 0.0},
            {"x": 0.90, "y": 0.0},
        ]

        dt = 0.02
        t_s = np.arange(0.0, 3.0 + 1e-9, dt)
        n = len(t_s)
        v_nom = 0.30
        s_m = v_nom * t_s

        # External interaction load on [0.52, 0.78] m:
        # F_ext = 4.2 N opposing forward motion, contact on left side d_arm = +0.043 m
        # so tau_ext = d_arm * F_ext = +0.1806 N*m.
        f_ext_true = np.zeros(n, dtype=float)
        tau_ext_true = np.zeros(n, dtype=float)
        mask = (s_m >= 0.52) & (s_m <= 0.78)
        f_ext_true[mask] = 4.2
        tau_ext_true[mask] = 4.2 * 0.043

        # Steady velocity (v_dot = 0, Omega_dot = 0):
        # F_L + F_R = F_ext, (W/2)*(F_R - F_L) = tau_ext
        w_track = self.robot_cfg.track_width
        f_r_req = 0.5 * (f_ext_true + (2.0 * tau_ext_true / w_track))
        f_l_req = 0.5 * (f_ext_true - (2.0 * tau_ext_true / w_track))

        # Invert motor law for duty_L, duty_R:
        # F_i = (T_stall / r) * (u_i - (v_i / r) / w_noload)
        r_w = self.robot_cfg.wheel_radius
        t_stall = self.robot_cfg.t_max_nm
        w_nl = self.robot_cfg.v_max_rad_s
        back_emf_u = (v_nom / r_w) / w_nl
        duty_l = (f_l_req * r_w / t_stall) + back_emf_u
        duty_r = (f_r_req * r_w / t_stall) + back_emf_u

        rows = [
            {
                "t_ms": float(t_s[i] * 1000.0),
                "v_L": v_nom,
                "v_R": v_nom,
                "duty_L": float(duty_l[i]),
                "duty_R": float(duty_r[i]),
                "yaw_rate_deg_s": 0.0,
                "pose_x": float(s_m[i]),
                "pose_y": 0.0,
                "heading": 0.0,
            }
            for i in range(n)
        ]

        with tempfile.TemporaryDirectory() as tmp:
            csv_path = os.path.join(tmp, "last_run.csv")
            write_telemetry_csv(rows, csv_path)
            dob = DisturbanceObserver(self.robot_cfg)
            obs = dob.observe(csv_path, waypoints=waypoints)

        # Verify free-space samples have near-zero estimated disturbance
        free_mask = s_m < 0.40
        np.testing.assert_allclose(obs.f_hat_ext_n[free_mask], 0.0, atol=1e-4)
        np.testing.assert_allclose(obs.tau_hat_ext_nm[free_mask], 0.0, atol=1e-4)
        np.testing.assert_allclose(obs.d_hat_arm_m[free_mask], 0.0, atol=1e-4)

        # Verify interaction window reconstruction
        np.testing.assert_allclose(obs.f_hat_ext_n[mask], 4.2, atol=1e-3)
        np.testing.assert_allclose(obs.tau_hat_ext_nm[mask], 4.2 * 0.043, atol=1e-3)
        np.testing.assert_allclose(obs.d_hat_arm_m[mask], 0.043, atol=1e-3)

        self.assertEqual(len(obs.interaction_forces), 1)
        inter = obs.interaction_forces[0]
        self.assertEqual(
            set(inter.keys()),
            {
                "segment_index",
                "s_start_m",
                "s_end_m",
                "force_n",
                "force_uncertainty_n",
                "moment_arm_m",
            },
        )
        self.assertEqual(inter["segment_index"], 2)
        self.assertAlmostEqual(inter["s_start_m"], 0.52, places=2)
        self.assertAlmostEqual(inter["s_end_m"], 0.78, places=2)
        self.assertAlmostEqual(inter["force_n"], 4.2, places=2)
        self.assertGreater(inter["force_uncertainty_n"], 0.0)
        self.assertAlmostEqual(inter["moment_arm_m"], 0.043, places=3)

        card = format_interaction_card(inter)
        self.assertIn("Detected Mission Interaction: F = 4.2 N", card)
        self.assertIn("from s = 0.52m to 0.78m", card)

        mission_doc = {"waypoints": waypoints}
        bake_interaction_forces(mission_doc, obs.interaction_forces)
        self.assertEqual(len(mission_doc["interaction_forces"]), 1)
        self.assertEqual(mission_doc["interaction_forces"][0]["segment_index"], 2)

    def test_moment_arm_denominator_floor_and_left_side_retardation_sign(self):
        # Verify:
        # 1. Left-side contact retarding left wheel (Omega_dot_meas < 0 with equal F_L = F_R)
        #    yields tau_hat_ext = (W/2)*(F_R - F_L) - I_z * Omega_dot_meas > 0 and d_hat_arm > 0.
        # 2. When |F_hat_ext| < 0.5 N, d_hat_arm uses denominator 0.5 N.
        dt = 0.02
        t_s = np.arange(0.0, 0.4 + 1e-9, dt)
        n = len(t_s)
        # Constant negative angular acceleration: Omega_dot = -2.0 rad/s^2 (yaw_rate_deg_s ramps down)
        omega_rad_s = -2.0 * t_s
        yaw_deg_s = np.degrees(omega_rad_s)

        # Zero motor duty and zero linear speed -> F_L = F_R = 0, F_hat_ext = 0
        telemetry = {
            "t_ms": t_s * 1000.0,
            "v_L": np.zeros(n),
            "v_R": np.zeros(n),
            "duty_L": np.zeros(n),
            "duty_R": np.zeros(n),
            "yaw_rate_deg_s": yaw_deg_s,
            "pose_x": np.zeros(n),
            "pose_y": np.zeros(n),
            "heading": np.zeros(n),
        }
        dob = DisturbanceObserver(self.robot_cfg)
        obs = dob.observe(telemetry)

        # tau_hat_ext = - I_z * Omega_dot_meas = -0.003 * (-2.0) = +0.006 N*m > 0
        expected_tau = -self.robot_cfg.inertia * (-2.0)
        np.testing.assert_allclose(obs.tau_hat_ext_nm, expected_tau, atol=1e-5)
        # Because |F_hat_ext| = 0 < 0.5 N, d_hat_arm = tau_hat_ext / 0.5
        np.testing.assert_allclose(obs.d_hat_arm_m, expected_tau / 0.5, atol=1e-5)

    def test_compare_plan_vs_reality_metrics_and_tube_enclosure(self):
        planned_samples = [
            {
                "t": 0.0,
                "x": 0.0,
                "y": 0.0,
                "heading": 0.0,
                "vl": 0.20,
                "vr": 0.20,
                "reachability_envelope": {
                    "x_min": -0.01,
                    "x_max": 0.01,
                    "y_min": -0.01,
                    "y_max": 0.01,
                },
            },
            {
                "t": 1.0,
                "x": 0.20,
                "y": 0.0,
                "heading": 0.0,
                "vl": 0.20,
                "vr": 0.20,
                "reachability_envelope": {
                    "x_min": 0.18,
                    "x_max": 0.22,
                    "y_min": -0.02,
                    "y_max": 0.02,
                },
            },
        ]

        # Case 1: Execution stays inside the reachability tube
        telem_inside = [
            {
                "t_ms": 0.0,
                "v_L": 0.20,
                "v_R": 0.20,
                "duty_L": 0.5,
                "duty_R": 0.5,
                "yaw_rate_deg_s": 0.0,
                "pose_x": 0.0,
                "pose_y": 0.0,
                "heading": 0.0,
            },
            {
                "t_ms": 500.0,
                "v_L": 0.17,
                "v_R": 0.21,
                "duty_L": 0.5,
                "duty_R": 0.5,
                "yaw_rate_deg_s": 0.0,
                "pose_x": 0.098,
                "pose_y": 0.005,
                "heading": 0.01,
            },
            {
                "t_ms": 1000.0,
                "v_L": 0.19,
                "v_R": 0.20,
                "duty_L": 0.5,
                "duty_R": 0.5,
                "yaw_rate_deg_s": 0.0,
                "pose_x": 0.196,
                "pose_y": -0.003,
                "heading": -0.02,
            },
        ]
        rep_in = compare_plan_vs_reality(planned_samples, telem_inside)
        self.assertTrue(rep_in["inside_reachability_tube"])
        self.assertTrue(rep_in["terminal_inside_tube"])
        self.assertEqual(rep_in["out_of_tube_samples"], 0)
        self.assertAlmostEqual(rep_in["enclosure_fraction"], 1.0)
        self.assertAlmostEqual(
            rep_in["terminal_tracking_error_m"],
            math.hypot(0.196 - 0.20, -0.003 - 0.0),
            places=6,
        )
        self.assertAlmostEqual(rep_in["peak_wheel_speed_error_m_s"], 0.03, places=6)

        # Case 2: Unmodelled load causes speed droop and pushes terminal pose outside tube
        telem_outside = list(telem_inside)
        telem_outside[-1] = dict(telem_inside[-1], pose_x=0.14, pose_y=0.035, v_L=0.05)
        rep_out = compare_plan_vs_reality(planned_samples, telem_outside)
        self.assertFalse(rep_out["inside_reachability_tube"])
        self.assertFalse(rep_out["terminal_inside_tube"])
        self.assertEqual(rep_out["out_of_tube_samples"], 1)
        self.assertAlmostEqual(rep_out["peak_wheel_speed_error_m_s"], 0.15, places=6)
        self.assertGreater(rep_out["max_tube_excursion_m"], 0.04)


if __name__ == "__main__":
    unittest.main()
