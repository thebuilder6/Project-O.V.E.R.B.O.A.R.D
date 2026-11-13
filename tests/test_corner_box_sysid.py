"""Unit tests for Corner-Box Zero-Tape SysId (KI-059, Phase 2 Item 2.2)."""

from __future__ import annotations

from contextlib import redirect_stdout
import io
import math
import os
import sys
import types
import unittest

import numpy as np

from overboard.sysid import corner_box
from overboard.sysid import fit as fit_mod
from overboard.sysid.corner_box import (
    CornerBoxSession,
    EARLY_STALL_DISTANCE_FRAC,
    EARLY_STALL_DUTY_PCT,
    EARLY_STALL_OMEGA_RAD_S,
    GYRO_SPIKE_THRESHOLD_DEG_S2,
    LABEL_BUMP_DETECTED,
    LABEL_EARLY_STALL,
    LABEL_OUTLIER_3SIGMA,
    OUTLIER_SIGMA,
    TRIAL_SPECS,
    assess_calibration_tier,
    audit_corner_box_session,
    audit_trial_run,
    detect_early_stall,
    detect_gyro_spike,
    detect_statistical_outliers,
    fit_corner_box,
    normalize_trial_id,
    parse_contact_line,
    parse_contact_readout,
)
from overboard.sysid.digital_twin import DigitalTwinConfig
from overboard.sysid.fit import fit_session, parse_session
from tests.firmware_stubs import GcStub, install_firmware_stubs

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PYBRICKS_CODE = os.path.join(REPO_ROOT, "pybricks_code")
if PYBRICKS_CODE not in sys.path:
    sys.path.insert(0, PYBRICKS_CODE)


_CB_HEADER = (
    "t_ms,loop_ms,v_cmd_mm_s,w_cmd_deg_s,duty_l,duty_r,l_deg,r_deg,"
    "gyro_z_rad_s,ax_m_s2,ay_m_s2,batt_mv,batt_ma,l_load_mNm,r_load_mNm"
)


def _first_order(times: np.ndarray, cmd: np.ndarray, gain: float, tau_s: float, delay_s: float) -> np.ndarray:
    delayed = np.interp(times - delay_s, times, cmd, left=cmd[0])
    out = np.zeros_like(delayed)
    for i in range(1, len(times)):
        dt = times[i] - times[i - 1]
        alpha = 1.0 - math.exp(-dt / tau_s)
        out[i] = out[i - 1] + alpha * (gain * delayed[i - 1] - out[i - 1])
    return out


def _synth_t1_block(
    run_id: int = 1,
    repeat: int = 0,
    wheel_radius_m: float = 0.028,
    t_stall_nm: float = 0.14,
    omega_nl_rad_s: float = 20.0,
    gain: float = 0.96,
    tau_s: float = 0.06,
    delay_s: float = 0.02,
    drift_deg_per_m: float = 1.5,
    gyro_bias_deg_s: float = 0.2,
    gyro_spike_deg_s2: float = 0.0,
    early_stall: bool = False,
) -> str:
    times = np.arange(0.0, 4.0, 0.01)
    v_cmd_m_s = np.zeros_like(times)
    duty = np.zeros_like(times)

    # Three distinct speed steps so drift regression (>= 3 points) and step fit both calibrate
    v_cmd_m_s[(times >= 0.2) & (times < 1.0)] = 0.50
    duty[(times >= 0.2) & (times < 1.0)] = 100.0
    v_cmd_m_s[(times >= 1.3) & (times < 2.1)] = -0.50
    duty[(times >= 1.3) & (times < 2.1)] = -100.0
    v_cmd_m_s[(times >= 2.4) & (times < 3.2)] = 0.30
    duty[(times >= 2.4) & (times < 3.2)] = 65.0

    v_meas = _first_order(times, v_cmd_m_s, gain, tau_s, delay_s)
    if early_stall:
        # Stall prematurely at t = 0.35s (< 85% of target distance) while duty = 100%
        v_meas[times >= 0.35] = 0.0

    omega_wheel = v_meas / wheel_radius_m
    angle_deg = np.cumsum(omega_wheel * 0.01) * 180.0 / math.pi

    # Motor torque along linear torque-speed curve: T = T_stall * (u - omega / omega_nl)
    u_frac = duty / 100.0
    torque_nm = np.where(
        np.abs(u_frac) > 0.1,
        t_stall_nm * (u_frac - omega_wheel / omega_nl_rad_s),
        0.0,
    )
    load_mnm = torque_nm * 1000.0

    gyro_deg_s = gyro_bias_deg_s + drift_deg_per_m * v_meas
    if gyro_spike_deg_s2 > 0.0:
        # Inject a 1-tick kick at t = 0.50 s
        gyro_deg_s[50] += gyro_spike_deg_s2 * 0.01
    gyro_rad_s = np.radians(gyro_deg_s)
    ax = np.gradient(v_meas, times)

    lines = [
        "TEST_START t1_straight_step",
        f"META,run_id,{run_id}",
        "META,test,t1_straight_step",
        "META,trial_id,T1",
        f"META,repeat,{repeat}",
        "META,wheel_diameter_mm,56",
        "META,axle_track_mm,96.5",
        "META,target_distance_m,0.80",
        "DATA",
        _CB_HEADER,
    ]
    for i, t in enumerate(times):
        lines.append(
            f"{t * 1000.0:.2f},10.0,{v_cmd_m_s[i] * 1000.0:.2f},0.0,"
            f"{duty[i]:.1f},{duty[i]:.1f},{angle_deg[i]:.2f},{angle_deg[i]:.2f},"
            f"{gyro_rad_s[i]:.6f},{ax[i]:.3f},0.0,8000,500,{load_mnm[i]:.2f},{load_mnm[i]:.2f}"
        )
    lines.append(f"TEST_END,{len(times)}")
    return "\n".join(lines)


def _synth_spin_block(
    trial_id: str,
    run_id: int,
    repeat: int = 0,
    wheel_radius_m: float = 0.028,
    track_width_m: float = 0.0965,
    gain: float = 0.95,
    tau_s: float = 0.07,
    delay_s: float = 0.02,
    gyro_scale: float = 0.99,
) -> str:
    is_cw = trial_id == "T2"
    name = "t2_cw_spin" if is_cw else "t3_ccw_spin"
    sign = 1.0 if is_cw else -1.0
    times = np.arange(0.0, 3.0, 0.01)
    w_cmd_deg_s = np.zeros_like(times)
    duty_l = np.zeros_like(times)
    duty_r = np.zeros_like(times)

    w_cmd_deg_s[(times >= 0.2) & (times < 2.2)] = sign * 180.0
    duty_l[(times >= 0.2) & (times < 2.2)] = sign * 75.0
    duty_r[(times >= 0.2) & (times < 2.2)] = -sign * 75.0

    w_cmd_rad_s = np.radians(w_cmd_deg_s)
    w_true_rad_s = _first_order(times, w_cmd_rad_s, gain, tau_s, delay_s)
    # Pybricks w_cmd is CW+, IMU gyro_z is CCW+
    gyro_rad_s = -w_true_rad_s / gyro_scale

    # Wheel encoders for in-place spin
    v_wheel = 0.5 * track_width_m * w_true_rad_s
    d_deg = np.cumsum((v_wheel / wheel_radius_m) * 0.01) * 180.0 / math.pi
    l_deg = d_deg
    r_deg = -d_deg

    lines = [
        f"TEST_START {name}",
        f"META,run_id,{run_id}",
        f"META,test,{name}",
        f"META,trial_id,{trial_id}",
        f"META,repeat,{repeat}",
        "META,wheel_diameter_mm,56",
        f"META,axle_track_mm,{track_width_m * 1000.0}",
        "DATA",
        _CB_HEADER,
    ]
    for i, t in enumerate(times):
        lines.append(
            f"{t * 1000.0:.2f},10.0,0.0,{w_cmd_deg_s[i]:.2f},"
            f"{duty_l[i]:.1f},{duty_r[i]:.1f},{l_deg[i]:.2f},{r_deg[i]:.2f},"
            f"{gyro_rad_s[i]:.6f},0.0,0.0,8000,400,60.0,-60.0"
        )
    lines.append(f"TEST_END,{len(times)}")
    return "\n".join(lines)


def _synth_square_block(
    trial_id: str,
    run_id: int,
    repeat: int = 0,
    k_l: float = 0.99,
    k_r: float = 1.01,
    b_eff_m: float = 0.0985,
    b_nom_m: float = 0.0965,
    side_m: float = 0.25,
    s_y_nom_m: float = 0.05,
    s_x_nom_m: float = 0.05,
    brake_slip_ratio: float = 0.03,
) -> str:
    direction = "cw" if trial_id == "T4" else "ccw"
    name = "t4_wall_square_cw" if direction == "cw" else "t5_wall_square_ccw"
    k_avg = 0.5 * (k_l + k_r)
    delta_k = k_r - k_l
    end_pose = fit_mod._square_end_pose(k_avg, delta_k, b_eff_m, direction, side_m, b_nom_m)
    x_start_m = float(end_pose[0])
    y_start_m = float(end_pose[1])
    h_rad = fit_mod._wrap_pi(float(end_pose[2]))

    # Inverse of contact readout mapping:
    # sin(Delta_theta) = (s_R_contact - s_L_contact) / W
    # x_start = s_y - s_y_nom  =>  s_y = s_y_nom + x_start
    # y_start = -(s_x - s_x_nom) => s_x = s_x_nom - y_start
    diff_s = b_nom_m * math.sin(h_rad)
    s_y_m = s_y_nom_m + x_start_m
    s_x_m = s_x_nom_m - y_start_m
    s_l_contact_m = -s_y_m - 0.5 * diff_s
    s_r_contact_m = -s_y_m + 0.5 * diff_s

    contact_line = (
        f"CONTACT_READOUT,{direction},{s_l_contact_m:.6f},{s_r_contact_m:.6f},"
        f"{s_y_m:.6f},{s_y_nom_m:.6f},{s_x_m:.6f},{s_x_nom_m:.6f},{b_nom_m:.6f},{side_m:.4f}"
    )

    times = np.arange(0.0, 1.0, 0.02)
    lines = [
        f"TEST_START {name}",
        f"META,run_id,{run_id}",
        f"META,test,{name}",
        f"META,trial_id,{trial_id}",
        f"META,repeat,{repeat}",
        "META,poses,1",
        "META,wheel_diameter_mm,56",
        f"META,axle_track_mm,{b_nom_m * 1000.0}",
        f"META,square_side_mm,{int(side_m * 1000)}",
        f"META,square_direction,{direction}",
        f"META,brake_slip_ratio,{brake_slip_ratio}",
        "DATA",
        contact_line,
        _CB_HEADER,
    ]
    for i, t in enumerate(times):
        deg = i * 15.0
        lines.append(
            f"{t * 1000.0:.2f},20.0,140.0,0.0,50.0,50.0,{deg:.1f},{deg:.1f},"
            "0.0,0.0,0.0,8000,300,40.0,40.0"
        )
    lines.append(f"TEST_END,{len(times)}")
    return "\n".join(lines)


class TestContactReadoutAndUMBmark(unittest.TestCase):
    """Step 3 contact readout parser and UMBmark closed-form / LSQ integration."""

    def test_heading_and_offset_readout_formula(self):
        w = 0.150
        expected_theta_deg = 4.25
        expected_theta_rad = math.radians(expected_theta_deg)
        diff_s = w * math.sin(expected_theta_rad)
        s_l = -0.050 - 0.5 * diff_s
        s_r = -0.050 + 0.5 * diff_s

        res = parse_contact_readout(
            s_L_contact_m=s_l,
            s_R_contact_m=s_r,
            track_width_m=w,
            s_y_m=0.062,
            s_y_nom_m=0.050,
            s_x_m=0.041,
            s_x_nom_m=0.050,
            direction="cw",
            side_m=0.25,
        )
        self.assertFalse(res["clamped"])
        self.assertAlmostEqual(res["delta_theta_deg"], expected_theta_deg, places=6)
        self.assertAlmostEqual(res["delta_y_m"], 0.012, places=6)
        self.assertAlmostEqual(res["delta_x_m"], -0.009, places=6)
        self.assertAlmostEqual(res["x_m"], 0.012, places=6)
        self.assertAlmostEqual(res["y_m"], 0.009, places=6)

    def test_contact_line_round_trip(self):
        line = "CONTACT_READOUT,ccw,-0.052000,-0.048000,0.050000,0.045000,0.053000,0.050000,0.100000,0.2500"
        parsed = parse_contact_line(line)
        self.assertIsNotNone(parsed)
        self.assertEqual(parsed["direction"], "ccw")
        expected_rad = math.asin(0.004 / 0.100)
        self.assertAlmostEqual(parsed["delta_theta_rad"], expected_rad, places=6)
        self.assertAlmostEqual(parsed["x_m"], 0.005, places=6)
        self.assertAlmostEqual(parsed["y_m"], -0.003, places=6)

    def test_t4_t5_contact_readout_recovers_umbmark_geometry_in_fit_session(self):
        blocks = []
        run_id = 1
        for rep in range(3):
            blocks.append(
                _synth_square_block(
                    "T4", run_id, repeat=rep, k_l=0.988, k_r=1.012, b_eff_m=0.099, b_nom_m=0.0965
                )
            )
            run_id += 1
            blocks.append(
                _synth_square_block(
                    "T5", run_id, repeat=rep, k_l=0.988, k_r=1.012, b_eff_m=0.099, b_nom_m=0.0965
                )
            )
            run_id += 1

        runs = parse_session("\n".join(blocks))
        result = fit_session(runs, wheel_radius_m=0.028, track_width_m=0.0965)
        geom = result["wheel_geometry"]

        self.assertTrue(geom["calibrated"])
        self.assertTrue(geom["lsq_agreement"])
        self.assertEqual(geom["n_repeats"], 3)
        self.assertAlmostEqual(geom["kL"], 0.988, delta=0.003)
        self.assertAlmostEqual(geom["kR"], 1.012, delta=0.003)
        self.assertAlmostEqual(geom["b_eff_m"], 0.099, delta=0.001)
        self.assertAlmostEqual(geom["asymmetry_delta_k"], 0.024, delta=0.003)


class TestBadRunRejectionDetectors(unittest.TestCase):
    """Automatic bad-run rejection: Gyro Spike, Early Stall, and 3-sigma Outlier."""

    def test_gyro_spike_detector_flags_bump_above_1200_deg_s2(self):
        t = np.arange(0.0, 1.0, 0.01)
        clean_gyro = np.full_like(t, 45.0)
        res_clean = detect_gyro_spike(t, clean_gyro)
        self.assertFalse(res_clean["flagged"])
        self.assertIsNone(res_clean["label"])

        bumped_gyro = clean_gyro.copy()
        # 15 deg/s jump over 10 ms = 1500 deg/s^2 > 1200 deg/s^2
        bumped_gyro[40] += 15.0
        res_bump = detect_gyro_spike(t, bumped_gyro)
        self.assertTrue(res_bump["flagged"])
        self.assertEqual(res_bump["label"], LABEL_BUMP_DETECTED)
        self.assertGreater(res_bump["peak_alpha_z_deg_s2"], GYRO_SPIKE_THRESHOLD_DEG_S2)

    def test_early_stall_detector_flags_premature_obstruction(self):
        t = np.arange(0.0, 2.0, 0.01)
        duty = np.full_like(t, 75.0)
        omega = np.full_like(t, 12.0)
        dist = np.linspace(0.0, 0.50, t.size)

        res_ok = detect_early_stall(t, duty, duty, omega, omega, distance_m=dist, target_distance_m=0.50)
        self.assertFalse(res_ok["flagged"])

        # Obstruction at 40% of target distance (< 85%)
        omega_stalled = omega.copy()
        omega_stalled[(dist >= 0.20) & (dist < 0.30)] = 0.01
        res_stall = detect_early_stall(
            t, duty, duty, omega_stalled, omega_stalled, distance_m=dist, target_distance_m=0.50
        )
        self.assertTrue(res_stall["flagged"])
        self.assertEqual(res_stall["label"], LABEL_EARLY_STALL)
        self.assertLess(res_stall["stall_progress_frac"], EARLY_STALL_DISTANCE_FRAC)

        # Intentional wall contact at 92% of target distance (>= 85%) is NOT flagged
        omega_late = omega.copy()
        omega_late[dist >= 0.46] = 0.0
        res_late = detect_early_stall(
            t, duty, duty, omega_late, omega_late, distance_m=dist, target_distance_m=0.50
        )
        self.assertFalse(res_late["flagged"])

    def test_statistical_3sigma_outlier_filter(self):
        values = [0.480, 0.482, 0.479, 0.481, 0.950]
        res = detect_statistical_outliers(values, sigma=OUTLIER_SIGMA)
        self.assertEqual(res["outlier_indices"], [4])
        self.assertEqual(res["label"], LABEL_OUTLIER_3SIGMA)

        clean_values = [0.480, 0.482, 0.479, 0.481]
        res_clean = detect_statistical_outliers(clean_values, sigma=OUTLIER_SIGMA)
        self.assertEqual(res_clean["outlier_indices"], [])
        self.assertIsNone(res_clean["label"])

    def test_flagged_trials_are_excluded_from_fit_and_retryable_in_session(self):
        bumped_t1 = parse_session(_synth_t1_block(run_id=1, repeat=0, gyro_spike_deg_s2=1800.0))[0]
        stalled_t1 = parse_session(_synth_t1_block(run_id=2, repeat=1, early_stall=True))[0]
        clean_t1 = parse_session(_synth_t1_block(run_id=3, repeat=2))[0]

        sess = CornerBoxSession(wheel_radius_m=0.028, track_width_m=0.0965)
        a1 = sess.record_run(bumped_t1)
        self.assertEqual(a1.status, "flagged")
        self.assertIn(LABEL_BUMP_DETECTED, a1.labels)

        # Retry T1 with a stalled run -> still flagged
        sess.retry_trial("T1")
        a2 = sess.record_run(stalled_t1)
        self.assertEqual(a2.status, "flagged")
        self.assertIn(LABEL_EARLY_STALL, a2.labels)

        # Retry T1 with clean run -> ok
        sess.retry_trial("T1")
        a3 = sess.record_run(clean_t1)
        self.assertEqual(a3.status, "ok")
        self.assertEqual(len(sess.accepted_runs()), 1)


class TestProgressiveCalibrationTiersAndRecovery(unittest.TestCase):
    """Tier 1 (T1+T2+T3) and Tier 2 (Tier 1 + T4 + T5) parameter recovery."""

    def test_tier_progression_and_parameter_recovery(self):
        # 1. Incomplete (only T1) -> Tier 0
        t1_only = parse_session(_synth_t1_block(run_id=1, repeat=0))
        tier0 = assess_calibration_tier(t1_only)
        self.assertEqual(tier0["tier"], 0)
        self.assertEqual(tier0["missing_for_next_tier"], ["T2", "T3"])
        self.assertFalse(tier0["unlocked"]["fast_solve"])

        # 2. Tier 1: T1 + T2 + T3 -> calibrates motor curve, actuator, gyro scale, backlash
        tier1_text = "\n".join([
            _synth_t1_block(run_id=1, repeat=0, t_stall_nm=0.14, omega_nl_rad_s=20.0),
            _synth_spin_block("T2", run_id=2, repeat=0, gyro_scale=0.985),
            _synth_spin_block("T3", run_id=3, repeat=0, gyro_scale=0.985),
        ])
        tier1_runs = parse_session(tier1_text)
        fit1 = fit_corner_box(tier1_runs, wheel_radius_m=0.028, track_width_m=0.0965)

        cb1 = fit1["corner_box"]
        self.assertEqual(cb1["tier"], 1)
        self.assertTrue(cb1["unlocked"]["fast_solve"])
        self.assertFalse(cb1["unlocked"]["validate"])
        self.assertTrue(fit1["actuator"]["straight"]["calibrated"])
        self.assertTrue(fit1["actuator"]["turn"]["calibrated"])
        self.assertTrue(fit1["stall_torque"]["calibrated"])
        self.assertAlmostEqual(fit1["stall_torque"]["t_max_nm"], 0.14, delta=0.015)
        self.assertTrue(fit1["drivetrain"]["calibrated"])
        self.assertAlmostEqual(fit1["drivetrain"]["no_load_speed_rad_s"], 20.0, delta=1.5)
        self.assertTrue(fit1["odometry"]["calibrated"])
        self.assertAlmostEqual(fit1["odometry"]["heading_scale"], 0.985, delta=0.02)
        self.assertTrue(fit1["backlash"]["calibrated"])

        # 3. Tier 2: Tier 1 + T4 + T5 -> calibrates kL, kR, b_eff, asymmetry, drift, brake slip
        tier2_text = "\n".join([
            _synth_t1_block(run_id=1, repeat=0, drift_deg_per_m=1.8),
            _synth_spin_block("T2", run_id=2, repeat=0),
            _synth_spin_block("T3", run_id=3, repeat=0),
            _synth_square_block("T4", run_id=4, repeat=0, k_l=0.99, k_r=1.01, b_eff_m=0.098, brake_slip_ratio=0.025),
            _synth_square_block("T5", run_id=5, repeat=0, k_l=0.99, k_r=1.01, b_eff_m=0.098, brake_slip_ratio=0.025),
        ])
        tier2_runs = parse_session(tier2_text)
        fit2 = fit_corner_box(tier2_runs, wheel_radius_m=0.028, track_width_m=0.0965)

        cb2 = fit2["corner_box"]
        self.assertEqual(cb2["tier"], 2)
        self.assertTrue(cb2["unlocked"]["fast_solve"])
        self.assertTrue(cb2["unlocked"]["validate"])
        self.assertTrue(cb2["unlocked"]["safe_preset"])

        geom = fit2["wheel_geometry"]
        self.assertTrue(geom["calibrated"])
        self.assertAlmostEqual(geom["kL"], 0.99, delta=0.005)
        self.assertAlmostEqual(geom["kR"], 1.01, delta=0.005)
        self.assertAlmostEqual(geom["b_eff_m"], 0.098, delta=0.001)
        self.assertAlmostEqual(geom["asymmetry_delta_k"], 0.02, delta=0.005)

        self.assertTrue(fit2["drift"]["calibrated"])
        self.assertTrue(fit2["slip"]["calibrated"])
        self.assertAlmostEqual(fit2["slip"]["brake_ratio_median"], 0.025, places=4)

        # Verify DigitalTwinConfig loads the Tier 2 fit cleanly
        twin = DigitalTwinConfig.from_dict(fit2)
        self.assertTrue(twin.enabled)
        self.assertIsNotNone(twin.wheel_geometry_tuple())


class TestPybricksCornerBoxScript(unittest.TestCase):
    """Hub-side MicroPython Corner-Box script constraints and execution."""

    def _load_hub_script(self):
        install_firmware_stubs()

        class _Battery:
            def voltage(self):
                return 8100

            def current(self):
                return 250

        class _Imu:
            def angular_velocity(self):
                return (0.0, 0.0, 0.0)

            def acceleration(self):
                return (0.0, 0.0, 9810.0)

        class _Light:
            def on(self, _color):
                pass

        class _Buttons:
            def pressed(self):
                return ("CENTER",)

        class _System:
            def set_stop_button(self, _btns):
                pass

        class _Hub:
            battery = _Battery()
            imu = _Imu()
            light = _Light()
            buttons = _Buttons()
            system = _System()

        class _Motor:
            def __init__(self):
                self._angle = 0.0

            def angle(self):
                return self._angle

            def load(self):
                return 65.0

            def dc(self, _duty):
                self._angle += 2.0

        class _DriveBase:
            def reset(self, distance=0, angle=0):
                pass

            def drive(self, speed, turn_rate):
                pass

            def stop(self):
                pass

            def distance(self):
                return 0

            def angle(self):
                return 0.0

            def state(self):
                return (0, 0, 0, 0)

        rc = types.ModuleType("robot_config")
        rc.hub = _Hub()
        rc.motorLeft = _Motor()
        rc.motorRight = _Motor()
        rc.drivebase = _DriveBase()
        rc.WHEEL_DIAMETER_MM = 56
        rc.AXLE_TRACK_MM = 96.5
        sys.modules["robot_config"] = rc

        import importlib
        import sysid_corner_box

        importlib.reload(sysid_corner_box)
        sysid_corner_box.gc = GcStub
        sysid_corner_box.wait = lambda _ms: None
        return sysid_corner_box

    def test_no_array_module_is_used(self):
        script_path = os.path.join(PYBRICKS_CODE, "sysid_corner_box.py")
        with open(script_path, "r", encoding="utf-8") as handle:
            source = handle.read()
        self.assertNotIn("import array", source)
        self.assertNotIn("from array", source)

    def test_datum_home_and_contact_readout_emit_structured_lines(self):
        mod = self._load_hub_script()

        clock = {"t": 0}

        class _FastWatch:
            def reset(self):
                clock["t"] = 0

            def time(self):
                clock["t"] += 50
                return clock["t"]

        mod.StopWatch = _FastWatch
        buf = io.StringIO()
        with redirect_stdout(buf):
            home_res = mod.datum_home(touch_west=False, timeout_ms=300)
            read_res = mod.contact_readout(direction="cw", s_y_nom_m=0.05, s_x_nom_m=0.05, timeout_ms=300)
        out = buf.getvalue()
        self.assertTrue(home_res["stalled_south"])
        self.assertIn("DATUM_HOMED,south=1", out)
        self.assertIn("CONTACT_READOUT,cw,", out)
        self.assertIn("POSE,", out)
        self.assertEqual(read_res["direction"], "cw")


if __name__ == "__main__":
    unittest.main()
