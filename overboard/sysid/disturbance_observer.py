"""
In-Situ Disturbance Observer (DOB) and 50 Hz Hub Telemetry Analyzer (KI-064).

Transforms the differential-drive robot into a dynamic force/torque sensor by
reconstructing unmodelled external interaction forces and contact yaw torques
along the executed path from 50 Hz motor encoder, duty-cycle, and gyro logs.

Mathematical formulation (Phase 2 Item 2.3):
  1. Nominal motor tractive forces from calibrated electro-mechanical parameters:
       omega_i(t) = gearing * v_i(t) / r_i
       F_i(t) = (gearing / r_i) * [
           T_stall * u_i(t) - (T_stall / omega_no_load) * omega_i(t)
       ],  i in {L, R}
  2. Forward and angular accelerations v_dot_meas(t), Omega_dot_meas(t) via a
     zero-phase 2nd-order Butterworth low-pass filter (f_cutoff = 10 Hz, pure
     NumPy implementation with no SciPy runtime dependency).
  3. Coordinate convention:
     - Counter-clockwise (CCW) positive yaw rate Omega_z and heading theta
     - +y to the left of the chassis centerline
     - F_ext > 0 opposing forward motion
  4. Linear momentum balance:
       F_hat_ext(t) = (F_L(t) + F_R(t)) - m * v_dot_meas(t) - F_drag(v_meas(t))
  5. Angular momentum balance:
       tau_hat_ext(t) = (W / 2) * (F_R(t) - F_L(t))
                        - tau_drag(Omega_meas(t)) - I_z * Omega_dot_meas(t)
  6. Effective contact moment arm:
       d_hat_arm(t) = tau_hat_ext(t) / max(|F_hat_ext(t)|, 0.5)
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from overboard.deploy.hub_deploy import (
    TELEMETRY_COLUMNS,
    parse_telemetry_lines,
    read_telemetry_csv,
)
from overboard.models.drivetrain_physics import diff_drive_ik, wrap_angle
from overboard.models.robot_model import RobotConfig


DEFAULT_CUTOFF_HZ = 10.0
DEFAULT_FS_HZ = 50.0
DEFAULT_FORCE_THRESHOLD_N = 1.0
MOMENT_ARM_FORCE_FLOOR_N = 0.5


@dataclass(frozen=True)
class DisturbanceObservation:
    """Time- and arc-length-indexed disturbance observer output."""

    t_s: np.ndarray
    s_m: np.ndarray
    v_meas_m_s: np.ndarray
    omega_meas_rad_s: np.ndarray
    v_dot_meas_m_s2: np.ndarray
    omega_dot_meas_rad_s2: np.ndarray
    f_left_n: np.ndarray
    f_right_n: np.ndarray
    f_drag_n: np.ndarray
    tau_drag_nm: np.ndarray
    f_hat_ext_n: np.ndarray
    tau_hat_ext_nm: np.ndarray
    d_hat_arm_m: np.ndarray
    pose_x_m: np.ndarray
    pose_y_m: np.ndarray
    heading_rad: np.ndarray
    interaction_forces: List[Dict[str, Any]]
    cards: List[str]

    def to_dict(self) -> Dict[str, Any]:
        """Serialize observation arrays and detected interactions to a JSON-safe dict."""
        return {
            "t_s": self.t_s.tolist(),
            "s_m": self.s_m.tolist(),
            "v_meas_m_s": self.v_meas_m_s.tolist(),
            "omega_meas_rad_s": self.omega_meas_rad_s.tolist(),
            "v_dot_meas_m_s2": self.v_dot_meas_m_s2.tolist(),
            "omega_dot_meas_rad_s2": self.omega_dot_meas_rad_s2.tolist(),
            "f_left_n": self.f_left_n.tolist(),
            "f_right_n": self.f_right_n.tolist(),
            "f_drag_n": self.f_drag_n.tolist(),
            "tau_drag_nm": self.tau_drag_nm.tolist(),
            "f_hat_ext_n": self.f_hat_ext_n.tolist(),
            "tau_hat_ext_nm": self.tau_hat_ext_nm.tolist(),
            "d_hat_arm_m": self.d_hat_arm_m.tolist(),
            "pose_x_m": self.pose_x_m.tolist(),
            "pose_y_m": self.pose_y_m.tolist(),
            "heading_rad": self.heading_rad.tolist(),
            "interaction_forces": list(self.interaction_forces),
            "cards": list(self.cards),
        }


# ---------------------------------------------------------------------------
# Pure-NumPy Zero-Phase 2nd-Order Butterworth Low-Pass Filter
# ---------------------------------------------------------------------------

def butterworth_2nd_order_coeffs(
    cutoff_hz: float = DEFAULT_CUTOFF_HZ,
    fs_hz: float = DEFAULT_FS_HZ,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute digital 2nd-order Butterworth low-pass filter coefficients (b, a).

    Uses the bilinear transform with frequency pre-warping, matching
    ``scipy.signal.butter(2, cutoff_hz / (0.5 * fs_hz), btype="low")`` without
    requiring SciPy to be installed.
    """
    if cutoff_hz <= 0.0:
        raise ValueError(f"cutoff_hz must be positive, got {cutoff_hz}")
    if fs_hz <= 0.0:
        raise ValueError(f"fs_hz must be positive, got {fs_hz}")
    nyquist = 0.5 * float(fs_hz)
    if cutoff_hz >= nyquist:
        raise ValueError(
            f"cutoff_hz ({cutoff_hz}) must be strictly below Nyquist ({nyquist})"
        )

    wn = float(cutoff_hz) / nyquist
    k = math.tan(0.5 * math.pi * wn)
    k2 = k * k
    sqrt2_k = math.sqrt(2.0) * k
    norm = 1.0 + sqrt2_k + k2

    b0 = k2 / norm
    b = np.array([b0, 2.0 * b0, b0], dtype=float)
    a = np.array(
        [1.0, 2.0 * (k2 - 1.0) / norm, (1.0 - sqrt2_k + k2) / norm],
        dtype=float,
    )
    return b, a


def _lfilter_biquad(
    b: np.ndarray,
    a: np.ndarray,
    x: np.ndarray,
    zi: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Direct-Form II Transposed 2nd-order IIR filter over a 1D NumPy array."""
    b0, b1, b2 = float(b[0]), float(b[1]), float(b[2])
    a1, a2 = float(a[1]), float(a[2])
    y = np.empty_like(x, dtype=float)
    if zi is None:
        z0 = 0.0
        z1 = 0.0
    else:
        z0 = float(zi[0])
        z1 = float(zi[1])

    for i in range(len(x)):
        xi = float(x[i])
        yi = b0 * xi + z0
        z0 = b1 * xi - a1 * yi + z1
        z1 = b2 * xi - a2 * yi
        y[i] = yi
    return y


def _biquad_step_zi(b: np.ndarray, a: np.ndarray) -> np.ndarray:
    """Steady-state initial condition zi for unit-step input (matches scipy.signal.lfilter_zi)."""
    # For a normalized low-pass filter where sum(b) == sum(a):
    #   z0 + b0 * 1 = 1  => z0 = 1 - b0 (more generally (b1 + b2 - a1 - a2) / sum(a) ...)
    # Exact linear system (I - A) z = b[1:] - a[1:] * b[0]:
    #   z0 + a1 * z0 - z1 = b1 - a1 * b0
    #   a2 * z0 + z1      = b2 - a2 * b0
    # Adding the two equations gives (1 + a1 + a2) * z0 = (b1 + b2) - (a1 + a2) * b0.
    denom = 1.0 + float(a[1]) + float(a[2])
    if abs(denom) < 1e-15:
        return np.zeros(2, dtype=float)
    z0 = ((float(b[1]) + float(b[2])) - (float(a[1]) + float(a[2])) * float(b[0])) / denom
    z1 = float(b[2]) - float(a[2]) * float(b[0]) - float(a[2]) * z0
    return np.array([z0, z1], dtype=float)


def zero_phase_butterworth_lpf(
    signal: Sequence[float],
    cutoff_hz: float = DEFAULT_CUTOFF_HZ,
    fs_hz: float = DEFAULT_FS_HZ,
) -> np.ndarray:
    """Zero-phase 2nd-order Butterworth low-pass filter (pure NumPy filtfilt).

    Applies forward-backward IIR filtering with odd reflection padding and
    steady-state initial conditions, achieving zero phase distortion and
    matching ``scipy.signal.filtfilt(b, a, signal)``.
    """
    x = np.asarray(signal, dtype=float)
    if x.ndim != 1:
        raise ValueError("zero_phase_butterworth_lpf expects a 1D signal")
    n = len(x)
    if n < 3 or cutoff_hz >= 0.5 * fs_hz:
        return x.copy()

    b, a = butterworth_2nd_order_coeffs(cutoff_hz=cutoff_hz, fs_hz=fs_hz)
    zi = _biquad_step_zi(b, a)

    # Standard filtfilt padlen for 2nd-order filter is 3 * max(len(a), len(b)) - 3 = 6
    padlen = min(6, n - 1)
    if padlen > 0:
        left_pad = 2.0 * x[0] - x[padlen:0:-1]
        right_pad = 2.0 * x[-1] - x[-2 : -padlen - 2 : -1]
        x_pad = np.concatenate([left_pad, x, right_pad])
    else:
        x_pad = x.copy()

    y_fwd = _lfilter_biquad(b, a, x_pad, zi=zi * x_pad[0])
    y_bwd = _lfilter_biquad(b, a, y_fwd[::-1], zi=zi * y_fwd[-1])[::-1]

    if padlen > 0:
        return y_bwd[padlen:-padlen].copy()
    return y_bwd.copy()


# ---------------------------------------------------------------------------
# Telemetry Ingestion & Preprocessing
# ---------------------------------------------------------------------------

def ingest_telemetry(
    source: Union[str, Path, Sequence[Any], Dict[str, Any]],
) -> Dict[str, np.ndarray]:
    """Load and validate 50 Hz telemetry logs into 1D NumPy arrays.

    Accepts:
      - Path to ``last_run.csv`` (``str`` or ``Path``)
      - Raw CSV / console log string or sequence of console lines
      - Sequence of row dicts with ``TELEMETRY_COLUMNS``
      - Dict of column arrays/lists

    Returns a dictionary of float64 NumPy arrays with keys:
      ``t_ms``, ``t_s``, ``v_L``, ``v_R``, ``duty_L``, ``duty_R``,
      ``yaw_rate_deg_s``, ``omega_meas``, ``pose_x``, ``pose_y``,
      ``heading``, ``v_meas``, ``s_m``.
    """
    rows: List[Dict[str, float]] = []
    if isinstance(source, dict):
        # Dict of column sequences
        n = len(source.get("t_ms", source.get("t_s", ())))
        if n == 0:
            raise ValueError("telemetry dict contains no samples")
        t_ms_arr = (
            np.asarray(source["t_ms"], dtype=float)
            if "t_ms" in source
            else np.asarray(source["t_s"], dtype=float) * 1000.0
        )
        v_l = np.asarray(source["v_L" if "v_L" in source else "vl"], dtype=float)
        v_r = np.asarray(source["v_R" if "v_R" in source else "vr"], dtype=float)
        duty_l = np.asarray(source.get("duty_L", source.get("duty_l", np.zeros(n))), dtype=float)
        duty_r = np.asarray(source.get("duty_R", source.get("duty_r", np.zeros(n))), dtype=float)
        yaw_deg_s = np.asarray(
            source.get("yaw_rate_deg_s", np.zeros(n)), dtype=float
        )
        pose_x = np.asarray(source.get("pose_x", source.get("x", np.zeros(n))), dtype=float)
        pose_y = np.asarray(source.get("pose_y", source.get("y", np.zeros(n))), dtype=float)
        heading = np.asarray(
            source.get(
                "heading",
                np.radians(source["heading_deg"]) if "heading_deg" in source else np.zeros(n),
            ),
            dtype=float,
        )
        for i in range(n):
            rows.append({
                "t_ms": float(t_ms_arr[i]),
                "v_L": float(v_l[i]),
                "v_R": float(v_r[i]),
                "duty_L": float(duty_l[i]),
                "duty_R": float(duty_r[i]),
                "yaw_rate_deg_s": float(yaw_deg_s[i]),
                "pose_x": float(pose_x[i]),
                "pose_y": float(pose_y[i]),
                "heading": float(heading[i]),
            })
    elif isinstance(source, (str, Path)):
        text_or_path = str(source)
        if "\n" not in text_or_path and os.path.exists(text_or_path):
            rows = read_telemetry_csv(text_or_path)
        else:
            rows = parse_telemetry_lines(text_or_path)
    elif isinstance(source, Sequence):
        items = list(source)
        if items and isinstance(items[0], dict):
            for item in items:
                t_ms_val = (
                    float(item["t_ms"])
                    if "t_ms" in item
                    else float(item.get("t", item.get("t_s", 0.0))) * 1000.0
                )
                vl_val = float(item["v_L" if "v_L" in item else "vl"])
                vr_val = float(item["v_R" if "v_R" in item else "vr"])
                dl_val = float(item.get("duty_L", item.get("duty_l", 0.0)))
                dr_val = float(item.get("duty_R", item.get("duty_r", 0.0)))
                yaw_val = float(item.get("yaw_rate_deg_s", 0.0))
                px_val = float(item.get("pose_x", item.get("x", 0.0)))
                py_val = float(item.get("pose_y", item.get("y", 0.0)))
                if "heading" in item:
                    h_val = float(item["heading"])
                elif "heading_deg" in item:
                    h_val = math.radians(float(item["heading_deg"]))
                else:
                    h_val = 0.0
                vals = (t_ms_val, vl_val, vr_val, dl_val, dr_val, yaw_val, px_val, py_val, h_val)
                if all(math.isfinite(v) for v in vals):
                    rows.append(dict(zip(TELEMETRY_COLUMNS, vals)))
        else:
            rows = parse_telemetry_lines(items)
    else:
        raise TypeError(f"unsupported telemetry source type {type(source)!r}")

    if not rows:
        raise ValueError("no valid telemetry rows found in source")

    t_ms = np.array([r["t_ms"] for r in rows], dtype=float)
    t_s = t_ms / 1000.0
    v_L = np.array([r["v_L"] for r in rows], dtype=float)
    v_R = np.array([r["v_R"] for r in rows], dtype=float)
    duty_L = np.array([r["duty_L"] for r in rows], dtype=float)
    duty_R = np.array([r["duty_R"] for r in rows], dtype=float)
    yaw_rate_deg_s = np.array([r["yaw_rate_deg_s"] for r in rows], dtype=float)
    pose_x = np.array([r["pose_x"] for r in rows], dtype=float)
    pose_y = np.array([r["pose_y"] for r in rows], dtype=float)
    heading = np.array([r["heading"] for r in rows], dtype=float)

    # Normalize duty cycles if logged in percent [-100, 100] instead of [-1, 1]
    max_abs_duty = max(float(np.max(np.abs(duty_L))), float(np.max(np.abs(duty_R))))
    if max_abs_duty > 1.05:
        duty_L = np.clip(duty_L / 100.0, -1.0, 1.0)
        duty_R = np.clip(duty_R / 100.0, -1.0, 1.0)
    else:
        duty_L = np.clip(duty_L, -1.0, 1.0)
        duty_R = np.clip(duty_R, -1.0, 1.0)

    v_meas = 0.5 * (v_L + v_R)
    omega_meas = np.radians(yaw_rate_deg_s)

    # Cumulative arc length s(t) along trajectory
    s_m = _compute_arc_length(t_s, v_meas, pose_x, pose_y)

    return {
        "t_ms": t_ms,
        "t_s": t_s,
        "v_L": v_L,
        "v_R": v_R,
        "duty_L": duty_L,
        "duty_R": duty_R,
        "yaw_rate_deg_s": yaw_rate_deg_s,
        "omega_meas": omega_meas,
        "pose_x": pose_x,
        "pose_y": pose_y,
        "heading": heading,
        "v_meas": v_meas,
        "s_m": s_m,
    }


def _compute_arc_length(
    t_s: np.ndarray,
    v_meas: np.ndarray,
    pose_x: np.ndarray,
    pose_y: np.ndarray,
) -> np.ndarray:
    """Compute cumulative trajectory arc length s(t) in metres."""
    n = len(t_s)
    if n <= 1:
        return np.zeros(n, dtype=float)
    dx = np.diff(pose_x)
    dy = np.diff(pose_y)
    ds_pose = np.hypot(dx, dy)
    dt = np.maximum(np.diff(t_s), 0.0)
    v_mid = 0.5 * (np.abs(v_meas[:-1]) + np.abs(v_meas[1:]))
    ds_vel = v_mid * dt
    # Use pose chord distance when pose changes are present; fall back to integrated
    # wheel speed if pose columns were not populated.
    if float(np.sum(ds_pose)) > 1e-6:
        ds = ds_pose
    else:
        ds = ds_vel
    s_m = np.empty(n, dtype=float)
    s_m[0] = 0.0
    np.cumsum(ds, out=s_m[1:])
    return s_m


# ---------------------------------------------------------------------------
# DOB Physics: Tractive Forces, Accelerations, Drag, and Wrench Reconstruction
# ---------------------------------------------------------------------------

def infer_sampling_rate_hz(t_s: np.ndarray, default_fs_hz: float = DEFAULT_FS_HZ) -> float:
    """Estimate sampling frequency in Hz from time vector t_s."""
    if len(t_s) < 2:
        return float(default_fs_hz)
    dts = np.diff(t_s)
    pos_dts = dts[dts > 1e-9]
    if len(pos_dts) == 0:
        return float(default_fs_hz)
    median_dt = float(np.median(pos_dts))
    return 1.0 / median_dt if median_dt > 0.0 else float(default_fs_hz)


def estimate_accelerations(
    t_s: Sequence[float],
    v_meas: Sequence[float],
    omega_meas: Sequence[float],
    cutoff_hz: float = DEFAULT_CUTOFF_HZ,
    fs_hz: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute filtered forward and angular accelerations (v_dot_meas, Omega_dot_meas).

    Differentiates encoder linear velocity and gyro yaw rate with respect to time
    and applies a zero-phase 2nd-order Butterworth low-pass filter (f_cutoff = 10 Hz).
    """
    t_arr = np.asarray(t_s, dtype=float)
    v_arr = np.asarray(v_meas, dtype=float)
    w_arr = np.asarray(omega_meas, dtype=float)
    if len(t_arr) < 2:
        return np.zeros_like(v_arr), np.zeros_like(w_arr)

    actual_fs = float(fs_hz) if fs_hz is not None else infer_sampling_rate_hz(t_arr)
    v_dot_raw = np.gradient(v_arr, t_arr)
    w_dot_raw = np.gradient(w_arr, t_arr)

    if len(t_arr) >= 3 and actual_fs > 2.0 * cutoff_hz:
        v_dot = zero_phase_butterworth_lpf(v_dot_raw, cutoff_hz=cutoff_hz, fs_hz=actual_fs)
        w_dot = zero_phase_butterworth_lpf(w_dot_raw, cutoff_hz=cutoff_hz, fs_hz=actual_fs)
    else:
        v_dot = v_dot_raw
        w_dot = w_dot_raw
    return v_dot, w_dot


def compute_motor_tractive_forces(
    v_L: Sequence[float],
    v_R: Sequence[float],
    duty_L: Sequence[float],
    duty_R: Sequence[float],
    t_stall_nm: float,
    omega_no_load_rad_s: float,
    wheel_radius_l_m: float,
    wheel_radius_r_m: Optional[float] = None,
    gearing: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute nominal left and right wheel tractive forces F_L(t), F_R(t) in Newtons.

    Implements:
        omega_i(t) = gearing * v_i(t) / r_i
        F_i(t) = (gearing / r_i) * [
            T_stall * u_i(t) - (T_stall / omega_no_load) * omega_i(t)
        ]
    """
    r_l = float(wheel_radius_l_m)
    r_r = float(wheel_radius_r_m if wheel_radius_r_m is not None else wheel_radius_l_m)
    if r_l <= 0.0 or r_r <= 0.0:
        raise ValueError("wheel radii must be positive")
    if t_stall_nm <= 0.0:
        raise ValueError(f"t_stall_nm must be positive, got {t_stall_nm}")
    if omega_no_load_rad_s <= 0.0:
        raise ValueError(f"omega_no_load_rad_s must be positive, got {omega_no_load_rad_s}")
    if gearing <= 0.0:
        raise ValueError(f"gearing must be positive, got {gearing}")

    vl = np.asarray(v_L, dtype=float)
    vr = np.asarray(v_R, dtype=float)
    ul = np.asarray(duty_L, dtype=float)
    ur = np.asarray(duty_R, dtype=float)

    omega_l = float(gearing) * vl / r_l
    omega_r = float(gearing) * vr / r_r

    k_emf = float(t_stall_nm) / float(omega_no_load_rad_s)
    tau_l = float(t_stall_nm) * ul - k_emf * omega_l
    tau_r = float(t_stall_nm) * ur - k_emf * omega_r

    f_l = (float(gearing) / r_l) * tau_l
    f_r = (float(gearing) / r_r) * tau_r
    return f_l, f_r


def compute_drivetrain_drag(
    v_meas: Sequence[float],
    omega_meas: Sequence[float],
    config: Optional[RobotConfig] = None,
    linear_drag_n_s_m: float = 0.0,
    angular_drag_nm_s_rad: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute nominal free-space longitudinal drag F_drag(v) and yaw drag tau_drag(Omega).

    Accounts for gearbox Coulomb/viscous friction declared on ``RobotConfig`` plus
    optional linear/angular viscous damping coefficients.
    """
    v_arr = np.asarray(v_meas, dtype=float)
    w_arr = np.asarray(omega_meas, dtype=float)
    f_drag = float(linear_drag_n_s_m) * v_arr
    tau_drag = float(angular_drag_nm_s_rad) * w_arr

    if config is not None:
        coulomb_nm = float(getattr(config, "gearbox_coulomb_nm", 0.0) or 0.0)
        viscous_nm_s = float(getattr(config, "gearbox_viscous_nm_s", 0.0) or 0.0)
        if coulomb_nm > 0.0 or viscous_nm_s > 0.0:
            r_w = max(float(config.wheel_radius), 1e-6)
            b_w = float(config.track_width)
            gearing = float(config.gearing)
            vl = v_arr - 0.5 * b_w * w_arr
            vr = v_arr + 0.5 * b_w * w_arr
            omega_l = gearing * vl / r_w
            omega_r = gearing * vr / r_w
            tau_gb_l = coulomb_nm * np.tanh(omega_l / 0.0873) + viscous_nm_s * omega_l
            tau_gb_r = coulomb_nm * np.tanh(omega_r / 0.0873) + viscous_nm_s * omega_r
            fl_gb = (gearing / r_w) * tau_gb_l
            fr_gb = (gearing / r_w) * tau_gb_r
            f_drag = f_drag + (fl_gb + fr_gb)
            tau_drag = tau_drag + 0.5 * b_w * (fr_gb - fl_gb)

    return f_drag, tau_drag


def _segment_s_boundaries(
    planned_samples: Optional[Sequence[Dict[str, Any]]],
    segment_samples: Optional[Sequence[int]] = None,
    waypoints: Optional[Sequence[Dict[str, Any]]] = None,
) -> Optional[List[float]]:
    """Compute cumulative arc-length boundaries [s_0, s_1, ..., s_M] per mission segment."""
    if planned_samples and len(planned_samples) >= 2:
        px = np.array([float(s["x"]) for s in planned_samples], dtype=float)
        py = np.array([float(s["y"]) for s in planned_samples], dtype=float)
        ds = np.hypot(np.diff(px), np.diff(py))
        s_plan = np.concatenate([[0.0], np.cumsum(ds)])
        n_samples = len(planned_samples)

        if segment_samples:
            boundaries = [0.0]
            idx = 0
            for count in segment_samples:
                idx = min(n_samples - 1, idx + max(1, int(count) - 1))
                boundaries.append(float(s_plan[idx]))
            if len(boundaries) >= 2:
                return boundaries

        if waypoints and len(waypoints) >= 2:
            n_seg = len(waypoints) - 1
            indices = [
                min(n_samples - 1, int(round(i * (n_samples - 1) / n_seg)))
                for i in range(n_seg + 1)
            ]
            return [float(s_plan[i]) for i in indices]

    if waypoints and len(waypoints) >= 2:
        boundaries = [0.0]
        total = 0.0
        for i in range(len(waypoints) - 1):
            w0, w1 = waypoints[i], waypoints[i + 1]
            total += math.hypot(
                float(w1.get("x", 0.0)) - float(w0.get("x", 0.0)),
                float(w1.get("y", 0.0)) - float(w0.get("y", 0.0)),
            )
            boundaries.append(total)
        return boundaries

    return None


def _resolve_segment_index(
    s_mid_m: float,
    boundaries: Optional[Sequence[float]],
    default_segment_index: int = 0,
) -> int:
    if not boundaries or len(boundaries) < 2:
        return int(default_segment_index)
    n_seg = len(boundaries) - 1
    for seg_idx in range(n_seg):
        if s_mid_m <= float(boundaries[seg_idx + 1]) + 1e-9:
            return seg_idx
    return n_seg - 1


def format_interaction_card(interaction: Dict[str, Any]) -> str:
    """Format a Studio interaction card string for a detected interaction."""
    f_n = float(interaction["force_n"])
    f_unc = float(interaction["force_uncertainty_n"])
    arm_m = float(interaction["moment_arm_m"])
    torque_nm = float(interaction.get("torque_nm", f_n * arm_m))
    s_start = float(interaction["s_start_m"])
    s_end = float(interaction["s_end_m"])
    arm_cm = arm_m * 100.0
    return (
        f"[Detected Mission Interaction: F = {f_n:.1f} N ± {f_unc:.1f} N, "
        f"Torque = {torque_nm:+.2f} N·m (Arm: {arm_cm:+.1f} cm) "
        f"from s = {s_start:.2f}m to {s_end:.2f}m]"
    )


def detect_interaction_segments(
    s_m: Sequence[float],
    f_hat_ext_n: Sequence[float],
    tau_hat_ext_nm: Sequence[float],
    d_hat_arm_m: Sequence[float],
    force_threshold_n: float = DEFAULT_FORCE_THRESHOLD_N,
    min_samples: int = 2,
    planned_samples: Optional[Sequence[Dict[str, Any]]] = None,
    segment_samples: Optional[Sequence[int]] = None,
    waypoints: Optional[Sequence[Dict[str, Any]]] = None,
    default_segment_index: int = 0,
) -> List[Dict[str, Any]]:
    """Detect trajectory intervals where |F_hat_ext| > force_threshold_n (default 1.0 N).

    Returns a list of dicts matching the mission JSON ``interaction_forces`` schema:
        {
          "segment_index": int,
          "s_start_m": float,
          "s_end_m": float,
          "force_n": float,
          "force_uncertainty_n": float,
          "moment_arm_m": float,
        }
    """
    s_arr = np.asarray(s_m, dtype=float)
    f_arr = np.asarray(f_hat_ext_n, dtype=float)
    tau_arr = np.asarray(tau_hat_ext_nm, dtype=float)
    arm_arr = np.asarray(d_hat_arm_m, dtype=float)

    n = len(s_arr)
    if n == 0:
        return []

    active = np.abs(f_arr) > float(force_threshold_n)
    if not np.any(active):
        return []

    # Bridge single-sample dropouts inside a contiguous contact event
    bridged = active.copy()
    for i in range(1, n - 1):
        if not bridged[i] and bridged[i - 1] and bridged[i + 1]:
            bridged[i] = True

    boundaries = _segment_s_boundaries(
        planned_samples=planned_samples,
        segment_samples=segment_samples,
        waypoints=waypoints,
    )

    interactions: List[Dict[str, Any]] = []
    idx = 0
    while idx < n:
        if not bridged[idx]:
            idx += 1
            continue
        start = idx
        while idx < n and bridged[idx]:
            idx += 1
        end = idx - 1  # inclusive

        if (end - start + 1) < max(1, int(min_samples)):
            continue

        win_s = s_arr[start : end + 1]
        win_f = f_arr[start : end + 1]
        win_tau = tau_arr[start : end + 1]
        win_arm = arm_arr[start : end + 1]

        s_start_val = round(float(win_s[0]), 4)
        s_end_val = round(float(win_s[-1]), 4)
        s_mid = 0.5 * (float(win_s[0]) + float(win_s[-1]))

        seg_idx = _resolve_segment_index(
            s_mid, boundaries, default_segment_index=default_segment_index
        )

        # Use plateau (samples >= 70% of window peak |F| or all above threshold)
        peak_abs_f = float(np.max(np.abs(win_f)))
        plateau_mask = np.abs(win_f) >= max(float(force_threshold_n), 0.7 * peak_abs_f)
        if not np.any(plateau_mask):
            plateau_mask = np.ones_like(win_f, dtype=bool)

        f_plateau = win_f[plateau_mask]
        tau_plateau = win_tau[plateau_mask]
        arm_plateau = win_arm[plateau_mask]

        mean_f = float(np.mean(f_plateau))
        # Uncertainty from empirical spread (1.96 * std across window, floored at 0.05 N)
        std_f = float(np.std(win_f, ddof=1)) if len(win_f) > 1 else 0.0
        unc_f = max(0.05, round(max(std_f, 0.1 * abs(mean_f)), 4))
        mean_tau = float(np.mean(tau_plateau))
        mean_arm = float(
            mean_tau / max(abs(mean_f), MOMENT_ARM_FORCE_FLOOR_N)
            if abs(mean_f) >= MOMENT_ARM_FORCE_FLOOR_N
            else np.mean(arm_plateau)
        )

        interactions.append({
            "segment_index": int(seg_idx),
            "s_start_m": s_start_val,
            "s_end_m": s_end_val,
            "force_n": round(mean_f, 4),
            "force_uncertainty_n": round(unc_f, 4),
            "moment_arm_m": round(mean_arm, 4),
        })

    return interactions


def bake_interaction_forces(
    mission_doc: Dict[str, Any],
    interactions: Sequence[Dict[str, Any]],
    replace: bool = True,
) -> Dict[str, Any]:
    """Write detected empirical ``interaction_forces`` into a mission JSON dict."""
    if not isinstance(mission_doc, dict):
        raise TypeError("mission_doc must be a dict")
    canonical = [
        {
            "segment_index": int(item["segment_index"]),
            "s_start_m": float(item["s_start_m"]),
            "s_end_m": float(item["s_end_m"]),
            "force_n": float(item["force_n"]),
            "force_uncertainty_n": float(item["force_uncertainty_n"]),
            "moment_arm_m": float(item["moment_arm_m"]),
        }
        for item in interactions
    ]
    if replace or "interaction_forces" not in mission_doc:
        mission_doc["interaction_forces"] = canonical
    else:
        existing = list(mission_doc.get("interaction_forces") or [])
        existing.extend(canonical)
        mission_doc["interaction_forces"] = existing
    return mission_doc


class DisturbanceObserver:
    """In-Situ Disturbance Observer (DOB) for differential-drive robots."""

    def __init__(
        self,
        config: Optional[Union[RobotConfig, Dict[str, Any]]] = None,
        cutoff_hz: float = DEFAULT_CUTOFF_HZ,
        force_threshold_n: float = DEFAULT_FORCE_THRESHOLD_N,
        linear_drag_n_s_m: float = 0.0,
        angular_drag_nm_s_rad: float = 0.0,
        wheel_radius_l_m: Optional[float] = None,
        wheel_radius_r_m: Optional[float] = None,
    ) -> None:
        if isinstance(config, RobotConfig):
            self.config = config
        elif isinstance(config, dict):
            self.config = RobotConfig(config)
        else:
            self.config = RobotConfig({})

        self.cutoff_hz = float(cutoff_hz)
        self.force_threshold_n = float(force_threshold_n)
        self.linear_drag_n_s_m = float(linear_drag_n_s_m)
        self.angular_drag_nm_s_rad = float(angular_drag_nm_s_rad)
        self.wheel_radius_l_m = float(
            wheel_radius_l_m if wheel_radius_l_m is not None else self.config.wheel_radius
        )
        self.wheel_radius_r_m = float(
            wheel_radius_r_m if wheel_radius_r_m is not None else self.config.wheel_radius
        )

    def observe(
        self,
        telemetry_source: Union[str, Path, Sequence[Any], Dict[str, Any]],
        planned_samples: Optional[Sequence[Dict[str, Any]]] = None,
        segment_samples: Optional[Sequence[int]] = None,
        waypoints: Optional[Sequence[Dict[str, Any]]] = None,
        default_segment_index: int = 0,
    ) -> DisturbanceObservation:
        """Run the disturbance observer on 50 Hz telemetry logs."""
        data = ingest_telemetry(telemetry_source)
        t_s = data["t_s"]
        s_m = data["s_m"]
        v_L = data["v_L"]
        v_R = data["v_R"]
        duty_L = data["duty_L"]
        duty_R = data["duty_R"]
        v_meas = data["v_meas"]
        omega_meas = data["omega_meas"]

        v_dot_meas, omega_dot_meas = estimate_accelerations(
            t_s, v_meas, omega_meas, cutoff_hz=self.cutoff_hz
        )

        f_l, f_r = compute_motor_tractive_forces(
            v_L=v_L,
            v_R=v_R,
            duty_L=duty_L,
            duty_R=duty_R,
            t_stall_nm=self.config.t_max_nm,
            omega_no_load_rad_s=self.config.v_max_rad_s,
            wheel_radius_l_m=self.wheel_radius_l_m,
            wheel_radius_r_m=self.wheel_radius_r_m,
            gearing=self.config.gearing,
        )
        f_drag, tau_drag = compute_drivetrain_drag(
            v_meas=v_meas,
            omega_meas=omega_meas,
            config=self.config,
            linear_drag_n_s_m=self.linear_drag_n_s_m,
            angular_drag_nm_s_rad=self.angular_drag_nm_s_rad,
        )

        mass = float(self.config.mass)
        inertia = float(self.config.inertia)
        track_width = float(self.config.track_width)

        # F_hat_ext(t) = (F_L + F_R) - m * v_dot_meas - F_drag(v_meas)
        f_hat_ext = (f_l + f_r) - mass * v_dot_meas - f_drag

        # tau_hat_ext(t) = (W/2) * (F_R - F_L) - tau_drag(Omega_meas) - I_z * Omega_dot_meas
        tau_hat_ext = (
            0.5 * track_width * (f_r - f_l)
            - tau_drag
            - inertia * omega_dot_meas
        )

        # d_hat_arm(t) = tau_hat_ext / max(|F_hat_ext|, 0.5 N)
        denom = np.maximum(np.abs(f_hat_ext), MOMENT_ARM_FORCE_FLOOR_N)
        d_hat_arm = tau_hat_ext / denom

        interactions = detect_interaction_segments(
            s_m=s_m,
            f_hat_ext_n=f_hat_ext,
            tau_hat_ext_nm=tau_hat_ext,
            d_hat_arm_m=d_hat_arm,
            force_threshold_n=self.force_threshold_n,
            planned_samples=planned_samples,
            segment_samples=segment_samples,
            waypoints=waypoints,
            default_segment_index=default_segment_index,
        )
        cards = [format_interaction_card(item) for item in interactions]

        return DisturbanceObservation(
            t_s=t_s,
            s_m=s_m,
            v_meas_m_s=v_meas,
            omega_meas_rad_s=omega_meas,
            v_dot_meas_m_s2=v_dot_meas,
            omega_dot_meas_rad_s2=omega_dot_meas,
            f_left_n=f_l,
            f_right_n=f_r,
            f_drag_n=f_drag,
            tau_drag_nm=tau_drag,
            f_hat_ext_n=f_hat_ext,
            tau_hat_ext_nm=tau_hat_ext,
            d_hat_arm_m=d_hat_arm,
            pose_x_m=data["pose_x"],
            pose_y_m=data["pose_y"],
            heading_rad=data["heading"],
            interaction_forces=interactions,
            cards=cards,
        )


# ---------------------------------------------------------------------------
# Plan vs. Reality Comparison Helper
# ---------------------------------------------------------------------------

def _extract_planned_samples_and_envelope(
    planned: Union[str, Path, Dict[str, Any], Sequence[Dict[str, Any]]],
    envelope: Optional[Sequence[Dict[str, Any]]] = None,
) -> Tuple[List[Dict[str, Any]], Optional[List[Dict[str, Any]]], Dict[str, Any]]:
    """Unpack planned samples, optional reachability envelope, and config."""
    doc: Optional[Dict[str, Any]] = None
    if isinstance(planned, (str, Path)):
        with open(planned, "r", encoding="utf-8") as handle:
            doc = json.load(handle)
    elif isinstance(planned, dict):
        doc = planned

    if doc is not None:
        traj = doc.get("trajectory") if isinstance(doc.get("trajectory"), dict) else doc
        samples = list(traj.get("samples") or [])
        config = dict(traj.get("config") or doc.get("config") or doc.get("robot") or {})
        if envelope is None:
            val_rec = doc.get("validation") or {}
            reach = val_rec.get("reachability") or doc.get("reachability") or {}
            if isinstance(reach, dict) and isinstance(reach.get("envelope"), list):
                envelope = reach["envelope"]
    else:
        samples = list(planned)
        config = {}

    if not samples:
        raise ValueError("planned trajectory contains no samples")

    if envelope is None:
        sample_envs = [s.get("reachability_envelope") for s in samples]
        if any(isinstance(e, dict) for e in sample_envs):
            envelope = [e if isinstance(e, dict) else {} for e in sample_envs]

    return samples, (list(envelope) if envelope is not None else None), config


def compare_plan_vs_reality(
    planned: Union[str, Path, Dict[str, Any], Sequence[Dict[str, Any]]],
    telemetry_source: Union[str, Path, Sequence[Any], Dict[str, Any]],
    envelope: Optional[Sequence[Dict[str, Any]]] = None,
    track_width_m: Optional[float] = None,
) -> Dict[str, Any]:
    """Compare a planned trajectory against 50 Hz execution telemetry.

    Computes:
      - ``terminal_tracking_error_m`` (and ``terminal_position_error_m``)
      - ``terminal_heading_error_rad`` / ``terminal_heading_error_deg``
      - ``peak_wheel_speed_error_m_s`` (plus per-wheel left/right peaks)
      - ``inside_reachability_tube`` (and ``tube_enclosed``, ``enclosure_fraction``,
        ``out_of_tube_samples``, ``max_tube_excursion_m``)
    """
    samples, resolved_env, cfg_dict = _extract_planned_samples_and_envelope(
        planned, envelope=envelope
    )
    telem = ingest_telemetry(telemetry_source)

    b_track = float(
        track_width_m
        if track_width_m is not None
        else cfg_dict.get("track_width", RobotConfig.DEFAULT_TRACK_WIDTH)
    )

    t_plan = np.array([float(s["t"]) for s in samples], dtype=float)
    x_plan = np.array([float(s["x"]) for s in samples], dtype=float)
    y_plan = np.array([float(s["y"]) for s in samples], dtype=float)
    h_plan = np.unwrap(np.array([float(s.get("heading", s.get("theta", 0.0))) for s in samples], dtype=float))

    vl_plan = np.empty(len(samples), dtype=float)
    vr_plan = np.empty(len(samples), dtype=float)
    for i, s in enumerate(samples):
        if "vl" in s and "vr" in s:
            vl_plan[i] = float(s["vl"])
            vr_plan[i] = float(s["vr"])
        elif "v_L" in s and "v_R" in s:
            vl_plan[i] = float(s["v_L"])
            vr_plan[i] = float(s["v_R"])
        else:
            v_val = float(s.get("v", 0.0))
            w_val = float(s.get("omega", 0.0))
            vl_i, vr_i = diff_drive_ik(v_val, w_val, b_track)
            vl_plan[i] = float(vl_i)
            vr_plan[i] = float(vr_i)

    t_meas = telem["t_s"]
    x_meas = telem["pose_x"]
    y_meas = telem["pose_y"]
    h_meas = telem["heading"]
    vl_meas = telem["v_L"]
    vr_meas = telem["v_R"]

    t_query = np.clip(t_meas, t_plan[0], t_plan[-1])
    x_ref = np.interp(t_query, t_plan, x_plan)
    y_ref = np.interp(t_query, t_plan, y_plan)
    h_ref = np.interp(t_query, t_plan, h_plan)
    vl_ref = np.interp(t_query, t_plan, vl_plan)
    vr_ref = np.interp(t_query, t_plan, vr_plan)

    pos_err = np.hypot(x_meas - x_ref, y_meas - y_ref)
    head_err = np.array(
        [float(wrap_angle(float(hm - hr))) for hm, hr in zip(h_meas, h_ref)],
        dtype=float,
    )

    terminal_pos_err = float(
        math.hypot(float(x_meas[-1]) - float(x_plan[-1]), float(y_meas[-1]) - float(y_plan[-1]))
    )
    terminal_head_err = float(wrap_angle(float(h_meas[-1]) - float(h_plan[-1])))

    err_vl = np.abs(vl_meas - vl_ref)
    err_vr = np.abs(vr_meas - vr_ref)
    peak_vl_err = float(np.max(err_vl))
    peak_vr_err = float(np.max(err_vr))
    peak_wheel_err = max(peak_vl_err, peak_vr_err)
    rms_wheel_err = float(np.sqrt(0.5 * (np.mean(err_vl ** 2) + np.mean(err_vr ** 2))))

    inside_tube: Optional[bool] = None
    terminal_inside_tube: Optional[bool] = None
    enclosure_fraction: Optional[float] = None
    out_of_tube_samples = 0
    max_excursion_m = 0.0

    if resolved_env is not None and len(resolved_env) == len(samples):
        valid_env_mask = [
            isinstance(e, dict)
            and not e.get("unknown", False)
            and all(k in e for k in ("x_min", "x_max", "y_min", "y_max"))
            for e in resolved_env
        ]
        if all(valid_env_mask):
            x_min_plan = np.array([float(e["x_min"]) for e in resolved_env], dtype=float)
            x_max_plan = np.array([float(e["x_max"]) for e in resolved_env], dtype=float)
            y_min_plan = np.array([float(e["y_min"]) for e in resolved_env], dtype=float)
            y_max_plan = np.array([float(e["y_max"]) for e in resolved_env], dtype=float)

            x_min_ref = np.interp(t_query, t_plan, x_min_plan)
            x_max_ref = np.interp(t_query, t_plan, x_max_plan)
            y_min_ref = np.interp(t_query, t_plan, y_min_plan)
            y_max_ref = np.interp(t_query, t_plan, y_max_plan)

            dx_out = np.maximum(0.0, np.maximum(x_min_ref - x_meas, x_meas - x_max_ref))
            dy_out = np.maximum(0.0, np.maximum(y_min_ref - y_meas, y_meas - y_max_ref))
            excursion = np.hypot(dx_out, dy_out)

            sample_inside = (dx_out <= 1e-9) & (dy_out <= 1e-9)
            out_of_tube_samples = int(np.sum(~sample_inside))
            inside_tube = bool(out_of_tube_samples == 0)
            enclosure_fraction = float(np.mean(sample_inside))
            max_excursion_m = float(np.max(excursion))

            term_dx = max(
                0.0,
                float(x_min_plan[-1]) - float(x_meas[-1]),
                float(x_meas[-1]) - float(x_max_plan[-1]),
            )
            term_dy = max(
                0.0,
                float(y_min_plan[-1]) - float(y_meas[-1]),
                float(y_meas[-1]) - float(y_max_plan[-1]),
            )
            terminal_inside_tube = bool(term_dx <= 1e-9 and term_dy <= 1e-9)

    return {
        "terminal_tracking_error_m": terminal_pos_err,
        "terminal_position_error_m": terminal_pos_err,
        "terminal_heading_error_rad": terminal_head_err,
        "terminal_heading_error_deg": math.degrees(terminal_head_err),
        "max_position_error_m": float(np.max(pos_err)),
        "rms_position_error_m": float(np.sqrt(np.mean(pos_err ** 2))),
        "max_heading_error_rad": float(np.max(np.abs(head_err))),
        "max_heading_error_deg": math.degrees(float(np.max(np.abs(head_err)))),
        "peak_wheel_speed_error_m_s": peak_wheel_err,
        "peak_left_wheel_speed_error_m_s": peak_vl_err,
        "peak_right_wheel_speed_error_m_s": peak_vr_err,
        "rms_wheel_speed_error_m_s": rms_wheel_err,
        "inside_reachability_tube": inside_tube,
        "tube_enclosed": inside_tube,
        "terminal_inside_tube": terminal_inside_tube,
        "enclosure_fraction": enclosure_fraction,
        "out_of_tube_samples": out_of_tube_samples,
        "max_tube_excursion_m": max_excursion_m,
    }


__all__ = [
    "DEFAULT_CUTOFF_HZ",
    "DEFAULT_FORCE_THRESHOLD_N",
    "DEFAULT_FS_HZ",
    "MOMENT_ARM_FORCE_FLOOR_N",
    "DisturbanceObservation",
    "DisturbanceObserver",
    "bake_interaction_forces",
    "butterworth_2nd_order_coeffs",
    "compare_plan_vs_reality",
    "compute_drivetrain_drag",
    "compute_motor_tractive_forces",
    "detect_interaction_segments",
    "estimate_accelerations",
    "format_interaction_card",
    "infer_sampling_rate_hz",
    "ingest_telemetry",
    "zero_phase_butterworth_lpf",
]
