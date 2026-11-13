"""
Pybricks v4.1.1 DriveBase 1D Motion Profile Synthesizer & Dual-1D PID Model.

Emulates the motion profile generator and decoupled 1D control architecture of
Pybricks MicroPython ``DriveBase`` (firmware v4.1.1):

1. **1D Trapezoidal / Triangular Motion Profile Synthesizer**:
   - Discretizes sequential ``straight(distance_mm)``, ``turn(angle_deg)``, and
     ``curve(radius_mm, angle_deg)`` / ``arc(radius_mm, angle_deg)`` commands into
     50 Hz (``dt = 20 ms``) samples.
   - Inserts configurable settling pauses (``settle_time_s``, typically 50-100 ms)
     between stop-and-spin primitives.
   - Emits standard OVERBOARD ``samples`` dicts with keys
     ``[t, x, y, heading, theta, v, omega, vl, vr, v_L, v_R, al, ar, fl, fr]``
     plus segment boundary metadata (``transit`` vs ``action`` stroke) and
     stop-and-spin time waste diagnostics.

2. **Decoupled Dual-1D PID Closed-Loop Step & Immrax Reachability**:
   - Models Pybricks' independent ``distance_control`` (linear travel ``s``) and
     ``heading_control`` (yaw angle ``theta``) PID loops.
   - Preserves the structural control-theoretic property of standard DriveBase
     scripts: zero cross-track error feedback (``d(omega_cmd)/d(e_y) == 0``),
     so lateral displacements accumulate monotonically in the reachability tube.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from overboard.models.drivetrain_physics import (
    CG_HEIGHT_M,
    diff_drive_fk,
    diff_drive_ik,
    diff_drive_wheel_forces,
    traction_limits,
    wheel_normal_forces,
)
from overboard.models.robot_model import RobotConfig
from overboard.verification.validator import (
    DEFAULT_JERK_MAX_M_S3,
    DEFAULT_JERK_TARGET_M_S3,
    DEFAULT_SCORING_PROFILE,
    INTEGRATION_GATE_M,
    SCORE_VERSION,
    SCORING_PROFILES,
    TRACKING_GATE_M,
    compute_metrics,
    duration_score,
    forward_integrate,
    jerk_score,
    ratio_score,
    spread_score,
    validate_samples,
    weighted_score,
)


DEFAULT_DT_S: float = 0.020
DEFAULT_SETTLE_TIME_S: float = 0.080

# Pybricks v4.1.1 typical defaults for 56 mm FLL drive wheels.
DEFAULT_STRAIGHT_SPEED_MM_S: float = 200.0
DEFAULT_STRAIGHT_ACCEL_MM_S2: float = 750.0
DEFAULT_TURN_RATE_DEG_S: float = 150.0
DEFAULT_TURN_ACCEL_DEG_S2: float = 600.0


@dataclass(frozen=True)
class PybricksPIDGains:
    """Decoupled 1D PID controller gains for Pybricks DriveBase (in SI units).

    ``distance_control`` regulates longitudinal encoder travel ``s`` (m) to
    command linear speed ``v_cmd`` (m/s).
    ``heading_control`` regulates measured heading ``theta`` (rad) to command
    angular velocity ``omega_cmd`` (rad/s).

    Crucially, neither controller reads lateral cross-track error ``e_y``:
    ``d(omega_cmd) / d(e_y) == 0``.
    """

    kp_s: float = 6.0
    ki_s: float = 0.8
    kd_s: float = 0.4
    kp_theta: float = 7.5
    ki_theta: float = 1.0
    kd_theta: float = 0.5
    actuator_tau_s: float = 0.025


def _unpack_accel_pair(value: Any, default_val: float) -> Tuple[float, float]:
    """Normalize a Pybricks acceleration setting (scalar or (accel, decel) tuple)."""
    if isinstance(value, (list, tuple)) and len(value) >= 2:
        a = max(abs(float(value[0])), 1e-6)
        d = max(abs(float(value[1])), 1e-6)
        return a, d
    if value is None:
        val = max(abs(float(default_val)), 1e-6)
        return val, val
    val = max(abs(float(value)), 1e-6)
    return val, val


def compute_1d_trapezoid_profile(
    distance: float,
    v_max: float,
    accel: float,
    decel: Optional[float] = None,
) -> Dict[str, Any]:
    """Compute an exact rest-to-rest 1D trapezoidal or triangular profile.

    Works for both linear travel (m, m/s, m/s^2) and angular travel
    (rad, rad/s, rad/s^2).

    Args:
        distance: Signed 1D displacement (m or rad).
        v_max: Maximum speed magnitude (> 0).
        accel: Ramp-up acceleration magnitude (> 0).
        decel: Ramp-down deceleration magnitude (> 0). Defaults to ``accel``.

    Returns:
        Dictionary of profile timing and phase distances.
    """
    dist = float(distance)
    abs_d = abs(dist)
    sign = 1.0 if dist >= 0.0 else -1.0
    v_lim = max(abs(float(v_max)), 1e-6)
    a_up = max(abs(float(accel)), 1e-6)
    a_dn = max(abs(float(decel if decel is not None else accel)), 1e-6)

    if abs_d <= 1e-12:
        return {
            "distance": 0.0,
            "abs_distance": 0.0,
            "sign": 1.0,
            "v_max": v_lim,
            "v_peak": 0.0,
            "accel": a_up,
            "decel": a_dn,
            "t_accel": 0.0,
            "t_cruise": 0.0,
            "t_decel": 0.0,
            "total_time_s": 0.0,
            "d_accel": 0.0,
            "d_cruise": 0.0,
            "d_decel": 0.0,
            "is_triangular": True,
        }

    d_accel_full = (v_lim * v_lim) / (2.0 * a_up)
    d_decel_full = (v_lim * v_lim) / (2.0 * a_dn)

    if d_accel_full + d_decel_full <= abs_d + 1e-12:
        v_peak = v_lim
        t_accel = v_peak / a_up
        t_decel = v_peak / a_dn
        d_accel = d_accel_full
        d_decel = d_decel_full
        d_cruise = max(0.0, abs_d - d_accel - d_decel)
        t_cruise = d_cruise / v_peak
        is_triangular = False
    else:
        v_peak = math.sqrt((2.0 * abs_d * a_up * a_dn) / (a_up + a_dn))
        t_accel = v_peak / a_up
        t_decel = v_peak / a_dn
        d_accel = 0.5 * a_up * t_accel * t_accel
        d_decel = 0.5 * a_dn * t_decel * t_decel
        d_cruise = 0.0
        t_cruise = 0.0
        is_triangular = True

    total_time = t_accel + t_cruise + t_decel
    return {
        "distance": dist,
        "abs_distance": abs_d,
        "sign": sign,
        "v_max": v_lim,
        "v_peak": v_peak,
        "accel": a_up,
        "decel": a_dn,
        "t_accel": t_accel,
        "t_cruise": t_cruise,
        "t_decel": t_decel,
        "total_time_s": total_time,
        "d_accel": d_accel,
        "d_cruise": d_cruise,
        "d_decel": d_decel,
        "is_triangular": is_triangular,
    }


def eval_1d_trapezoid(profile: Dict[str, Any], t: float) -> Tuple[float, float, float]:
    """Evaluate signed ``(position, velocity, acceleration)`` at time ``t``."""
    total_t = float(profile["total_time_s"])
    if total_t <= 0.0 or t <= 0.0:
        return 0.0, 0.0, 0.0
    if t >= total_t:
        return float(profile["distance"]), 0.0, 0.0

    sign = float(profile["sign"])
    a_up = float(profile["accel"])
    a_dn = float(profile["decel"])
    v_peak = float(profile["v_peak"])
    t_acc = float(profile["t_accel"])
    t_cru = float(profile["t_cruise"])
    d_acc = float(profile["d_accel"])
    d_cru = float(profile["d_cruise"])

    if t < t_acc:
        pos = 0.5 * a_up * t * t
        vel = a_up * t
        acc = a_up
    elif t < t_acc + t_cru:
        tau = t - t_acc
        pos = d_acc + v_peak * tau
        vel = v_peak
        acc = 0.0
    else:
        tau = t - (t_acc + t_cru)
        pos = d_acc + d_cru + v_peak * tau - 0.5 * a_dn * tau * tau
        vel = max(0.0, v_peak - a_dn * tau)
        acc = -a_dn

    return sign * pos, sign * vel, sign * acc


def _discretize_1d_profile_ticks(
    profile: Dict[str, Any],
    dt: float = DEFAULT_DT_S,
) -> Tuple[List[float], List[float]]:
    """Discretize a 1D rest-to-rest profile onto 50 Hz ticks ``(dts, velocities)``.

    Returns ``(tick_dts, sample_velocities)`` where ``len(sample_velocities) == len(tick_dts) + 1``,
    starting and ending at 0.0, with the trapezoidal integral of ``sample_velocities``
    normalized to equal ``profile["distance"]`` exactly so discrete integration has
    zero endpoint drift.
    """
    dt = max(float(dt), 1e-4)
    total_t = float(profile["total_time_s"])
    target_dist = float(profile["distance"])
    if total_t <= 1e-9 or abs(target_dist) <= 1e-12:
        return [], [0.0]

    # Build monotone time points at spacing dt, snapping the tail if within 10% of dt
    n_full = int(math.floor(total_t / dt))
    rem = total_t - n_full * dt
    if n_full == 0:
        times = [0.0, max(total_t, 1e-3)]
    elif rem > 0.15 * dt:
        times = [k * dt for k in range(n_full + 1)] + [total_t]
    else:
        times = [k * dt for k in range(n_full)] + [total_t]

    # Ensure we have at least 2 intervals for a non-zero rest-to-rest move so
    # v(0)=0, v(mid)!=0, v(end)=0 has a non-zero interior velocity sample.
    if len(times) < 3:
        mid_t = 0.5 * times[-1]
        times = [0.0, mid_t, times[-1]]

    vels = [eval_1d_trapezoid(profile, t)[1] for t in times]
    vels[0] = 0.0
    vels[-1] = 0.0

    dts = [times[i + 1] - times[i] for i in range(len(times) - 1)]
    trap_dist = sum(0.5 * (vels[i] + vels[i + 1]) * dts[i] for i in range(len(dts)))
    if abs(trap_dist) > 1e-12:
        scale = target_dist / trap_dist
        vels = [v * scale for v in vels]

    return dts, vels


def _integrate_pose_step(
    x: float,
    y: float,
    heading: float,
    v0: float,
    v1: float,
    w0: float,
    w1: float,
    dt: float,
    substeps: int = 8,
) -> Tuple[float, float, float]:
    """Integrate (x, y, heading) over one tick with linear v(t) and omega(t) via RK4."""
    if dt <= 0.0:
        return x, y, heading
    h = dt / float(substeps)
    cur_x, cur_y, cur_th = float(x), float(y), float(heading)
    for step in range(substeps):
        f0 = step / float(substeps)
        f_mid = (step + 0.5) / float(substeps)
        f1 = (step + 1.0) / float(substeps)

        va = v0 + (v1 - v0) * f0
        wa = w0 + (w1 - w0) * f0
        vm = v0 + (v1 - v0) * f_mid
        wm = w0 + (w1 - w0) * f_mid
        vb = v0 + (v1 - v0) * f1
        wb = w0 + (w1 - w0) * f1

        k1x = va * math.cos(cur_th)
        k1y = va * math.sin(cur_th)
        k1t = wa

        th2 = cur_th + 0.5 * h * k1t
        k2x = vm * math.cos(th2)
        k2y = vm * math.sin(th2)
        k2t = wm

        th3 = cur_th + 0.5 * h * k2t
        k3x = vm * math.cos(th3)
        k3y = vm * math.sin(th3)
        k3t = wm

        th4 = cur_th + h * k3t
        k4x = vb * math.cos(th4)
        k4y = vb * math.sin(th4)
        k4t = wb

        cur_x += (h / 6.0) * (k1x + 2.0 * k2x + 2.0 * k3x + k4x)
        cur_y += (h / 6.0) * (k1y + 2.0 * k2y + 2.0 * k3y + k4y)
        cur_th += (h / 6.0) * (k1t + 2.0 * k2t + 2.0 * k3t + k4t)

    return cur_x, cur_y, cur_th


def synthesize_pybricks_trajectory(
    source_or_commands: Any,
    robot_config: Optional[Union[RobotConfig, Dict[str, Any]]] = None,
    start_pose: Optional[Tuple[float, float, float]] = None,
    dt: float = DEFAULT_DT_S,
    settle_time_s: float = DEFAULT_SETTLE_TIME_S,
) -> Dict[str, Any]:
    """Synthesize a 50 Hz OVERBOARD trajectory and waste audit from a Pybricks script or tape.

    Args:
        source_or_commands: A ``PybricksScriptImportResult``, a dict from
            ``record_pybricks_script``, a list of ``RecordedCommand``/dicts, or a
            raw Python script string.
        robot_config: ``RobotConfig`` or config dict. If omitted, uses default
            ``RobotConfig`` updated with any ``wheel_diameter`` / ``axle_track``
            discovered in the script.
        start_pose: Optional ``(x0_m, y0_m, theta0_rad)`` override.
        dt: Sample interval in seconds (default 0.020 s = 50 Hz).
        settle_time_s: Settling pause inserted after each stopping move (default 0.080 s).

    Returns:
        Dictionary containing:
          - ``samples``: list of standard OVERBOARD sample dicts
          - ``waypoints``: list of ``(x, y, heading)`` tuples at command boundaries
          - ``segments``: per-command timing, distance, angle, and stroke metadata
          - ``waste_metrics``: stop-and-spin time waste breakdown
          - ``start_pose``: ``(x0, y0, theta0)``
          - ``robot_config``: ``RobotConfig`` instance used
    """
    dt = max(float(dt), 1e-4)
    settle_time_s = max(float(settle_time_s), 0.0)

    import_meta: Optional[Any] = None
    if isinstance(source_or_commands, str):
        from overboard.importers.pybricks_script import record_pybricks_script
        import_meta = record_pybricks_script(source_or_commands, start_pose=start_pose)
        raw_commands = [c.as_dict() for c in import_meta.commands]
        if start_pose is None:
            start_pose = import_meta.start_pose
    elif hasattr(source_or_commands, "commands"):
        import_meta = source_or_commands
        raw_commands = [
            c.as_dict() if hasattr(c, "as_dict") else dict(c)
            for c in source_or_commands.commands
        ]
        if start_pose is None and hasattr(source_or_commands, "start_pose"):
            start_pose = tuple(source_or_commands.start_pose)
    elif isinstance(source_or_commands, dict) and "commands" in source_or_commands:
        import_meta = source_or_commands
        raw_commands = [
            c.as_dict() if hasattr(c, "as_dict") else dict(c)
            for c in source_or_commands["commands"]
        ]
        if start_pose is None and "start_pose" in source_or_commands:
            sp = source_or_commands["start_pose"]
            start_pose = (float(sp[0]), float(sp[1]), float(sp[2]))
    elif isinstance(source_or_commands, Sequence):
        raw_commands = [
            c.as_dict() if hasattr(c, "as_dict") else dict(c)
            for c in source_or_commands
        ]
    else:
        raise TypeError(f"Unsupported command input type: {type(source_or_commands)!r}")

    if start_pose is None:
        start_pose = (0.20, 0.20, 0.0)
    x0, y0, theta0 = float(start_pose[0]), float(start_pose[1]), float(start_pose[2])

    if isinstance(robot_config, RobotConfig):
        rc = robot_config
    elif isinstance(robot_config, dict):
        rc = RobotConfig(robot_config)
    else:
        cfg_init: Dict[str, Any] = {}
        wheel_d_mm = getattr(import_meta, "wheel_diameter_mm", None) if import_meta else None
        axle_mm = getattr(import_meta, "axle_track_mm", None) if import_meta else None
        if isinstance(import_meta, dict):
            wheel_d_mm = import_meta.get("wheel_diameter_mm", wheel_d_mm)
            axle_mm = import_meta.get("axle_track_mm", axle_mm)
        if wheel_d_mm is not None and float(wheel_d_mm) > 0:
            cfg_init["wheel_radius"] = float(wheel_d_mm) / 2000.0
        if axle_mm is not None and float(axle_mm) > 0:
            cfg_init["track_width"] = float(axle_mm) / 1000.0
        rc = RobotConfig(cfg_init)

    track_width = float(rc.track_width)

    # Active settings state (if commands list raw primitives without pre-attached settings)
    cur_settings = {
        "straight_speed_mm_s": DEFAULT_STRAIGHT_SPEED_MM_S,
        "straight_acceleration_mm_s2": (DEFAULT_STRAIGHT_ACCEL_MM_S2, DEFAULT_STRAIGHT_ACCEL_MM_S2),
        "turn_rate_deg_s": DEFAULT_TURN_RATE_DEG_S,
        "turn_acceleration_deg_s2": (DEFAULT_TURN_ACCEL_DEG_S2, DEFAULT_TURN_ACCEL_DEG_S2),
        "use_gyro": False,
    }

    # Build node sequence: each node is (t, x, y, heading, v, omega, meta_dict)
    cur_t = 0.0
    cur_x = x0
    cur_y = y0
    cur_th = theta0
    cur_s = 0.0

    nodes: List[Dict[str, Any]] = [
        {
            "t": 0.0,
            "x": cur_x,
            "y": cur_y,
            "heading": cur_th,
            "s_ref": 0.0,
            "v": 0.0,
            "omega": 0.0,
            "command_index": 0,
            "command_type": "start",
            "stroke_role": "transit",
            "boundary_reason": None,
            "is_speed_split": False,
        }
    ]
    waypoints: List[Tuple[float, float, Optional[float]]] = [(cur_x, cur_y, cur_th)]
    segments: List[Dict[str, Any]] = []

    spin_time_s = 0.0
    settle_total_s = 0.0
    wait_total_s = 0.0
    transit_time_s = 0.0
    action_time_s = 0.0
    ramp_time_s = 0.0
    cruise_time_s = 0.0
    num_stops = 0
    num_turns = 0
    num_straights = 0
    num_curves = 0
    num_action_strokes = 0
    num_transit_moves = 0

    motion_cmds = []
    for cmd in raw_commands:
        ctype = str(cmd.get("command") or cmd.get("type") or "").lower()
        cargs = cmd.get("args") or cmd
        if ctype == "settings":
            if cargs.get("straight_speed") is not None:
                cur_settings["straight_speed_mm_s"] = abs(float(cargs["straight_speed"]))
            if cargs.get("straight_acceleration") is not None:
                cur_settings["straight_acceleration_mm_s2"] = _unpack_accel_pair(
                    cargs["straight_acceleration"], DEFAULT_STRAIGHT_ACCEL_MM_S2
                )
            if cargs.get("turn_rate") is not None:
                cur_settings["turn_rate_deg_s"] = abs(float(cargs["turn_rate"]))
            if cargs.get("turn_acceleration") is not None:
                cur_settings["turn_acceleration_deg_s2"] = _unpack_accel_pair(
                    cargs["turn_acceleration"], DEFAULT_TURN_ACCEL_DEG_S2
                )
            continue
        if ctype == "use_gyro":
            cur_settings["use_gyro"] = bool(cargs.get("enabled", True))
            continue
        if ctype in ("straight", "turn", "curve", "arc", "wait", "sensor_wait", "motor_action"):
            motion_cmds.append((ctype, cmd, dict(cmd.get("settings") or cur_settings)))

    for m_idx, (ctype, cmd, eff_settings) in enumerate(motion_cmds):
        cargs = cmd.get("args") or cmd
        cmd_idx = int(cmd.get("index", m_idx))
        stroke_role = str(cmd.get("stroke_role") or "transit")
        boundary_reason = cmd.get("boundary_reason")
        is_speed_split = bool(cmd.get("is_speed_split", False))
        then_mode = str(cmd.get("then") or "HOLD").upper()
        lineno = cmd.get("lineno")

        v_straight = max(abs(float(eff_settings.get("straight_speed_mm_s", DEFAULT_STRAIGHT_SPEED_MM_S))) / 1000.0, 1e-4)
        a_str_up_mm, a_str_dn_mm = _unpack_accel_pair(
            eff_settings.get("straight_acceleration_mm_s2", DEFAULT_STRAIGHT_ACCEL_MM_S2),
            DEFAULT_STRAIGHT_ACCEL_MM_S2,
        )
        a_straight_up = a_str_up_mm / 1000.0
        a_straight_dn = a_str_dn_mm / 1000.0

        w_turn = max(math.radians(abs(float(eff_settings.get("turn_rate_deg_s", DEFAULT_TURN_RATE_DEG_S)))), 1e-4)
        a_trn_up_deg, a_trn_dn_deg = _unpack_accel_pair(
            eff_settings.get("turn_acceleration_deg_s2", DEFAULT_TURN_ACCEL_DEG_S2),
            DEFAULT_TURN_ACCEL_DEG_S2,
        )
        alpha_turn_up = math.radians(a_trn_up_deg)
        alpha_turn_dn = math.radians(a_trn_dn_deg)

        start_sample_idx = len(nodes) - 1
        t_seg_start = cur_t

        if ctype == "straight":
            dist_mm = float(cargs.get("distance_mm", cargs.get("distance", 0.0)))
            dist_m = dist_mm / 1000.0
            prof = compute_1d_trapezoid_profile(dist_m, v_straight, a_straight_up, a_straight_dn)
            dts, vels = _discretize_1d_profile_ticks(prof, dt=dt)
            omegas = [0.0 for _ in vels]
            num_straights += 1
            move_dur = sum(dts)
            ramp_time_s += float(prof["t_accel"] + prof["t_decel"])
            cruise_time_s += float(prof["t_cruise"])
            if stroke_role == "action":
                action_time_s += move_dur
                num_action_strokes += 1
            else:
                transit_time_s += move_dur
                num_transit_moves += 1

        elif ctype == "turn":
            angle_deg = float(cargs.get("angle_deg", cargs.get("angle", 0.0)))
            # Pybricks positive turn angle is clockwise; OVERBOARD heading is CCW-positive.
            dtheta_rad = -math.radians(angle_deg)
            prof = compute_1d_trapezoid_profile(dtheta_rad, w_turn, alpha_turn_up, alpha_turn_dn)
            dts, omegas = _discretize_1d_profile_ticks(prof, dt=dt)
            vels = [0.0 for _ in omegas]
            num_turns += 1
            move_dur = sum(dts)
            spin_time_s += move_dur

        elif ctype in ("curve", "arc"):
            radius_mm = float(cargs.get("radius_mm", cargs.get("radius", 0.0)))
            angle_deg = float(cargs.get("angle_deg", cargs.get("angle", 0.0)))
            radius_m = radius_mm / 1000.0
            abs_r = abs(radius_m)
            if abs_r < 1e-6:
                dtheta_rad = -math.radians(angle_deg)
                prof = compute_1d_trapezoid_profile(dtheta_rad, w_turn, alpha_turn_up, alpha_turn_dn)
                dts, omegas = _discretize_1d_profile_ticks(prof, dt=dt)
                vels = [0.0 for _ in omegas]
                num_turns += 1
                move_dur = sum(dts)
                spin_time_s += move_dur
            else:
                # Pybricks curve(radius, angle):
                #   angle > 0 drives forward along the arc, angle < 0 drives backward.
                #   radius > 0 puts the center on the right (kappa = -1/R in CCW frame),
                #   radius < 0 puts the center on the left (kappa = +1/R in CCW frame).
                arc_dist_m = abs_r * math.radians(angle_deg)
                kappa = -1.0 / radius_m
                v_eff = min(v_straight, w_turn * abs_r)
                a_up_eff = min(a_straight_up, alpha_turn_up * abs_r)
                a_dn_eff = min(a_straight_dn, alpha_turn_dn * abs_r)
                prof = compute_1d_trapezoid_profile(arc_dist_m, v_eff, a_up_eff, a_dn_eff)
                dts, vels = _discretize_1d_profile_ticks(prof, dt=dt)
                omegas = [kappa * v for v in vels]
                num_curves += 1
                move_dur = sum(dts)
                ramp_time_s += float(prof["t_accel"] + prof["t_decel"])
                cruise_time_s += float(prof["t_cruise"])
                if stroke_role == "action":
                    action_time_s += move_dur
                    num_action_strokes += 1
                else:
                    transit_time_s += move_dur
                    num_transit_moves += 1

        elif ctype in ("wait", "sensor_wait", "motor_action"):
            wait_ms = float(cargs.get("duration_ms", cargs.get("wait_ms", 60.0)))
            wait_s = max(wait_ms / 1000.0, dt)
            n_ticks = max(1, int(round(wait_s / dt)))
            dts = [wait_s / n_ticks] * n_ticks
            vels = [0.0] * (n_ticks + 1)
            omegas = [0.0] * (n_ticks + 1)
            move_dur = sum(dts)
            wait_total_s += move_dur
            if ctype in ("sensor_wait", "motor_action"):
                stroke_role = "action"
                num_action_strokes += 1
        else:
            continue

        # Update current node's starting velocity to vels[0], omegas[0]
        for k, step_dt in enumerate(dts):
            v0, v1 = vels[k], vels[k + 1]
            w0, w1 = omegas[k], omegas[k + 1]
            cur_x, cur_y, cur_th = _integrate_pose_step(
                cur_x, cur_y, cur_th, v0, v1, w0, w1, step_dt
            )
            cur_s += 0.5 * (v0 + v1) * step_dt
            cur_t += step_dt
            nodes.append(
                {
                    "t": cur_t,
                    "x": cur_x,
                    "y": cur_y,
                    "heading": cur_th,
                    "s_ref": cur_s,
                    "v": v1,
                    "omega": w1,
                    "command_index": cmd_idx,
                    "command_type": ctype,
                    "stroke_role": stroke_role,
                    "boundary_reason": boundary_reason,
                    "is_speed_split": is_speed_split,
                    "lineno": lineno,
                }
            )

        end_move_sample_idx = len(nodes) - 1
        waypoints.append((cur_x, cur_y, cur_th))

        # Insert Pybricks PID target-reached settling pause between stopping moves
        settle_added_s = 0.0
        if then_mode != "NONE" and settle_time_s > 0.0 and ctype in ("straight", "turn", "curve", "arc"):
            num_stops += 1
            n_settle = max(1, int(round(settle_time_s / dt)))
            dt_settle = settle_time_s / float(n_settle)
            for _ in range(n_settle):
                cur_t += dt_settle
                nodes.append(
                    {
                        "t": cur_t,
                        "x": cur_x,
                        "y": cur_y,
                        "heading": cur_th,
                        "s_ref": cur_s,
                        "v": 0.0,
                        "omega": 0.0,
                        "command_index": cmd_idx,
                        "command_type": "settle",
                        "stroke_role": stroke_role,
                        "boundary_reason": boundary_reason,
                        "is_speed_split": is_speed_split,
                        "lineno": lineno,
                    }
                )
            settle_added_s = settle_time_s
            settle_total_s += settle_time_s

        segments.append(
            {
                "segment_index": len(segments),
                "command_index": cmd_idx,
                "command_type": ctype,
                "args": dict(cargs),
                "lineno": lineno,
                "start_sample": start_sample_idx,
                "end_move_sample": end_move_sample_idx,
                "end_sample": len(nodes) - 1,
                "t_start": t_seg_start,
                "t_end": cur_t,
                "move_duration_s": float(cur_t - t_seg_start - settle_added_s),
                "settle_duration_s": float(settle_added_s),
                "duration_s": float(cur_t - t_seg_start),
                "stroke_role": stroke_role,
                "boundary_reason": boundary_reason,
                "is_speed_split": is_speed_split,
                "settings": dict(eff_settings),
            }
        )

    # Ensure at least 2 samples exist even if script had 0 moves
    if len(nodes) == 1:
        nodes.append(
            {
                **nodes[0],
                "t": dt,
            }
        )

    # Populate full OVERBOARD sample dicts: [t, x, y, heading, theta, v, omega, vl, vr, v_L, v_R, al, ar, fl, fr]
    n_samples = len(nodes)
    samples: List[Dict[str, Any]] = []
    for k in range(n_samples):
        nd = nodes[k]
        v_k = float(nd["v"])
        w_k = float(nd["omega"])
        vl_k, vr_k = diff_drive_ik(v_k, w_k, track_width)
        if k < n_samples - 1:
            dt_k = max(float(nodes[k + 1]["t"] - nd["t"]), 1e-6)
            v_next = float(nodes[k + 1]["v"])
            w_next = float(nodes[k + 1]["omega"])
            vl_next, vr_next = diff_drive_ik(v_next, w_next, track_width)
            al_k = (vl_next - vl_k) / dt_k
            ar_k = (vr_next - vr_k) / dt_k
        else:
            al_k = 0.0
            ar_k = 0.0

        fl_k, fr_k = diff_drive_wheel_forces(
            al_k, ar_k, rc.mass, rc.inertia, track_width
        )
        sample_dict: Dict[str, Any] = {
            "t": float(nd["t"]),
            "x": float(nd["x"]),
            "y": float(nd["y"]),
            "heading": float(nd["heading"]),
            "theta": float(nd["heading"]),
            "s_ref": float(nd["s_ref"]),
            "v": float(v_k),
            "omega": float(w_k),
            "vl": float(vl_k),
            "vr": float(vr_k),
            "v_L": float(vl_k),
            "v_R": float(vr_k),
            "al": float(al_k),
            "ar": float(ar_k),
            "fl": float(fl_k),
            "fr": float(fr_k),
            "command_index": int(nd["command_index"]),
            "command_type": str(nd["command_type"]),
            "stroke_role": str(nd["stroke_role"]),
        }
        if nd.get("boundary_reason"):
            sample_dict["boundary_reason"] = str(nd["boundary_reason"])
        if nd.get("is_speed_split"):
            sample_dict["is_speed_split"] = True
        samples.append(sample_dict)

    total_time_s = float(samples[-1]["t"] - samples[0]["t"])
    stop_and_spin_waste_s = float(spin_time_s + settle_total_s + wait_total_s)
    stop_and_spin_waste_pct = (
        100.0 * stop_and_spin_waste_s / total_time_s if total_time_s > 1e-9 else 0.0
    )
    total_waste_with_ramps_s = float(stop_and_spin_waste_s + ramp_time_s)
    total_waste_with_ramps_pct = (
        100.0 * total_waste_with_ramps_s / total_time_s if total_time_s > 1e-9 else 0.0
    )

    waste_metrics = {
        "total_time_s": total_time_s,
        "stop_and_spin_waste_s": stop_and_spin_waste_s,
        "stop_and_spin_waste_pct": stop_and_spin_waste_pct,
        "spin_time_s": float(spin_time_s),
        "settle_time_s": float(settle_total_s),
        "wait_time_s": float(wait_total_s),
        "ramp_time_s": float(ramp_time_s),
        "cruise_time_s": float(cruise_time_s),
        "transit_time_s": float(transit_time_s),
        "action_time_s": float(action_time_s),
        "total_waste_with_ramps_s": total_waste_with_ramps_s,
        "total_waste_with_ramps_pct": total_waste_with_ramps_pct,
        "num_stops": int(num_stops),
        "num_turns": int(num_turns),
        "num_straights": int(num_straights),
        "num_curves": int(num_curves),
        "num_action_strokes": int(num_action_strokes),
        "num_transit_moves": int(num_transit_moves),
        "summary_label": (
            f"{stop_and_spin_waste_s:.2f}s ({stop_and_spin_waste_pct:.0f}% of run spent stopped/spinning)"
        ),
    }

    return {
        "samples": samples,
        "waypoints": waypoints,
        "segments": segments,
        "waste_metrics": waste_metrics,
        "start_pose": (x0, y0, theta0),
        "robot_config": rc,
    }


# ==============================================================================
# 2. DUAL-1D DECOUPLED PID CLOSED-LOOP MODEL (JAX / Immrax Compatible)
# ==============================================================================

def dual_1d_pid_command(
    s_cur: Any,
    theta_cur: Any,
    v_cur: Any,
    omega_cur: Any,
    i_s: Any,
    i_theta: Any,
    s_ref: Any,
    theta_ref: Any,
    v_ref: Any,
    omega_ref: Any,
    dt: Any,
    track_width: Any,
    gains: Optional[PybricksPIDGains] = None,
) -> Tuple[Any, Any, Any, Any, Any, Any]:
    """Compute Pybricks' decoupled 1D distance + heading PID wheel commands.
    Equations:
        e_s = s_ref - s_cur
        e_theta = theta_ref - theta_cur
        i_s_next = i_s + e_s * dt
        i_theta_next = i_theta + e_theta * dt
        v_cmd = v_ref + kp_s * e_s + kd_s * (v_ref - v_cur) + ki_s * i_s_next
        omega_cmd = omega_ref + kp_theta * e_theta + kd_theta * (omega_ref - omega_cur) + ki_theta * i_theta_next

    Crucially, there is zero dependence on global (x, y) or lateral cross-track
    error ``e_y``: ``d(omega_cmd)/d(e_y) == 0``.

    Returns:
        ``(v_cmd, omega_cmd, vl_cmd, vr_cmd, i_s_next, i_theta_next)``
    """
    g = gains or PybricksPIDGains()
    e_s = s_ref - s_cur
    e_theta = theta_ref - theta_cur
    ev = v_ref - v_cur
    ew = omega_ref - omega_cur

    i_s_next = i_s + e_s * dt
    i_theta_next = i_theta + e_theta * dt

    v_cmd = v_ref + g.kp_s * e_s + g.kd_s * ev + g.ki_s * i_s_next
    omega_cmd = (
        omega_ref
        + g.kp_theta * e_theta
        + g.kd_theta * ew
        + g.ki_theta * i_theta_next
    )

    vl_cmd = v_cmd - 0.5 * track_width * omega_cmd
    vr_cmd = v_cmd + 0.5 * track_width * omega_cmd
    return v_cmd, omega_cmd, vl_cmd, vr_cmd, i_s_next, i_theta_next


def pybricks_1d_closed_loop_step(
    state: Any,
    u_ref: Any,
    w: Any,
    nom_track_width: float,
    gains: Optional[PybricksPIDGains] = None,
    substeps: int = 4,
) -> Any:
    """Advance one 20 ms control tick of the Pybricks Dual-1D closed loop.

    Designed for both JAX nominal rollouts and Immrax interval inclusions
    (``natemb``, ``jacemb``, ``mjacemb``). Uses strict index access (never tuple
    unpacking) and smooth arithmetic so Immrax's inclusion registry handles
    every primitive without ``unstack`` or discontinuous branch errors.

    State layout (length 7):
        ``state[0]``: ``x`` (global x position, m)
        ``state[1]``: ``y`` (global y position, m)
        ``state[2]``: ``theta`` (true global heading, rad)
        ``state[3]``: ``s_odo`` (encoder linear travel estimate, m)
        ``state[4]``: ``theta_odo`` (controller heading belief, rad)
        ``state[5]``: ``i_s`` (distance PID integral state, m*s)
        ``state[6]``: ``i_theta`` (heading PID integral state, rad*s)

    Reference input ``u_ref`` (length 5):
        ``u_ref[0]``: ``s_ref`` (target linear travel, m)
        ``u_ref[1]``: ``theta_ref`` (target heading, rad)
        ``u_ref[2]``: ``v_ref`` (feedforward linear speed, m/s)
        ``u_ref[3]``: ``omega_ref`` (feedforward angular rate, rad/s)
        ``u_ref[4]``: ``dt`` (control tick duration, s)

    Disturbance vector ``w`` (compatible with ``ImmraxValidator`` 7-element ``w``):
        ``w[0]``: ``cof``
        ``w[1]``: ``torque_margin``
        ``w[2]``: ``backlash`` (m)
        ``w[3]``: ``track_width`` (true axle track, m)
        ``w[4]``: ``wheel_radius`` (m)
        ``w[5]``: ``inertia`` (kg*m^2)
        ``w[6]``: ``gain`` (wheel speed gain, optional; defaults to 1.0)
        ``w[7]``: ``dv_lat`` (optional lateral slip velocity disturbance, m/s)
    """
    import jax.numpy as jnp

    g = gains or PybricksPIDGains()
    s_ref = u_ref[0]
    theta_ref = u_ref[1]
    v_ref = u_ref[2]
    omega_ref = u_ref[3]
    dt = u_ref[4]

    x = state[0]
    y = state[1]
    theta = state[2]
    s_odo = state[3]
    theta_odo = state[4]
    i_s = state[5]
    i_theta = state[6]

    track_true = w[3]
    gain = w[6] if w.shape[0] > 6 else 1.0
    dv_lat = w[7] if w.shape[0] > 7 else 0.0

    # Decoupled 1D PID controller evaluates ONLY (s_odo, theta_odo), never (x, y)!
    v_cmd, omega_cmd, vl_cmd, vr_cmd, i_s_next, i_theta_next = dual_1d_pid_command(
        s_cur=s_odo,
        theta_cur=theta_odo,
        v_cur=v_ref,
        omega_cur=omega_ref,
        i_s=i_s,
        i_theta=i_theta,
        s_ref=s_ref,
        theta_ref=theta_ref,
        v_ref=v_ref,
        omega_ref=omega_ref,
        dt=dt,
        track_width=nom_track_width,
        gains=g,
    )

    # Mean and difference taken from commands before gain scaling to avoid
    # artificial interval dependency between left and right wheels on straights.
    v_mean_cmd = 0.5 * (vl_cmd + vr_cmd)
    v_diff_cmd = vr_cmd - vl_cmd

    v_true = v_mean_cmd * gain
    omega_true = (v_diff_cmd * gain) / track_true

    # Controller's internal odometry advances with nominal wheel/gyro model
    v_odo = v_mean_cmd
    omega_odo = v_diff_cmd / nom_track_width

    h = dt / float(substeps)
    cur_x = x
    cur_y = y
    cur_th = theta
    cur_s_odo = s_odo
    cur_th_odo = theta_odo

    for _ in range(substeps):
        cur_th_mid = cur_th + 0.5 * omega_true * h
        cur_x = cur_x + (v_true * jnp.cos(cur_th_mid) - dv_lat * jnp.sin(cur_th_mid)) * h
        cur_y = cur_y + (v_true * jnp.sin(cur_th_mid) + dv_lat * jnp.cos(cur_th_mid)) * h
        cur_th = cur_th + omega_true * h
        cur_s_odo = cur_s_odo + v_odo * h
        cur_th_odo = cur_th_odo + omega_odo * h

    return jnp.array(
        [cur_x, cur_y, cur_th, cur_s_odo, cur_th_odo, i_s_next, i_theta_next]
    )


def compute_unobservable_lateral_spread(
    samples: Sequence[Dict[str, Any]],
    initial_y_rad_m: float = 0.005,
    heading_band_rad: float = math.radians(1.5),
    lateral_slip_m_s: float = 0.004,
) -> List[float]:
    """Analytical lower bound on the unobservable lateral interval radius ``rad([e_y](t))``.

    Implements the monotonic integral from Section 4.3 Item 2.5:
        ``rad([e_y](t)) = rad([e_y](0)) + int_0^t (|v(tau)| * sin(rad([e_theta](tau))) + eps_y) d_tau``

    Because ``d(omega_cmd)/d(e_y) == 0``, any heading uncertainty ``rad([e_theta])``
    and lateral slip ``eps_y`` integrate directly into cross-track spread without
    restoring feedback.
    """
    if not samples:
        return []
    spreads = [float(max(0.0, initial_y_rad_m))]
    cur = spreads[0]
    sin_eth = math.sin(max(0.0, float(heading_band_rad)))
    eps_y = max(0.0, float(lateral_slip_m_s))
    for i in range(len(samples) - 1):
        s0 = samples[i]
        s1 = samples[i + 1]
        dt = max(0.0, float(s1["t"]) - float(s0["t"]))
        v0 = float(s0.get("v", 0.5 * (float(s0["vl"]) + float(s0["vr"]))))
        v1 = float(s1.get("v", 0.5 * (float(s1["vl"]) + float(s1["vr"]))))
        v_abs = 0.5 * (abs(v0) + abs(v1))
        if v_abs > 1e-5:
            cur += (v_abs * sin_eth + eps_y) * dt
        spreads.append(float(cur))
    return spreads


def build_pybricks_1d_tick_map(
    track_width: float,
    gains: Optional[PybricksPIDGains] = None,
    substeps: int = 4,
) -> Any:
    """Construct an ``immrax.system.System`` discrete tick map for ``pybricks_1d``."""
    import immrax

    class Pybricks1DTickMap(immrax.system.System):
        """Discrete closed-loop tick map for Pybricks' decoupled Dual-1D PID."""

        def __init__(self) -> None:
            self.evolution = "discrete"
            self.xlen = 7
            self.track_width = float(track_width)
            self.gains = gains or PybricksPIDGains()
            self.substeps = int(substeps)

        def f(self, t, x, u_ref, w):
            return pybricks_1d_closed_loop_step(
                x,
                u_ref,
                w,
                nom_track_width=self.track_width,
                gains=self.gains,
                substeps=self.substeps,
            )

    return Pybricks1DTickMap()


def _extract_s_ref_array(samples: Sequence[Dict[str, Any]]) -> np.ndarray:
    """Return cumulative along-track reference distance ``s_ref`` for each sample."""
    n = len(samples)
    s_refs = np.zeros(n, dtype=np.float64)
    if n <= 1:
        return s_refs
    if all("s_ref" in s for s in samples):
        return np.array([float(s["s_ref"]) for s in samples], dtype=np.float64)
    cur_s = 0.0
    for i in range(n - 1):
        s0 = samples[i]
        s1 = samples[i + 1]
        dt = max(0.0, float(s1["t"]) - float(s0["t"]))
        v0 = float(s0.get("v", 0.5 * (float(s0["vl"]) + float(s0["vr"]))))
        v1 = float(s1.get("v", 0.5 * (float(s1["vl"]) + float(s1["vr"]))))
        cur_s += 0.5 * (v0 + v1) * dt
        s_refs[i + 1] = cur_s
    return s_refs


def compute_pybricks_1d_reachability(
    samples: Sequence[Dict[str, Any]],
    robot_config: Optional[Any] = None,
    backlash_range: Optional[Tuple[float, float]] = None,
    track_width_range: Optional[Tuple[float, float]] = None,
    wheel_radius_range: Optional[Tuple[float, float]] = None,
    cof_range: Optional[Tuple[float, float]] = None,
    torque_margin_range: Optional[Tuple[float, float]] = None,
    inertia_range: Optional[Tuple[float, float]] = None,
    gain_range: Tuple[float, float] = (0.99, 1.01),
    lateral_slip_range_m_s: Tuple[float, float] = (-0.004, 0.004),
    inclusion: str = "mjac",
    gains: Optional[PybricksPIDGains] = None,
    divergence_guard_m: float = 0.50,
) -> Dict[str, Any]:
    """Run closed-loop ``pybricks_1d`` interval reachability audit in Immrax.

    Propagates the 7-state decoupled 1D PID closed-loop system using mixed-Jacobian
    (``mjac``) or Jacobian (``jac``) inclusions in Immrax. Returns a reachability
    report dictionary matching ``ImmraxValidator.compute_reachability``.
    """
    from overboard.verification.reachability_engine import (
        JAX_COMPILE_LOCK,
        unroll_trajectory_headings,
    )
    import immrax
    from immrax import Interval
    import jax.numpy as jnp
    from jax import jit, lax

    n = len(samples)
    if n < 2:
        return {
            "max_error_m": 0.0,
            "max_tracking_error_m": 0.0,
            "rms_tracking_error_m": 0.0,
            "max_heading_error_rad": 0.0,
            "rms_heading_error_rad": 0.0,
            "max_envelope_radius_m": 0.0,
            "terminal_spread_m": 0.0,
            "envelope": [],
            "diverged": False,
            "envelope_truncated": False,
            "propagation": "pybricks_1d",
        }

    if robot_config is None:
        rc = RobotConfig({})
    elif hasattr(robot_config, "uncertainties"):
        rc = robot_config
    elif hasattr(robot_config, "track_width"):
        rc = RobotConfig({"track_width": float(robot_config.track_width)})
    else:
        rc = RobotConfig(robot_config)

    tw_nom = float(rc.track_width)
    tw_r = track_width_range or tuple(rc.uncertainties["track_width_range"])
    wr_r = wheel_radius_range or tuple(rc.uncertainties["wheel_radius_range"])
    cof_r = cof_range or tuple(rc.uncertainties["cof"])
    tm_r = torque_margin_range or tuple(rc.uncertainties["torque_headroom"])
    bl_r = backlash_range or tuple(rc.uncertainties["gear_backlash_m"])
    in_r = inertia_range or tuple(rc.uncertainties["inertia_kg_m2"])
    init_x_r = tuple(rc.uncertainties.get("initial_x_m", (-0.002, 0.002)))
    init_y_r = tuple(rc.uncertainties.get("initial_y_m", (-0.002, 0.002)))
    init_th_r = tuple(
        rc.uncertainties.get("initial_theta_rad", (-math.radians(1.0), math.radians(1.0)))
    )

    unrolled = unroll_trajectory_headings(list(samples))
    s_refs = _extract_s_ref_array(unrolled)

    tick_map = build_pybricks_1d_tick_map(tw_nom, gains=gains, substeps=4)
    if inclusion == "mjac":
        emb_sys = immrax.mjacemb(tick_map)
    elif inclusion == "jac":
        emb_sys = immrax.jacemb(tick_map)
    elif inclusion == "nat":
        emb_sys = immrax.natemb(tick_map)
    else:
        raise ValueError(f"Unsupported inclusion {inclusion!r}; expected 'mjac', 'jac', or 'nat'")

    # Build per-interval reference vector: [s_ref, theta_ref, v_ref, omega_ref, dt]
    count = n - 1
    u_refs = np.zeros((count, 5), dtype=np.float64)
    valid = np.zeros(count, dtype=bool)
    spreads = np.zeros(count, dtype=np.float64)
    targets = np.zeros((count, 3), dtype=np.float64)

    t0 = float(unrolled[0]["t"])
    backlash_half = 0.5 * float(bl_r[1])

    for i in range(count):
        s0 = unrolled[i]
        s1 = unrolled[i + 1]
        dt_i = float(s1["t"]) - float(s0["t"])
        ok = math.isfinite(dt_i) and dt_i > 0.0
        valid[i] = ok
        v0 = float(s0.get("v", 0.5 * (float(s0["vl"]) + float(s0["vr"]))))
        v1 = float(s1.get("v", 0.5 * (float(s1["vl"]) + float(s1["vr"]))))
        w0 = float(s0.get("omega", (float(s0["vr"]) - float(s0["vl"])) / tw_nom))
        w1 = float(s1.get("omega", (float(s1["vr"]) - float(s1["vl"])) / tw_nom))
        v_mid = 0.5 * (v0 + v1)
        w_mid = 0.5 * (w0 + w1)
        u_refs[i] = (
            float(s_refs[i + 1]),
            float(s1["heading"]),
            v_mid,
            w_mid,
            dt_i if ok else 0.0,
        )
        targets[i] = (float(s1["x"]), float(s1["y"]), float(s1["heading"]))
        if ok:
            spreads[i] = backlash_half * max(0.0, float(s1["t"]) - t0)

    # Initial interval state:
    # Physical pose starts with placement uncertainty [dx0, dy0, dtheta0];
    # internal odometry/gyro belief starts anchored at the nominal start pose!
    x_start = float(unrolled[0]["x"])
    y_start = float(unrolled[0]["y"])
    th_start = float(unrolled[0]["heading"])
    s_start = float(s_refs[0])

    lower_init = jnp.array(
        [
            x_start + float(init_x_r[0]),
            y_start + float(init_y_r[0]),
            th_start + float(init_th_r[0]),
            s_start,
            th_start,
            0.0,
            0.0,
        ],
        dtype=jnp.float64,
    )
    upper_init = jnp.array(
        [
            x_start + float(init_x_r[1]),
            y_start + float(init_y_r[1]),
            th_start + float(init_th_r[1]),
            s_start,
            th_start,
            0.0,
            0.0,
        ],
        dtype=jnp.float64,
    )
    x_init = jnp.concatenate([lower_init, upper_init])

    w_lower = jnp.array(
        [
            float(cof_r[0]),
            float(tm_r[0]),
            float(bl_r[0]),
            float(tw_r[0]),
            float(wr_r[0]),
            float(in_r[0]),
            float(gain_range[0]),
            float(lateral_slip_range_m_s[0]),
        ],
        dtype=jnp.float64,
    )
    w_upper = jnp.array(
        [
            float(cof_r[1]),
            float(tm_r[1]),
            float(bl_r[1]),
            float(tw_r[1]),
            float(wr_r[1]),
            float(in_r[1]),
            float(gain_range[1]),
            float(lateral_slip_range_m_s[1]),
        ],
        dtype=jnp.float64,
    )

    n_state = tick_map.xlen
    emb_f = emb_sys.f
    guard_m = float(divergence_guard_m)

    def _rollout_fn(u_refs_arr, valid_arr, spreads_arr, targets_arr, x0_flat, wl, wu):
        w_iv = Interval(wl, wu)

        def step_fn(carry, inp):
            x_flat, diverged, last_box, last_track, last_head = carry
            u_ref, is_valid, spread, target = inp
            run = is_valid & (~diverged)

            x_next = emb_f(0.0, x_flat, u_ref, w_iv)
            x_end = jnp.where(run, x_next, x_flat)

            x_min = x_end[0] - spread
            x_max = x_end[n_state] + spread
            y_min = x_end[1] - spread
            y_max = x_end[n_state + 1] + spread
            mid_x = 0.5 * (x_end[0] + x_end[n_state])
            mid_y = 0.5 * (x_end[1] + x_end[n_state + 1])
            mid_h = 0.5 * (x_end[2] + x_end[n_state + 2])

            tracking = jnp.sqrt((mid_x - target[0]) ** 2 + (mid_y - target[1]) ** 2)
            heading = jnp.abs(
                jnp.mod(mid_h - target[2] + jnp.pi, 2.0 * jnp.pi) - jnp.pi
            )
            radius = jnp.sqrt(
                ((x_max - x_min) * 0.5) ** 2 + ((y_max - y_min) * 0.5) ** 2
            )

            computed_box = jnp.array(
                [x_min, x_max, y_min, y_max, x_end[2], x_end[n_state + 2]]
            )
            box = jnp.where(run, computed_box, last_box)
            track = jnp.where(run, tracking, last_track)
            head = jnp.where(run, heading, last_head)
            finite_ok = jnp.all(jnp.isfinite(computed_box))
            new_diverged = (
                diverged | (~is_valid) | (~finite_ok) | (run & (radius > guard_m))
            )

            outs = (
                box,
                track,
                head,
                jnp.where(run, tracking, 0.0),
                jnp.where(run, heading, 0.0),
                jnp.where(run, radius, 0.0),
                run,
                new_diverged,
            )
            return (x_end, new_diverged, box, track, head), outs

        init_box = jnp.array(
            [
                x0_flat[0],
                x0_flat[n_state],
                x0_flat[1],
                x0_flat[n_state + 1],
                x0_flat[2],
                x0_flat[n_state + 2],
            ]
        )
        (_, diverged, _, _, _), outs = lax.scan(
            step_fn,
            (x0_flat, jnp.array(False), init_box, jnp.array(0.0), jnp.array(0.0)),
            (u_refs_arr, valid_arr, spreads_arr, targets_arr),
        )
        return {
            "boxes": outs[0],
            "emitted_tracking": outs[1],
            "emitted_heading": outs[2],
            "m_tracking": outs[3],
            "m_heading": outs[4],
            "m_radius": outs[5],
            "contrib": outs[6],
            "unknown": outs[7],
            "diverged": diverged,
        }

    with JAX_COMPILE_LOCK:
        compiled = jit(_rollout_fn)
    out = compiled(
        jnp.asarray(u_refs),
        jnp.asarray(valid),
        jnp.asarray(spreads),
        jnp.asarray(targets),
        x_init,
        w_lower,
        w_upper,
    )

    lat_spreads = compute_unobservable_lateral_spread(
        unrolled,
        initial_y_rad_m=0.5 * (float(init_y_r[1]) - float(init_y_r[0])),
        heading_band_rad=0.5 * (float(init_th_r[1]) - float(init_th_r[0])),
        lateral_slip_m_s=max(abs(float(lateral_slip_range_m_s[0])), abs(float(lateral_slip_range_m_s[1]))),
    )

    envelope: List[Dict[str, Any]] = [
        {
            "x_min": float(x_init[0]),
            "x_max": float(x_init[n_state]),
            "y_min": float(x_init[1]),
            "y_max": float(x_init[n_state + 1]),
            "theta_min": float(x_init[2]),
            "theta_max": float(x_init[n_state + 2]),
            "tracking_error_m": 0.0,
            "heading_error_rad": 0.0,
            "lateral_spread_m": float(lat_spreads[0]),
        }
    ]
    max_tracking_error = 0.0
    max_heading_error = 0.0
    max_envelope_radius = float(
        math.hypot(
            0.5 * (envelope[0]["x_max"] - envelope[0]["x_min"]),
            0.5 * (envelope[0]["y_max"] - envelope[0]["y_min"]),
        )
    )
    max_total_error = max_envelope_radius
    sum_sq_tracking = 0.0
    sum_sq_heading = 0.0
    n_tracked = 0

    for i in range(count):
        if bool(out["contrib"][i]):
            tracking = float(out["m_tracking"][i])
            heading = float(out["m_heading"][i])
            radius = float(out["m_radius"][i])
            max_tracking_error = max(max_tracking_error, tracking)
            max_heading_error = max(max_heading_error, heading)
            max_envelope_radius = max(max_envelope_radius, radius)
            max_total_error = max(max_total_error, tracking + radius)
            sum_sq_tracking += tracking ** 2
            sum_sq_heading += heading ** 2
            n_tracked += 1
        env: Dict[str, Any] = {
            "x_min": float(out["boxes"][i, 0]),
            "x_max": float(out["boxes"][i, 1]),
            "y_min": float(out["boxes"][i, 2]),
            "y_max": float(out["boxes"][i, 3]),
            "theta_min": float(out["boxes"][i, 4]),
            "theta_max": float(out["boxes"][i, 5]),
            "tracking_error_m": float(out["emitted_tracking"][i]),
            "heading_error_rad": float(out["emitted_heading"][i]),
            "lateral_spread_m": float(lat_spreads[i + 1]),
        }
        if bool(out["unknown"][i]):
            env["unknown"] = True
        envelope.append(env)

    diverged = bool(out["diverged"])
    if not all(valid):
        max_tracking_error = float("inf")
        max_envelope_radius = float("inf")
        max_total_error = float("inf")

    last_env = envelope[-1]
    terminal_spread_m = float(
        math.hypot(
            0.5 * (last_env["x_max"] - last_env["x_min"]),
            0.5 * (last_env["y_max"] - last_env["y_min"]),
        )
    )

    return {
        "max_error_m": max_total_error,
        "max_tracking_error_m": max_tracking_error,
        "rms_tracking_error_m": math.sqrt(sum_sq_tracking / n_tracked) if n_tracked else 0.0,
        "max_heading_error_rad": max_heading_error,
        "rms_heading_error_rad": math.sqrt(sum_sq_heading / n_tracked) if n_tracked else 0.0,
        "max_envelope_radius_m": max_envelope_radius,
        "terminal_spread_m": terminal_spread_m,
        "unobservable_lateral_spread_m": float(lat_spreads[-1]),
        "envelope": envelope,
        "diverged": diverged,
        "envelope_truncated": bool(diverged),
        "propagation": "pybricks_1d",
    }


def score_pybricks_script_audit(
    synthesis: Dict[str, Any],
    reachability_report: Optional[Dict[str, Any]] = None,
    scoring_profile: str = DEFAULT_SCORING_PROFILE,
    envelope_limit_m: float = 0.02,
    target_time_s: Optional[float] = None,
    max_time_s: Optional[float] = None,
) -> Dict[str, Any]:
    """Compute a full Decision Score (``score_version: 1``) and Audit Summary Card.

    Evaluates physical (motor force, traction, wheel slip, wheel speed),
    accuracy (envelope spread, tracking error, integration error), quality
    (wheel jerk, stop spread), and duration category scores using the canonical
    scoring formulas from ``overboard.verification.validator``.
    """
    samples = synthesis["samples"]
    rc: RobotConfig = synthesis["robot_config"]
    waste = synthesis["waste_metrics"]

    cpu_summary = validate_samples(samples, rc, apply_headroom=True)
    metrics = cpu_summary["metrics"]
    errs = cpu_summary["errors"]

    if reachability_report is None:
        reachability_report = compute_pybricks_1d_reachability(samples, rc)

    # Physical category utilization ratios
    motor_util = float(metrics.get("max_force_utilization", 0.0))
    slip_util = float(metrics.get("peak_traction_utilization", 0.0))
    speed_lim = max(rc.no_load_wheel_speed_worst_case(), 1e-6)
    speed_util = float(metrics.get("max_wheel_speed_m_s", 0.0)) / speed_lim
    phys_ratio = max(motor_util, slip_util, speed_util)
    phys_score = ratio_score(phys_ratio)

    # Accuracy category utilization ratios
    env_radius = float(reachability_report.get("max_envelope_radius_m", 0.0))
    track_err = float(reachability_report.get("max_tracking_error_m", 0.0))
    integ_err = float(errs.get("max_pos_error_m", 0.0))
    env_ratio = env_radius / max(float(envelope_limit_m), 1e-6)
    track_ratio = track_err / TRACKING_GATE_M
    integ_ratio = integ_err / INTEGRATION_GATE_M
    acc_ratio = max(env_ratio, track_ratio, integ_ratio)
    acc_score = min(
        ratio_score(env_ratio),
        ratio_score(track_ratio),
        ratio_score(integ_ratio),
    )

    # Quality category (jerk + terminal stop spread)
    peak_jerk = float(metrics.get("max_jerk_m_s3", 0.0))
    j_score = jerk_score(peak_jerk, DEFAULT_JERK_TARGET_M_S3, DEFAULT_JERK_MAX_M_S3)
    term_spread = float(reachability_report.get("terminal_spread_m", env_radius))
    sp_score = spread_score(term_spread, float(envelope_limit_m))
    qual_score = 0.5 * (j_score + sp_score)

    # Duration category
    dur_s = float(waste["total_time_s"])
    eff_target_t = float(target_time_s) if target_time_s is not None else max(dur_s * 0.65, 1.0)
    eff_max_t = float(max_time_s) if max_time_s is not None else max(dur_s * 1.35, eff_target_t + 1.0)
    dur_score = duration_score(dur_s, eff_target_t, eff_max_t)

    categories = {
        "physical": float(phys_score),
        "accuracy": float(acc_score),
        "quality": float(qual_score),
        "duration": float(dur_score),
    }
    weights = SCORING_PROFILES.get(scoring_profile, SCORING_PROFILES[DEFAULT_SCORING_PROFILE])
    raw_total = weighted_score(categories, weights)

    # Cap total score at any failed category (ratio > 1.0)
    failed_caps = []
    if phys_ratio > 1.0:
        failed_caps.append(phys_score)
    if acc_ratio > 1.0:
        failed_caps.append(acc_score)
    final_score = min([raw_total] + failed_caps)

    return {
        "score": float(round(final_score, 2)),
        "score_version": SCORE_VERSION,
        "profile": scoring_profile,
        "categories": categories,
        "ratios": {
            "motor": motor_util,
            "slip": slip_util,
            "wheel_speed": speed_util,
            "envelope": env_ratio,
            "tracking": track_ratio,
            "integration": integ_ratio,
        },
        "passed": bool(phys_ratio <= 1.0 and acc_ratio <= 1.0 and not reachability_report.get("diverged")),
        "audit_card": {
            "total_run_time_s": dur_s,
            "stop_and_spin_waste_s": float(waste["stop_and_spin_waste_s"]),
            "stop_and_spin_waste_pct": float(waste["stop_and_spin_waste_pct"]),
            "stop_and_spin_summary": str(waste["summary_label"]),
            "peak_slip_risk_util": slip_util,
            "terminal_tube_spread_m": term_spread,
            "terminal_tube_spread_cm": float(term_spread * 100.0),
            "max_envelope_radius_m": env_radius,
            "max_envelope_radius_cm": float(env_radius * 100.0),
            "decision_score": float(round(final_score, 2)),
        },
        "reachability": reachability_report,
        "cpu_summary": cpu_summary,
    }
