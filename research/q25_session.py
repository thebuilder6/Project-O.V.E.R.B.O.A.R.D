"""Q25 session generator: oracle + twin SysId sessions (B2, component 1).

The oracle (fll-sim, WSL2, headless) runs the robot firmware's own collector
protocols, so one full fit feeds every arm: straight/turn steps, odometry,
multi-stop, brake, static, squares. Skipped (protocol deviations, recorded in
the session META): wall_stall, top_speed, chirp (the motor curve stays at its
declared values). The twin source synthesizes the same protocols in Python
with KNOWN geometry, so the fit's recovery of it is the pipeline check.

Outputs (research/results/q25_session/, gitignored): the session CSV, the
poses CSV, the operator sheet CSV, armA.json (no squares: the pipeline as it
is) and armB.json (with the UMBmark pair). Never run two WSL invocations
concurrently: they share /tmp/crosscheck_*.csv inside WSL.

Usage:
    python research/q25_session.py [--out-dir research/results/q25_session]
"""

from __future__ import annotations

import csv
import json
import math
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from overboard.sysid.fit import fit_session, parse_session  # noqa: E402

WHEEL_R_M = 0.028
TRACK_M = 0.0965
# The oracle is fll-sim's own default drive base (56 mm wheels, 120 mm
# track, medium motors): makeDriveBase with an explicit off-default track
# builds a servo that explodes (turn smoke: +-45000 dps), while the
# default base is stable under the same jumped commands (RQ-B, B1). The
# declared robot stays examples/fll_choreo.json: the oracle differs from
# it, and the identification's job is exactly to absorb that difference.
ORACLE_TRACK_M = 0.12
REPEATS = 3
SQUARE_SIDE_M = 0.15
SQUARE_SPEED_M_S = 0.1
SQUARE_TURN_DEG_S = 50.0
STRAIGHT_SPEEDS_MM_S = (50, 100, 200, 400, 600)
TURN_SPEEDS_DEG_S = (30, 60, 120, 240)
STEP_MS = 900
ORACLE_MASS_KG = 0.598

# fll-sim's own default drive-base numbers (B1): the oracle's BODY is this
# robot, while its firmware believes the declared one. The limiter only
# shapes closed-loop saturation, which these gentle profiles rarely reach.
ORACLE_ROBOT = {
    "mass": ORACLE_MASS_KG, "inertia": 0.0012, "track_width": TRACK_M,
    "wheel_radius": WHEEL_R_M, "v_max_rad_s": 22.51, "t_max_nm": 0.18,
    "gearing": 1.0, "cof": 1.0, "h_cg": 0.05,
}

RATE_HEADER = ("t_ms,loop_ms,v_cmd_mm_s,w_cmd_deg_s,l_deg,r_deg,"
               "gyro_z_rad_s,ax_m_s2,ay_m_s2,batt_mv,batt_ma,"
               "l_load_mNm,r_load_mNm")
ODOM_HEADER = ("t_ms,v_cmd_mm_s,w_cmd_deg_s,db_d_mm,db_v_mm_s,"
               "db_a_deg,db_w_deg_s,batt_mv")
STATIC_HEADER = ("t_ms,loop_ms,l_deg,r_deg,gyro_x_deg_s,gyro_y_deg_s,"
                 "gyro_z_deg_s,ax_mm_s2,ay_mm_s2,az_mm_s2,batt_mv,batt_ma")
MULTISTOP_HEADER = "t_ms,target_mm,db_d_mm,db_v_mm_s,db_a_deg,db_w_deg_s,batt_mv"
BRAKE_HEADER = ("t_ms,stop_t_ms,v_cmd_mm_s,db_d_mm,db_v_mm_s,"
                "db_a_deg,db_w_deg_s,batt_mv")


def _wsl_path(path: Path) -> str:
    text = str(path.resolve()).replace("\\", "/")
    if len(text) > 1 and text[1] == ":":
        return "/mnt/" + text[0].lower() + text[2:]
    return text


def _wsl(cmd: str) -> str:
    proc = subprocess.run(
        ["wsl", "-d", "Ubuntu", "--", "bash", "-lc", cmd],
        capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"WSL failed: {cmd}\n{proc.stderr[-2000:]}")
    return proc.stdout


def _step_dps(speed_mm_s: float) -> float:
    return speed_mm_s / 1000.0 / WHEEL_R_M * 180.0 / math.pi


def _turn_wheel_dps(turn_deg_s: float) -> float:
    return (turn_deg_s * math.pi / 180.0 * TRACK_M / 2.0
            / WHEEL_R_M * 180.0 / math.pi)


_REUSE_SCRATCH = False


def _sim_step(out: Path, cmd_dps: float, stop: str, run_ms: int,
              mode: str = "straight", start: str = "500,300,0",
              reuse: bool | None = None) -> list:
    if (reuse if reuse is not None else _REUSE_SCRATCH) and out.exists():
        with open(out, newline="", encoding="utf-8") as handle:
            return list(csv.DictReader(handle))
    cross = _wsl_path(ROOT / "research" / "crosscheck")
    _wsl(f"bash {cross}/run_sim.sh {_wsl_path(out)} {cmd_dps:g} {stop} "
         f"{run_ms} {mode} '' '' {start}")
    with open(out, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _sim_traj(spec: dict, out: Path, mode: str = "openloop",
              reuse: bool | None = None) -> list:
    if (reuse if reuse is not None else _REUSE_SCRATCH) and out.exists():
        with open(out, newline="", encoding="utf-8") as handle:
            return list(csv.DictReader(handle))
    cross = _wsl_path(ROOT / "research" / "crosscheck")
    spec_path = out.with_suffix(".spec.json")
    spec_path.write_text(json.dumps(spec), encoding="utf-8")
    _wsl(f"bash {cross}/run_traj.sh {_wsl_path(spec_path)} "
         f"{_wsl_path(out)} {mode}")
    with open(out, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _wrap_pi(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def _true_omega(trace: list) -> list:
    headings = [math.radians(float(r["heading_deg"])) for r in trace]
    times = [float(r["t_ms"]) / 1000.0 for r in trace]
    omega = [0.0] * len(trace)
    for i in range(1, len(trace)):
        dt = times[i] - times[i - 1]
        if dt > 0:
            omega[i] = _wrap_pi(headings[i] - headings[i - 1]) / dt
    return omega


def _step_runs(prefix: str, speeds, turn: bool, run_id: int,
               lines: list, scratch: Path) -> int:
    """One single-speed run per speed per repeat (the fit pools them)."""
    for repeat in range(REPEATS):
        ordered = list(speeds)
        if repeat % 2:
            ordered = ordered[::-1]
        for speed in ordered:
            for direction in ((1,) if turn else (1, -1)):
                signed = direction * speed
                cmd = (_turn_wheel_dps(signed) if turn
                       else _step_dps(signed))
                out = scratch / f"{prefix}_{repeat}_{signed:g}.csv"
                trace = _sim_step(
                    out, cmd, "coast", STEP_MS,
                    mode="turn" if turn else "straight",
                    start="500,300,0" if signed > 0 or turn
                    else "500,900,0")
                run_id = _rate_block(
                    lines, prefix, run_id, repeat, trace,
                    v_cmd_mm_s=0.0 if turn else signed,
                    w_cmd_deg_s=signed if turn else 0.0,
                    notes="oracle step (single speed)",
                    drive_ms=STEP_MS)
    return run_id


def _rate_block(lines: list, name: str, run_id: int, repeat: int,
                trace: list, v_cmd_mm_s: float, w_cmd_deg_s: float,
                notes: str = "", drive_ms: float | None = None) -> int:
    """A sim_step trace as a firmware RATE block (encoders un-mirrored).

    ``drive_ms`` is how long the command was held: after it the firmware
    drives zero, so the settle rows carry (0, 0) like the hub logs do.
    """
    run_id += 1
    lines += [f"TEST_START {name}", f"META,run_id,{run_id}",
              f"META,test,{name}", f"META,repeat,{repeat}",
              f"META,notes,{notes}", "META,poses,0",
              "META,wheel_diameter_mm,56",
              f"META,axle_track_mm,{TRACK_M * 1000:g}", "DATA", RATE_HEADER]
    omega = _true_omega(trace)
    l_deg = r_deg = 0.0
    prev_t = 0.0
    for i, row in enumerate(trace):
        t = float(row["t_ms"])
        dt = (t - prev_t) / 1000.0 if i else 0.01
        prev_t = t
        if drive_ms is not None and t >= drive_ms:
            v_cmd, w_cmd = 0.0, 0.0
        else:
            v_cmd, w_cmd = v_cmd_mm_s, w_cmd_deg_s
        # The left motor is mirrored in the pair (B1): the trace reports the
        # pair frame, the hub reports forward-positive on both wheels.
        l_deg += -float(row["left_dps"]) * dt
        r_deg += float(row["right_dps"]) * dt
        lines.append(
            f"{t:.2f},{dt * 1000.0:.2f},{v_cmd:.2f},{w_cmd:.2f},"
            f"{l_deg:.1f},{r_deg:.1f},{omega[i]:.5f},0.000,0.000,"
            f"7200,55,0.0,0.0")
    lines.append(f"TEST_END,{len(trace)}")
    return run_id


def _belief_db(trace: list) -> tuple:
    """The robot's own drivebase readings from its wheel encoders.

    The trace reports the pair frame (the left motor is mirrored, B1), so
    the physical speeds un-mirror it first. The DriveBase integrates with
    the DECLARED geometry: it does not know the oracle's actual track
    width, which is exactly the gap the fit must find. Distance along the
    path, heading clockwise-positive like drivebase.angle().
    """
    dist = h = 0.0
    prev_t = None
    dists, angles = [], []
    for row in trace:
        t = float(row["t_ms"]) / 1000.0
        dt = (t - prev_t) if prev_t is not None else 0.01
        prev_t = t
        if dt <= 0:
            dists.append(dist)
            angles.append(-math.degrees(h))
            continue
        phys_l = -float(row["left_dps"]) * math.pi / 180.0 * WHEEL_R_M
        phys_r = float(row["right_dps"]) * math.pi / 180.0 * WHEEL_R_M
        dist += (phys_l + phys_r) / 2.0 * dt
        h += (phys_r - phys_l) / TRACK_M * dt
        dists.append(dist)
        angles.append(-math.degrees(h))
    return dists, angles


def _odom_block(lines: list, name: str, run_id: int, repeat: int,
                trace: list, v_cmd_mm_s: float, w_cmd_deg_s: float,
                poses: int, notes: str = "", extra_meta=()) -> tuple:
    """A sim_traj trace as a firmware ODOM block; returns (run_id, db)."""
    run_id += 1
    lines += [f"TEST_START {name}", f"META,run_id,{run_id}",
              f"META,test,{name}", f"META,repeat,{repeat}",
              f"META,notes,{notes}", f"META,poses,{poses}",
              "META,wheel_diameter_mm,56",
              f"META,axle_track_mm,{TRACK_M * 1000:g}"]
    lines += list(extra_meta)
    lines += ["DATA", ODOM_HEADER]
    dists, angles = _belief_db(trace)
    prev_t = prev_d = prev_a = 0.0
    for i, row in enumerate(trace):
        t = float(row["t_ms"])
        dt = (t - prev_t) / 1000.0 if i else 0.02
        db_v = (dists[i] - prev_d) / dt * 1000.0 if dt > 0 else 0.0
        db_w = -(angles[i] - prev_a) / dt if dt > 0 else 0.0
        prev_t, prev_d, prev_a = t, dists[i], angles[i]
        lines.append(
            f"{t:.2f},{v_cmd_mm_s:.2f},{w_cmd_deg_s:.2f},"
            f"{dists[i] * 1000.0:.0f},{db_v:.0f},{angles[i]:.2f},"
            f"{db_w:.2f},7200")
    lines.append(f"TEST_END,{len(trace)}")
    return run_id, (dists, angles)


def _end_pose(trace: list) -> dict:
    """The true end pose in the start frame (the operator's start mark)."""
    first, last = trace[0], trace[-1]
    x0, y0 = float(first["true_x_m"]), float(first["true_y_m"])
    h0 = float(first["true_heading_rad"])
    dx = float(last["true_x_m"]) - x0
    dy = float(last["true_y_m"]) - y0
    dh = _wrap_pi(float(last["true_heading_rad"]) - h0)
    return {"x_m": dx * math.cos(-h0) - dy * math.sin(-h0),
            "y_m": dx * math.sin(-h0) + dy * math.cos(-h0),
            "heading_deg": math.degrees(dh)}


def _end_pose_mat(trace: list) -> dict:
    """The same for a sim_step trace (mat frame: heading 0 = +y).

    The start frame is the planner one (heading 0 = +x, CCW+), so the
    forward axis is the mat heading plus 90 degrees.
    """
    first, last = trace[0], trace[-1]
    x0, y0 = float(first["x_mm"]) / 1000.0, float(first["y_mm"]) / 1000.0
    h0 = math.radians(float(first["heading_deg"])) + math.pi / 2.0
    dx = float(last["x_mm"]) / 1000.0 - x0
    dy = float(last["y_mm"]) / 1000.0 - y0
    dh = _wrap_pi(math.radians(float(last["heading_deg"]))
                  - math.radians(float(first["heading_deg"])))
    return {"x_m": dx * math.cos(h0) + dy * math.sin(h0),
            "y_m": -dx * math.sin(h0) + dy * math.cos(h0),
            "heading_deg": math.degrees(dh)}


def _spec(samples: list) -> dict:
    return {"wheelDiameterMm": WHEEL_R_M * 2000.0,
            "trackWidthMm": ORACLE_TRACK_M * 1000.0,
            "beliefTrackWidthMm": TRACK_M * 1000.0,
            "commandTrackWidthMm": TRACK_M * 1000.0,
            "robot": ORACLE_ROBOT, "samples": samples}


def _straight_spec(distance_m: float, speed_m_s: float, start=(0.3, 0.3),
                   hold_s: float = 0.5) -> dict:
    samples = []
    t = 0.0
    x, y = start
    dt = 0.02
    while x - start[0] < distance_m - 1e-9:
        step = min(speed_m_s * dt, distance_m - (x - start[0]))
        samples.append({"t": round(t, 3), "x": x, "y": y, "heading": 0.0,
                        "vl": speed_m_s, "vr": speed_m_s, "omega": 0.0})
        x += step
        t += dt
    end_t = t
    while t <= end_t + hold_s + 1e-9:
        samples.append({"t": round(t, 3), "x": x, "y": y, "heading": 0.0,
                        "vl": 0.0, "vr": 0.0, "omega": 0.0})
        t += dt
    return _spec(samples)


def _turn_spec(angle_deg: float, rate_deg_s: float,
               start=(0.3, 0.3), hold_s: float = 0.5) -> dict:
    samples = []
    t = h = 0.0
    x, y = start
    dt = 0.02
    rate = math.radians(rate_deg_s)
    target = math.radians(angle_deg)
    omega = math.copysign(rate, target)
    while abs(h) < abs(target) - 1e-9:
        step = math.copysign(min(rate * dt, abs(target) - abs(h)), target)
        samples.append({"t": round(t, 3), "x": x, "y": y, "heading": h,
                        "vl": -omega * TRACK_M / 2.0,
                        "vr": omega * TRACK_M / 2.0, "omega": omega})
        h += step
        t += dt
    end_t = t
    while t <= end_t + hold_s + 1e-9:
        samples.append({"t": round(t, 3), "x": x, "y": y, "heading": h,
                        "vl": 0.0, "vr": 0.0, "omega": 0.0})
        t += dt
    return _spec(samples)


def _square_spec(direction: str, side_m: float = SQUARE_SIDE_M,
                 start=(0.05, 0.1)) -> dict:
    samples = []
    t = h = 0.0
    x, y = start
    dt = 0.02
    turn_sign = 1.0 if direction == "ccw" else -1.0
    omega = turn_sign * math.radians(SQUARE_TURN_DEG_S)
    settle_s = 0.5
    for _ in range(4):
        travelled = 0.0
        while travelled < side_m - 1e-9:
            step = min(SQUARE_SPEED_M_S * dt, side_m - travelled)
            samples.append({"t": round(t, 3), "x": x, "y": y, "heading": h,
                            "vl": SQUARE_SPEED_M_S, "vr": SQUARE_SPEED_M_S,
                            "omega": 0.0})
            x += step * math.cos(h)
            y += step * math.sin(h)
            travelled += step
            t += dt
        hold = t + settle_s
        while t < hold:
            samples.append({"t": round(t, 3), "x": x, "y": y, "heading": h,
                            "vl": 0.0, "vr": 0.0, "omega": 0.0})
            t += dt
        turned = 0.0
        quarter = math.pi / 2.0
        while turned < quarter - 1e-9:
            step = min(abs(omega) * dt, quarter - turned)
            samples.append({"t": round(t, 3), "x": x, "y": y, "heading": h,
                            "vl": -omega * TRACK_M / 2.0,
                            "vr": omega * TRACK_M / 2.0, "omega": omega})
            h += math.copysign(step, omega)
            turned += step
            t += dt
        hold = t + settle_s
        while t < hold:
            samples.append({"t": round(t, 3), "x": x, "y": y, "heading": h,
                            "vl": 0.0, "vr": 0.0, "omega": 0.0})
            t += dt
    end_t = t
    while t <= end_t + 0.3 + 1e-9:
        samples.append({"t": round(t, 3), "x": x, "y": y, "heading": h,
                        "vl": 0.0, "vr": 0.0, "omega": 0.0})
        t += dt
    return _spec(samples)


def _oracle_session(scratch: Path) -> tuple:
    """Drive every collector protocol in fll-sim; return (lines, poses)."""
    lines: list = []
    poses: dict = {}
    run_id = 0

    run_id = _step_runs("straight_steps_fwd", STRAIGHT_SPEEDS_MM_S, False,
                        run_id, lines, scratch)
    run_id = _step_runs("straight_steps_rev", STRAIGHT_SPEEDS_MM_S, False,
                        run_id, lines, scratch)
    run_id = _step_runs("turn_steps_cw", TURN_SPEEDS_DEG_S, True,
                        run_id, lines, scratch)
    run_id = _step_runs("turn_steps_ccw", TURN_SPEEDS_DEG_S, True,
                        run_id, lines, scratch)

    for repeat in range(REPEATS):
        trace = _sim_traj(_straight_spec(1.0, 0.1),
                          scratch / f"odom_straight_{repeat}.csv")
        run_id, _ = _odom_block(lines, "odometry_straight", run_id, repeat,
                                trace, 100.0, 0.0, 1, "oracle 1 m run")
        end = _end_pose(trace)
        poses.setdefault(str(run_id), []).append({"stop": 0, **end})

        trace = _sim_traj(_turn_spec(-90.0, 50.0),
                          scratch / f"odom_turn_{repeat}.csv")
        run_id, _ = _odom_block(lines, "odometry_turn_cw", run_id, repeat,
                                trace, 0.0, 50.0, 1, "oracle quarter turn")
        end = _end_pose(trace)
        poses.setdefault(str(run_id), []).append({"stop": 0, **end})

    for repeat in range(REPEATS):
        samples = []
        t = 0.0
        x = 0.3
        dt = 0.02
        stops = []
        for target in (0.5, 1.0, 1.5):
            while x < 0.3 + target - 1e-9:
                samples.append({"t": round(t, 3), "x": x, "y": 0.3,
                                "heading": 0.0, "vl": 0.1, "vr": 0.1,
                                "omega": 0.0})
                x += 0.1 * dt
                t += dt
            hold = t + 1.0
            while t < hold:
                samples.append({"t": round(t, 3), "x": x, "y": 0.3,
                                "heading": 0.0, "vl": 0.0, "vr": 0.0,
                                "omega": 0.0})
                t += dt
            stops.append((x, t))
        trace = _sim_traj(_spec(samples),
                          scratch / f"multi_stop_{repeat}.csv")
        run_id += 1
        lines += [f"TEST_START multi_stop", f"META,run_id,{run_id}",
                  "META,test,multi_stop", f"META,repeat,{repeat}",
                  "META,notes,oracle three-stop run", "META,poses,3",
                  "META,wheel_diameter_mm,56",
                  f"META,axle_track_mm,{TRACK_M * 1000:g}",
                  "DATA", MULTISTOP_HEADER]
        dists, angles = _belief_db(trace)
        rows = 0
        for stop, (sx, st) in enumerate(stops):
            idx = min(range(len(trace)),
                      key=lambda i: abs(float(trace[i]["t_ms"]) / 1000 - st))
            lines.append(
                f"{st * 1000.0:.1f},{int((sx - 0.3) * 1000)},"
                f"{dists[idx] * 1000.0:.0f},0,{angles[idx]:.2f},0.00,7200")
            rows += 1
            start = trace[0]
            x0, y0 = float(start["true_x_m"]), float(start["true_y_m"])
            h0 = float(start["true_heading_rad"])
            row = trace[idx]
            dx, dy = float(row["true_x_m"]) - x0, float(row["true_y_m"]) - y0
            dh = _wrap_pi(float(row["true_heading_rad"]) - h0)
            poses.setdefault(str(run_id), []).append({
                "stop": stop,
                "x_m": dx * math.cos(-h0) - dy * math.sin(-h0),
                "y_m": dx * math.sin(-h0) + dy * math.cos(-h0),
                "heading_deg": math.degrees(dh)})
        lines.append(f"TEST_END,{rows}")

    for speed in (300, 600):
        for repeat in range(REPEATS):
            trace = _sim_step(scratch / f"brake_{speed}_{repeat}.csv",
                              _step_dps(speed), "brake", 800)
            run_id += 1
            name = f"brake_from_{speed}"
            lines += [f"TEST_START {name}", f"META,run_id,{run_id}",
                      f"META,test,{name}", f"META,repeat,{repeat}",
                      "META,notes,oracle brake run", "META,poses,1",
                      "META,wheel_diameter_mm,56",
                      f"META,axle_track_mm,{TRACK_M * 1000:g}",
                      "DATA", BRAKE_HEADER]
            l_deg = r_deg = dist = 0.0
            prev_t = 0.0
            db_d = db_v = db_a = db_w = 0.0
            for i, row in enumerate(trace):
                t = float(row["t_ms"])
                dt = (t - prev_t) / 1000.0 if i else 0.01
                prev_t = t
                step_l = -float(row["left_dps"]) * dt / 360.0 * 2 * math.pi
                step_r = float(row["right_dps"]) * dt / 360.0 * 2 * math.pi
                dist += (step_l + step_r) / 2.0 * WHEEL_R_M
                if i == len(trace) - 1:
                    db_d, db_v = dist * 1000.0, 0.0
            lines.append(f"{t:.1f},800,{speed:.0f},{db_d:.0f},"
                         f"{db_v:.0f},{db_a:.2f},{db_w:.2f},7200")
            lines.append("TEST_END,1")
            end = _end_pose_mat(trace)
            poses.setdefault(str(run_id), []).append({"stop": 0, **end})

    for repeat in range(REPEATS):
        run_id += 1
        lines += ["TEST_START static", f"META,run_id,{run_id}",
                  "META,test,static", f"META,repeat,{repeat}",
                  "META,notes,oracle still (ideal gyro)", "META,poses,0",
                  "META,wheel_diameter_mm,56",
                  f"META,axle_track_mm,{TRACK_M * 1000:g}",
                  "DATA", STATIC_HEADER]
        for i in range(500):
            lines.append(f"{i * 10}.00,10.00,0.0,0.0,0.000,0.000,0.000,"
                         "0.0,0.0,9806.7,7200,55")
        lines.append("TEST_END,500")

    for direction in ("cw", "ccw"):
        for repeat in range(REPEATS):
            # The under-turned square spirals: cw drifts south of its start,
            # ccw north. The starts keep both footprints on the mat.
            start = (0.2, 0.45) if direction == "cw" else (0.2, 0.35)
            trace = _sim_traj(
                _square_spec(direction, start=start),
                scratch / f"square_{direction}_{repeat}.csv")
            run_id, _ = _odom_block(
                lines, f"square_{direction}", run_id, repeat, trace,
                0.0, 0.0, 1, "oracle UMBmark square",
                extra_meta=(f"META,square_side_mm,{SQUARE_SIDE_M * 1000:g}",
                            f"META,square_direction,{direction}"))
            end = _end_pose(trace)
            poses.setdefault(str(run_id), []).append({"stop": 0, **end})
    return lines, poses


def _twin_session(k_l: float, k_r: float, b_eff_m: float) -> tuple:
    """The same protocols from our own kinematics with KNOWN geometry."""
    lines: list = []
    poses: dict = {}
    run_id = 0
    k_avg = (k_l + k_r) / 2.0
    delta = k_r - k_l

    def drive(v: float, w: float, duration_s: float, x=0.0, y=0.0, h=0.0,
              enc_l=0.0, enc_r=0.0):
        dt = 0.01
        rows = []
        t = 0.0
        for _ in range(int(round(duration_s / dt))):
            vl = v - w * TRACK_M / 2.0
            vr = v + w * TRACK_M / 2.0
            v_true = (k_l * vl + k_r * vr) / 2.0
            w_true = (k_r * vr - k_l * vl) / b_eff_m
            x += v_true * math.cos(h) * dt
            y += v_true * math.sin(h) * dt
            h += w_true * dt
            enc_l += vl * dt / WHEEL_R_M
            enc_r += vr * dt / WHEEL_R_M
            t += dt
            rows.append((t, vl, vr, x, y, h, enc_l, enc_r,
                         v_true, w_true))
        return x, y, h, enc_l, enc_r, rows

    for repeat in range(REPEATS):
        ordered = list(STRAIGHT_SPEEDS_MM_S)
        if repeat % 2:
            ordered = ordered[::-1]
        for speed in ordered:
            for sign in (1, -1):
                name = ("straight_steps_fwd" if sign > 0
                        else "straight_steps_rev")
                run_id += 1
                v = sign * speed / 1000.0
                _, _, _, _, _, rows = drive(v, 0.0, 1.5)
                lines += [f"TEST_START {name}", f"META,run_id,{run_id}",
                          f"META,test,{name}", f"META,repeat,{repeat}",
                          "META,notes,twin ideal steps", "META,poses,0",
                          "META,wheel_diameter_mm,56",
                          f"META,axle_track_mm,{TRACK_M * 1000:g}",
                          "DATA", RATE_HEADER]
                for (t, vl, vr, _, _, _, enc_l, enc_r,
                     v_true, w_true) in rows:
                    lines.append(
                        f"{t * 1000.0:.2f},10.00,{v * 1000.0:.2f},0.00,"
                        f"{math.degrees(enc_l):.1f},{math.degrees(enc_r):.1f},"
                        f"{w_true:.5f},0.000,0.000,7200,55,0.0,0.0")
                lines.append(f"TEST_END,{len(rows)}")

    for direction in ("cw", "ccw"):
        for repeat in range(REPEATS):
            name = f"square_{direction}"
            run_id += 1
            x = y = h = enc_l = enc_r = 0.0
            turn = (-1.0 if direction == "cw" else 1.0)
            for _ in range(4):
                x, y, h, enc_l, enc_r, _ = drive(
                    SQUARE_SPEED_M_S, 0.0, SQUARE_SIDE_M / SQUARE_SPEED_M_S,
                    x, y, h, enc_l, enc_r)
                x, y, h, enc_l, enc_r, _ = drive(
                    0.0, 0.0, 0.5, x, y, h, enc_l, enc_r)
                x, y, h, enc_l, enc_r, _ = drive(
                    0.0, turn * math.radians(SQUARE_TURN_DEG_S),
                    math.pi / 2.0 / math.radians(SQUARE_TURN_DEG_S),
                    x, y, h, enc_l, enc_r)
                x, y, h, enc_l, enc_r, _ = drive(
                    0.0, 0.0, 0.5, x, y, h, enc_l, enc_r)
            lines += [f"TEST_START {name}", f"META,run_id,{run_id}",
                      f"META,test,{name}", f"META,repeat,{repeat}",
                      "META,notes,twin ideal square", "META,poses,1",
                      "META,wheel_diameter_mm,56",
                      f"META,axle_track_mm,{TRACK_M * 1000:g}",
                      f"META,square_side_mm,{SQUARE_SIDE_M * 1000:g}",
                      f"META,square_direction,{direction}",
                      "DATA", RATE_HEADER,
                      "0.00,10.00,0.00,0.00,0.0,0.0,0.00000,0.000,0.000,"
                      "7200,55,0.0,0.0",
                      "TEST_END,1"]
            poses.setdefault(str(run_id), []).append({
                "stop": 0, "x_m": x, "y_m": y,
                "heading_deg": math.degrees(_wrap_pi(h))})

    for repeat in range(REPEATS):
        run_id += 1
        name = "odometry_straight"
        run_id_str = run_id
        x = y = h = enc_l = enc_r = 0.0
        x, y, h, enc_l, enc_r, rows = drive(0.1, 0.0, 10.0)
        lines += [f"TEST_START {name}", f"META,run_id,{run_id}",
                  f"META,test,{name}", f"META,repeat,{repeat}",
                  "META,notes,twin ideal straight", "META,poses,1",
                  "META,wheel_diameter_mm,56",
                  f"META,axle_track_mm,{TRACK_M * 1000:g}",
                  "DATA", ODOM_HEADER]
        dist = ang = 0.0
        for (t, *_rest, v_true, w_true) in rows:
            dist += 0.1 * 0.01
            lines.append(f"{t * 1000.0:.2f},100.00,0.00,{dist * 1000.0:.0f},"
                         f"100,{ang:.2f},0.00,7200")
        lines.append(f"TEST_END,{len(rows)}")
        poses.setdefault(str(run_id_str), []).append({
            "stop": 0, "x_m": x, "y_m": y,
            "heading_deg": math.degrees(_wrap_pi(h))})
    return lines, poses


def _write_poses_csv(poses: dict, path: Path) -> None:
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=["run_id", "stop", "x_m", "y_m",
                                "heading_deg"])
        writer.writeheader()
        for run_id in sorted(poses, key=int):
            for entry in poses[run_id]:
                writer.writerow({"run_id": run_id, **entry})


def _write_sheet_csv(poses: dict, session_path: Path, path: Path) -> None:
    from overboard.sysid.fit import parse_session, session_tests
    runs = parse_session(session_path.read_text(encoding="utf-8"))
    index = session_tests(runs)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=["test", "repeat", "stop", "x_mm", "y_mm",
                                "turn_right_deg", "mass_kg"])
        writer.writeheader()
        for (name, repeat) in sorted(index):
            for entry in poses.get(str(index[(name, repeat)][0]), []):
                writer.writerow({
                    "test": name, "repeat": repeat,
                    "stop": entry["stop"],
                    "x_mm": entry["x_m"] * 1000.0,
                    "y_mm": entry["y_m"] * 1000.0,
                    "turn_right_deg": -entry["heading_deg"],
                    "mass_kg": ""})
        for repeat in range(REPEATS):
            writer.writerow({"test": "weigh_in", "repeat": repeat,
                             "stop": 0, "x_mm": "", "y_mm": "",
                             "turn_right_deg": "", "mass_kg": ORACLE_MASS_KG})


def _fit_and_split(lines: list, poses: dict, out_dir: Path,
                   tag: str) -> tuple:
    """Fit the session; armA excludes squares, armB is the full fit."""
    from overboard.sysid.fit import parse_session
    runs = parse_session("\n".join(lines) + "\n")
    full = fit_session(runs, poses=poses, wheel_radius_m=WHEEL_R_M,
                       track_width_m=TRACK_M)
    nosquare = [run for run in runs if "square" not in run["name"]]
    base = fit_session(nosquare, poses=poses, wheel_radius_m=WHEEL_R_M,
                       track_width_m=TRACK_M)
    arm_a = out_dir / f"q25_{tag}_armA.json"
    arm_b = out_dir / f"q25_{tag}_armB.json"
    arm_a.write_text(json.dumps(base, indent=2) + "\n", encoding="utf-8")
    arm_b.write_text(json.dumps(full, indent=2) + "\n", encoding="utf-8")
    return base, full


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", default="research/results/q25_session")
    parser.add_argument("--kL", type=float, default=0.99)
    parser.add_argument("--kR", type=float, default=1.01)
    parser.add_argument("--b-eff", type=float, default=0.098)
    parser.add_argument("--reuse-scratch", action="store_true",
                        help="Re-synthesize from saved WSL traces instead of "
                             "re-driving the oracle (deterministic).")
    args = parser.parse_args()
    global _REUSE_SCRATCH
    _REUSE_SCRATCH = bool(args.reuse_scratch)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    scratch = out_dir / "scratch"
    scratch.mkdir(parents=True, exist_ok=True)

    print("twin source (known geometry "
          f"kL={args.kL} kR={args.kR} b_eff={args.b_eff}) ...", flush=True)
    twin_lines, twin_poses = _twin_session(args.kL, args.kR, args.b_eff)
    (out_dir / "q25_twin_session.csv").write_text(
        "\n".join(twin_lines) + "\n", encoding="utf-8")
    _write_poses_csv(twin_poses, out_dir / "q25_twin_poses.csv")
    twin_base, twin_full = _fit_and_split(
        twin_lines, twin_poses, out_dir, "twin")
    geom = twin_full.get("wheel_geometry", {})
    recovery = {
        "injected": {"kL": args.kL, "kR": args.kR, "b_eff_m": args.b_eff},
        "fitted": {"kL": geom.get("kL"), "kR": geom.get("kR"),
                   "b_eff_m": geom.get("b_eff_m")},
        "lsq_agreement": geom.get("lsq_agreement"),
        "recovered": (
            geom.get("calibrated")
            and abs(geom.get("kL", 0) - args.kL) < 0.002
            and abs(geom.get("kR", 0) - args.kR) < 0.002
            and abs(geom.get("b_eff_m", 0) - args.b_eff)
            / args.b_eff < 0.002),
    }
    (out_dir / "q25_twin_recovery.json").write_text(
        json.dumps(recovery, indent=2) + "\n", encoding="utf-8")
    print(f"  twin recovery: {recovery}", flush=True)
    if not recovery["recovered"]:
        raise SystemExit("twin recovery FAILED: the identification pipeline "
                         "cannot recover known geometry (pipeline bug, not a "
                         "model result)")

    print("oracle source (fll-sim, ~80 sequential WSL runs) ...", flush=True)
    oracle_lines, oracle_poses = _oracle_session(scratch)
    (out_dir / "q25_oracle_session.csv").write_text(
        "\n".join(oracle_lines) + "\n", encoding="utf-8")
    _write_poses_csv(oracle_poses, out_dir / "q25_oracle_poses.csv")
    _write_sheet_csv(
        oracle_poses, out_dir / "q25_oracle_session.csv",
        out_dir / "q25_oracle_sheet.csv")
    oracle_base, oracle_full = _fit_and_split(
        oracle_lines, oracle_poses, out_dir, "oracle")
    print("  armA (scales-only): "
          + json.dumps(oracle_base.get("odometry", {})), flush=True)
    print("  armB (geometry): "
          + json.dumps(oracle_full.get("wheel_geometry", {})), flush=True)
    print(f"wrote {out_dir}", flush=True)


if __name__ == "__main__":
    main()
