"""Q25 component 1 measurement: UMBmark pair vs scales-only (B2).

Selection pass (baseline scales-only fit) through the production CLI, one
selected candidate per mission; the oracle drives that candidate's profile;
arm B re-predicts the SAME samples in-process with the geometry fit. The
comparison therefore isolates the model term: never re-solve, never
re-select.

Metric (registered): per trajectory e_pos/e_head at matched sample instants,
aggregates mean/worst e_pos, mean e_head, tube containment. Primary: mean
e_pos. Arm B lands only if it improves mean e_pos by more than the oracle's
repeatability floor (B1: exactly 0) without worsening worst e_pos or
containment, at a stated cost. A null retires the term (Q15/Q17 discipline).

Usage:
    python research/q25_measure.py --session-dir research/results/q25_session
        --missions research/missions examples --out-dir research/results
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from research.crosscheck.compare_traj import (  # noqa: E402
    _load_oracle, _load_twin, compare_pair)


def _wsl_path(path: Path) -> str:
    text = str(path.resolve()).replace("\\", "/")
    if len(text) > 1 and text[1] == ":":
        return "/mnt/" + text[0].lower() + text[2:]
    return text


def _run_cli(args: list, out_dir: Path, tag: str) -> subprocess.CompletedProcess:
    cmd = [sys.executable, "-m", "overboard.main"] + args
    proc = subprocess.run(cmd, capture_output=True, text=True, cwd=str(ROOT))
    (out_dir / f"cli_{tag}.log").write_text(
        f"$ {' '.join(cmd)}\nreturncode={proc.returncode}\n"
        f"--- stdout ---\n{proc.stdout[-8000:]}\n--- stderr ---\n"
        f"{proc.stderr[-4000:]}", encoding="utf-8")
    return proc


def _validation_json(stdout: str) -> dict:
    for line in stdout.splitlines():
        if line.startswith("##OVERBOARD-VALIDATION##"):
            return json.loads(line[len("##OVERBOARD-VALIDATION##"):].strip())
    return {}


def _budgets(mission_path: Path, out_dir: Path, tag: str,
             sysid_fit: Path, track: float) -> tuple:
    """M1 budgets from a loose-budget validated pass with the fit.

    --sysid-fit needs --validate, so there is no unvalidated fitted pass.
    The loose pass (target 30 s, max 60 s) saturates the duration score and
    solves the shipping set with the fit; T_ref is its fastest converged
    candidate duration and the official pass re-runs with M1 budgets.
    """
    cand = out_dir / f"{tag}_loose.json"
    proc = _run_cli(["-w", str(mission_path), "--validate",
                     "--sysid-fit", str(sysid_fit),
                     "-o", str(out_dir / f"{tag}_loose.traj"),
                     "--target-time", "30.0", "--max-time", "60.0",
                     "--candidates-out", str(cand), "--quiet"],
                    out_dir, f"{tag}_loose")
    if not cand.exists():
        return None, f"loose validated pass failed (rc={proc.returncode})"
    data = json.loads(cand.read_text(encoding="utf-8"))
    converged = [c for c in data.get("candidates", []) if c.get("converged")]
    if not converged:
        return None, "no converged candidate for M1 budget"
    t_ref = min(c["duration_s"] for c in converged
                if c.get("duration_s") is not None)
    return (t_ref, 2.0 * t_ref), ""


def _select(mission_path: Path, out_dir: Path, tag: str, sysid_fit: Path,
            budgets: tuple | None, example: bool) -> tuple:
    """Validated selection pass; returns (samples, selected, budgets)."""
    cand = out_dir / f"{tag}_candidates.json"
    args = ["-w", str(mission_path), "--validate",
            "--sysid-fit", str(sysid_fit),
            "-o", str(out_dir / f"{tag}.traj"),
            "--candidates-out", str(cand), "--quiet"]
    if not example:
        args += ["--target-time", f"{budgets[0]:.6f}",
                 "--max-time", f"{budgets[1]:.6f}"]
    proc = _run_cli(args, out_dir, tag)
    report = _validation_json(proc.stdout)
    if not cand.exists():
        return None, f"no candidates file (rc={proc.returncode})", report
    data = json.loads(cand.read_text(encoding="utf-8"))
    index = data.get("selected")
    cands = data.get("candidates", [])
    if not index or index < 1 or index > len(cands):
        return None, "no selected candidate", report
    chosen = cands[index - 1]
    if not chosen.get("converged") or not chosen.get("samples"):
        return None, "selected candidate has no samples", report
    return chosen["samples"], chosen, report


def _twin_csv(samples: list, path: Path) -> int:
    """Twin prediction: envelope box midpoints + half-diagonal tube."""
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=["t", "x", "y", "heading",
                                "tube_radius_m"])
        writer.writeheader()
        n = 0
        for sample in samples:
            env = sample.get("reachability_envelope") or {}
            if not env or env.get("unknown"):
                continue
            x = (env["x_min"] + env["x_max"]) / 2.0
            y = (env["y_min"] + env["y_max"]) / 2.0
            heading = (env["theta_min"] + env["theta_max"]) / 2.0
            tube = math.hypot((env["x_max"] - env["x_min"]) / 2.0,
                              (env["y_max"] - env["y_min"]) / 2.0)
            writer.writerow({"t": sample["t"], "x": x, "y": y,
                             "heading": heading, "tube_radius_m": tube})
            n += 1
    return n


def _oracle_spec(samples: list, track: float, robot: dict,
                 path: Path) -> tuple:
    """Mission profile as an oracle spec, centered on the empty mat.

    The planner has no obstacle avoidance (KI-061) and this gate checks
    tracking, not model interaction, so the spec clears the mission
    models. The whole profile is translated so its bounding box centers
    on the mat; the translation is returned so the trace can be shifted
    back into the mission frame for the comparison.
    """
    xs = [float(s["x"]) for s in samples]
    ys = [float(s["y"]) for s in samples]
    dx = 1.0 - (min(xs) + max(xs)) / 2.0
    dy = 0.57 - (min(ys) + max(ys)) / 2.0
    spec_samples = []
    for sample in samples:
        vl, vr = float(sample["vl"]), float(sample["vr"])
        spec_samples.append({
            "t": float(sample["t"]), "x": float(sample["x"]) + dx,
            "y": float(sample["y"]) + dy,
            "heading": float(sample["heading"]),
            "vl": vl, "vr": vr, "omega": (vr - vl) / track})
    spec = {"wheelDiameterMm": 56.0, "trackWidthMm": 120.0,
            "beliefTrackWidthMm": track * 1000.0,
            "commandTrackWidthMm": track * 1000.0,
            "clearModels": True,
            "robot": robot, "samples": spec_samples}
    path.write_text(json.dumps(spec), encoding="utf-8")
    return dx, dy


def _oracle_trace(spec_path: Path, trace_path: Path,
                  mode: str = "openloop") -> list:
    cross = _wsl_path(ROOT / "research" / "crosscheck")
    proc = subprocess.run(
        ["wsl", "-d", "Ubuntu", "--", "bash", "-lc",
         f"bash {cross}/run_traj.sh {_wsl_path(spec_path)} "
         f"{_wsl_path(trace_path)} {mode}"],
        capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"oracle run failed: {proc.stderr[-2000:]}")
    with open(trace_path, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _shift_back(trace_path: Path, dx: float, dy: float) -> list:
    """Shift the oracle trace back into the mission frame (the spec went
    out translated so the footprint stays on the empty mat)."""
    with open(trace_path, newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    fieldnames = list(rows[0].keys()) if rows else []
    if abs(dx) > 1e-12 or abs(dy) > 1e-12:
        for row in rows:
            row["true_x_m"] = str(float(row["true_x_m"]) - dx)
            row["true_y_m"] = str(float(row["true_y_m"]) - dy)
        with open(trace_path, "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
    return rows


def _arm_b_predict(samples: list, config_data: dict, arm_b: dict,
                   out_path: Path) -> int:
    """Re-predict the SAME samples with the geometry fit (no re-solve)."""
    import overboard.main as cli
    from overboard.models.robot_model import RobotConfig
    from overboard.sysid.digital_twin import DigitalTwinConfig
    import copy

    twin = DigitalTwinConfig.from_dict(copy.deepcopy(arm_b))
    robot_cfg = RobotConfig(copy.deepcopy(config_data))
    robot_cfg.apply_sysid_fit(twin)
    validator_cls, robot_config_cls = cli._ensure_jax_classes()
    jax_cfg = robot_config_cls(robot_cfg)
    validator = validator_cls(jax_cfg, digital_twin=twin)
    report = validator.validate_trajectory(
        samples, robot_cfg.uncertainties["cof"],
        robot_cfg.uncertainties["torque_headroom"],
        robot_cfg.uncertainties["gear_backlash_m"],
        robot_cfg.uncertainties["track_width_range"],
        robot_cfg.uncertainties["wheel_radius_range"],
        robot_cfg.uncertainties["inertia_kg_m2"])
    if report.get("diverged"):
        return -1
    scored = [dict(sample, reachability_envelope=env)
              for sample, env in zip(samples, report["reachability"]["envelope"])]
    return _twin_csv(scored, out_path)


def _mission_files(suite_dir: Path, examples: list) -> list:
    files = sorted(suite_dir.glob("m*.json"))
    files += [Path(path) for path in examples]
    return files


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session-dir",
                        default="research/results/q25_session")
    parser.add_argument("--suite-dir", default="research/missions")
    parser.add_argument("--examples", nargs="*", default=[
        "examples/example_straight.json", "examples/example_s_curve.json",
        "examples/example_complex_segment.json",
        "examples/example_with_stops.json",
        "examples/example_complex_mission.json",
        "examples/example_complete.json",
        "examples/example_with_events.json",
        "examples/example_mission_first4.json"])
    parser.add_argument("--config", default="examples/fll_choreo.json")
    parser.add_argument("--out-dir", default="research/results")
    args = parser.parse_args()

    session_dir = Path(args.session_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    work = out_dir / "q25_c1_work"
    work.mkdir(parents=True, exist_ok=True)

    arm_a = json.loads((session_dir / "q25_oracle_armA.json").read_text(
        encoding="utf-8"))
    arm_b = json.loads((session_dir / "q25_oracle_armB.json").read_text(
        encoding="utf-8"))
    arm_a_path = session_dir / "q25_oracle_armA.json"
    config_data = json.loads(Path(args.config).read_text(encoding="utf-8"))
    track = float(config_data["robot"]["track_width"])
    # The oracle's body is fll-sim's default base; its firmware believes the
    # declared robot, so the limiter does too (the hardware situation).
    oracle_robot = {"mass": 0.598, "inertia": 0.0012,
                    "track_width": track, "wheel_radius": 0.028,
                    "v_max_rad_s": 22.51, "t_max_nm": 0.18, "gearing": 1.0,
                    "cof": 1.0, "h_cg": 0.05}

    missions = _mission_files(Path(args.suite_dir), args.examples)
    print(f"{len(missions)} missions", flush=True)
    records = []
    start_all = time.time()
    stopped = []
    for mission_path in missions:
        tag = mission_path.stem
        example = mission_path.suffix == ".json" and (
            "example" in str(mission_path))
        t0 = time.time()
        record = {"mission": str(mission_path), "tag": tag}
        if not example:
            budgets, problem = _budgets(mission_path, work, tag,
                                        arm_a_path, track)
            if budgets is None:
                record["error"] = problem
                records.append(record)
                stopped.append(tag)
                continue
            record["budget_s"] = list(budgets)
        else:
            budgets = None
        samples, chosen, report = _select(
            mission_path, work, tag, arm_a_path, budgets, example)
        if samples is None:
            record["error"] = chosen
            records.append(record)
            stopped.append(tag)
            continue
        record["selected_index"] = json.loads(
            (work / f"{tag}_candidates.json").read_text(
                encoding="utf-8")).get("selected")
        record["validation_ok"] = bool(chosen.get("ok"))

        twin_a = work / f"{tag}_twinA.csv"
        n_a = _twin_csv(samples, twin_a)
        if n_a == 0:
            record["error"] = "armA twin has no envelope samples"
            records.append(record)
            stopped.append(tag)
            continue
        spec_path = work / f"{tag}.spec.json"
        trace_path = work / f"{tag}_oracle.csv"
        dx, dy = _oracle_spec(samples, track, oracle_robot, spec_path)
        # Closed loop: the oracle runs the deployed chain on its own
        # encoder odometry (the B1 oracle contract), not the reference.
        oracle_trace = _oracle_trace(spec_path, trace_path,
                                     mode="closedloop")
        oracle_trace = _shift_back(trace_path, dx, dy)

        pair_a = compare_pair(_load_twin(twin_a),
                              _load_oracle(trace_path))
        twin_b = work / f"{tag}_twinB.csv"
        n_b = _arm_b_predict(samples, config_data, arm_b, twin_b)
        if n_b <= 0:
            record["error"] = "armB re-prediction diverged"
            records.append(record)
            stopped.append(tag)
            continue
        pair_b = compare_pair(_load_twin(twin_b),
                              _load_oracle(trace_path))
        record.update({
            "n_samples": n_a,
            "armA_e_pos_m": pair_a["e_pos_m"],
            "armA_e_head_rad": pair_a["e_head_rad"],
            "armA_containment": pair_a["containment"],
            "armB_e_pos_m": pair_b["e_pos_m"],
            "armB_e_head_rad": pair_b["e_head_rad"],
            "armB_containment": pair_b["containment"],
            "wall_s": round(time.time() - t0, 1),
        })
        records.append(record)
        print(f"[{tag}] A e_pos {pair_a['e_pos_m'] * 1000:.2f}mm "
              f"B {pair_b['e_pos_m'] * 1000:.2f}mm "
              f"({record['wall_s']}s)", flush=True)

    ok = [r for r in records if "error" not in r]
    if stopped:
        print(f"STOP: {len(stopped)} missions produced no comparison: "
              f"{stopped}", flush=True)
    summary = {
        "experiment": "Q25 component 1 - UMBmark pair vs scales-only",
        "n_missions": len(records),
        "n_compared": len(ok),
        "excluded": stopped,
        "mean_e_pos_m": {
            "armA": sum(r["armA_e_pos_m"] for r in ok) / len(ok),
            "armB": sum(r["armB_e_pos_m"] for r in ok) / len(ok),
        } if ok else {},
        "worst_e_pos_m": {
            "armA": max((r["armA_e_pos_m"] for r in ok), default=None),
            "armB": max((r["armB_e_pos_m"] for r in ok), default=None),
        } if ok else {},
        "mean_e_head_rad": {
            "armA": sum(r["armA_e_head_rad"] for r in ok) / len(ok),
            "armB": sum(r["armB_e_head_rad"] for r in ok) / len(ok),
        } if ok else {},
        "wall_s": round(time.time() - start_all, 1),
    }
    (out_dir / "q25_c1.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    (out_dir / "q25_c1_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    if stopped:
        raise SystemExit(f"STOP-and-report: {len(stopped)} missions cut")


if __name__ == "__main__":
    main()
