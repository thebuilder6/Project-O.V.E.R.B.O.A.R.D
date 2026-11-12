"""Q25 untangle: radii-only vs belief-only (C1 follow-up).

Four arms on the SAME selected samples and SAME oracle traces as C1:
  A: scales-only + truth feedback (C1 baseline)
  R: Ed/Eb kinematics ONLY + truth feedback (radii-only)
  F: scales-only + encoder-belief feedback (belief-only)
  B: Ed/Eb + belief (C1 new)

Reuse: research/results/q25_c1_work/<tag>_candidates.json (selected samples)
and <tag>_oracle.csv (already shifted to mission frame). No CLI re-solve,
no WSL re-drive. Only in-process re-predictions for R/F (+ A/B recomputed
for a consistent 4-way intersection).

Decoupling (research-only, no shipped code changes):
  truth comes from the plant built from the truth twin;
  belief comes from validator.digital_twin (+ wheel_geom/scales/bias)
  patched to the belief twin after construction.
  R = truth B (geom+driftB) + belief A (scales)
  F = truth A (nominal+driftA) + belief B (declared geometry)
A/B twins share identical odometry scales (0.99911/0.81602), so R's belief
scales equal A's; config track differs by 0.09mm (0.11826 vs 0.11817).

Metric: per-arm maxima via compare_pair (audit) + PRIMARY 4-way
intersection (t present in all four twin CSVs) for mean/worst e_pos,
mean e_head, containment. C1 precedent: intersection punishes wider
coverage, so it is the apples-to-apples reading.

Usage:
  python research/q25_untangle.py [--work-dir research/results/q25_c1_work]
    [--session-dir research/results/q25_session] [--out-dir research/results]
"""

from __future__ import annotations

import copy
import csv
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from research.crosscheck.compare_traj import _load_oracle, _load_twin, _oracle_at, _short_way


def _predict(samples, config_data, truth_dict, belief_dict, out_path):
    import overboard.main as cli
    from overboard.models.robot_model import RobotConfig
    from overboard.sysid.digital_twin import DigitalTwinConfig

    twin_truth = DigitalTwinConfig.from_dict(copy.deepcopy(truth_dict))
    robot_cfg = RobotConfig(copy.deepcopy(config_data))
    robot_cfg.apply_sysid_fit(twin_truth)
    validator_cls, robot_config_cls = cli._ensure_jax_classes()
    validator = validator_cls(robot_config_cls(robot_cfg), digital_twin=twin_truth)

    if belief_dict is not truth_dict:
        twin_belief = DigitalTwinConfig.from_dict(copy.deepcopy(belief_dict))
        validator.digital_twin = twin_belief
        validator.digital_twin_wheel_geom = twin_belief.wheel_geometry_tuple()
        try:
            validator.digital_twin_distance_scale = twin_belief.odometry_distance_scale()
            validator.digital_twin_heading_scale = twin_belief.odometry_heading_scale()
            validator.digital_twin_gyro_bias_rad_s = twin_belief.gyro_z_bias_rad_s()
        except Exception:
            pass
        if getattr(validator, "tick_map", None) is not None:
            try:
                validator.tick_map.wheel_geom = validator.digital_twin_wheel_geom
            except Exception:
                pass

    report = validator.validate_trajectory(
        samples, robot_cfg.uncertainties["cof"],
        robot_cfg.uncertainties["torque_headroom"],
        robot_cfg.uncertainties["gear_backlash_m"],
        robot_cfg.uncertainties["track_width_range"],
        robot_cfg.uncertainties["wheel_radius_range"],
        robot_cfg.uncertainties["inertia_kg_m2"])
    if report.get("diverged"):
        return -1
    scored = [dict(s, reachability_envelope=env)
              for s, env in zip(samples, report["reachability"]["envelope"])]
    n = 0
    with open(out_path, "w", newline="", encoding="utf-8") as h:
        w = csv.DictWriter(h, fieldnames=["t", "x", "y", "heading", "tube_radius_m"])
        w.writeheader()
        for s in scored:
            env = s.get("reachability_envelope") or {}
            if not env or env.get("unknown"):
                continue
            x = (env["x_min"] + env["x_max"]) / 2.0
            y = (env["y_min"] + env["y_max"]) / 2.0
            hd = (env["theta_min"] + env["theta_max"]) / 2.0
            tube = math.hypot((env["x_max"] - env["x_min"]) / 2.0,
                              (env["y_max"] - env["y_min"]) / 2.0)
            w.writerow({"t": s["t"], "x": x, "y": y, "heading": hd,
                        "tube_radius_m": tube})
            n += 1
    return n


def _compare(twin_rows, oracle_rows):
    from research.crosscheck.compare_traj import compare_pair
    return compare_pair(twin_rows, oracle_rows)


def _intersection_stats(twins: dict, oracle):
    # twins: arm -> list of rows; intersect on t (exact float from same samples)
    by_t = {}
    for arm, rows in twins.items():
        for r in rows:
            by_t.setdefault(r["t"], {})[arm] = r
    common = [t for t, m in by_t.items() if len(m) == len(twins)]
    common.sort()
    per = {arm: {"e_pos": 0.0, "e_head": 0.0, "contained": 0} for arm in twins}
    n_tubes = len(common)
    for t in common:
        o = _oracle_at(oracle, t)
        for arm in twins:
            s = by_t[t][arm]
            pos = math.hypot(s["x"] - o["x"], s["y"] - o["y"])
            head = abs(_short_way(s["heading"] - o["heading"]))
            per[arm]["e_pos"] = max(per[arm]["e_pos"], pos)
            per[arm]["e_head"] = max(per[arm]["e_head"], head)
            if s["tube"] is not None and pos <= s["tube"]:
                per[arm]["contained"] += 1
    return common, per


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work-dir", default="research/results/q25_c1_work")
    ap.add_argument("--session-dir", default="research/results/q25_session")
    ap.add_argument("--out-dir", default="research/results")
    ap.add_argument("--config", default="examples/fll_choreo.json")
    ap.add_argument("--tags", nargs="*", default=None)
    args = ap.parse_args()

    work = Path(args.work_dir)
    session_dir = Path(args.session_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    uwork = out_dir / "q25_untangle_work"
    uwork.mkdir(parents=True, exist_ok=True)

    armA = json.loads((session_dir / "q25_oracle_armA.json").read_text(encoding="utf-8"))
    armB = json.loads((session_dir / "q25_oracle_armB.json").read_text(encoding="utf-8"))
    config_data = json.loads(Path(args.config).read_text(encoding="utf-8"))
    b_geom = (float(armB["wheel_geometry"]["kL"]),
              float(armB["wheel_geometry"]["kR"]),
              float(armB["wheel_geometry"]["b_eff_m"]))

    cand_files = sorted(work.glob("*_candidates.json"))
    if args.tags:
        cand_files = [c for c in cand_files if c.name[:-len("_candidates.json")] in args.tags]
    print(f"{len(cand_files)} candidate files", flush=True)
    records = []
    t0_all = time.time()
    for cf in cand_files:
        tag = cf.name[:-len("_candidates.json")]
        oracle_path = work / f"{tag}_oracle.csv"
        if not oracle_path.exists():
            # suite tags use mNNN_oracle.csv, examples use example_*_oracle.csv
            print(f"[{tag}] no oracle trace, skip", flush=True)
            continue
        data = json.loads(cf.read_text(encoding="utf-8"))
        idx = data.get("selected")
        cands = data.get("candidates", [])
        if not idx or idx < 1 or idx > len(cands):
            records.append({"tag": tag, "error": "no selected candidate"})
            continue
        samples = cands[idx - 1].get("samples")
        if not samples:
            records.append({"tag": tag, "error": "selected has no samples"})
            continue
        oracle = _load_oracle(oracle_path)
        twins = {}
        counts = {}
        # A: truth A + belief A
        n = _predict(samples, config_data, armA, armA, uwork / f"{tag}_twinA.csv")
        if n <= 0:
            records.append({"tag": tag, "error": "armA diverged"})
            continue
        # B: truth B + belief B
        nB = _predict(samples, config_data, armB, armB, uwork / f"{tag}_twinB.csv")
        if nB <= 0:
            records.append({"tag": tag, "error": "armB diverged"})
            continue
        # R: truth B + belief A
        nR = _predict(samples, config_data, armB, armA, uwork / f"{tag}_twinR.csv")
        if nR <= 0:
            records.append({"tag": tag, "error": "armR diverged"})
            continue
        # F: truth A + belief B
        nF = _predict(samples, config_data, armA, armB,
                      uwork / f"{tag}_twinF.csv")
        if nF <= 0:
            records.append({"tag": tag, "error": "armF diverged"})
            continue
        for arm, fn in (("A", f"{tag}_twinA.csv"), ("B", f"{tag}_twinB.csv"),
                        ("R", f"{tag}_twinR.csv"), ("F", f"{tag}_twinF.csv")):
            twins[arm] = _load_twin(uwork / fn)
            counts[arm] = len(twins[arm])
        per_max = {arm: _compare(twins[arm], oracle) for arm in twins}
        common, per_int = _intersection_stats(twins, oracle)
        rec = {"tag": tag, "n_samples": {k: counts[k] for k in counts},
               "n_intersection": len(common)}
        for arm in ("A", "R", "F", "B"):
            rec[f"{arm}_e_pos_m"] = per_max[arm]["e_pos_m"]
            rec[f"{arm}_e_head_rad"] = per_max[arm]["e_head_rad"]
            rec[f"{arm}_containment"] = per_max[arm]["containment"]
            rec[f"{arm}_e_pos_intersection_m"] = per_int[arm]["e_pos"]
            rec[f"{arm}_e_head_intersection_rad"] = per_int[arm]["e_head"]
            rec[f"{arm}_contained_intersection"] = per_int[arm]["contained"]
        records.append(rec)
        print(f"[{tag}] n_int={len(common)} A {per_int['A']['e_pos']*1000:.1f} "
              f"R {per_int['R']['e_pos']*1000:.1f} F {per_int['F']['e_pos']*1000:.1f} "
              f"B {per_int['B']['e_pos']*1000:.1f} mm", flush=True)

    ok = [r for r in records if "error" not in r]
    def mean(k):
        return sum(r[k] for r in ok) / len(ok) if ok else 0.0
    def worst(k):
        return max((r[k] for r in ok), default=0.0)
    summary = {
        "experiment": "Q25 untangle - radii vs belief",
        "n_missions": len(records),
        "n_compared": len(ok),
        "excluded": [r["tag"] for r in records if "error" in r],
        "B_geom": {"kL": b_geom[0], "kR": b_geom[1], "b_eff_m": b_geom[2]},
        "mean_e_pos_m": {a: mean(f"{a}_e_pos_intersection_m") for a in "ARFB"},
        "worst_e_pos_m": {a: worst(f"{a}_e_pos_intersection_m") for a in "ARFB"},
        "mean_e_head_rad": {a: mean(f"{a}_e_head_intersection_rad") for a in "ARFB"},
        "containment_intersection": {},
        "wall_s": round(time.time() - t0_all, 1),
    }
    # containment on intersection: total contained / total tubes
    tot = sum(r["n_intersection"] for r in ok)
    for a in "ARFB":
        c = sum(r[f"{a}_contained_intersection"] for r in ok)
        summary["containment_intersection"][a] = (c / tot) if tot else None
    summary["containment_note"] = f"intersection tubes={tot}"
    # attribution
    m = summary["mean_e_pos_m"]
    summary["attribution_m"] = {
        "radii_effect_R_minus_A": m["R"] - m["A"],
        "belief_effect_F_minus_A": m["F"] - m["A"],
        "interaction_B_minus_F": m["B"] - m["F"],
        "total_B_minus_A": m["B"] - m["A"],
    }
    (out_dir / "q25_c1_untangle.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    (out_dir / "q25_c1_untangle_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    if summary["excluded"]:
        raise SystemExit(f"STOP-and-report: {summary['excluded']}")


if __name__ == "__main__":
    main()
