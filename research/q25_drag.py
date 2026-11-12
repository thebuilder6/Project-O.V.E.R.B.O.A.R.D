"""Q25 drag before/after: B vs B+drag on same 40 + RQ-B coast check.

Reuses C1 samples + oracle traces (no new WSL). B+drag twin is armB with
the coast-down drag section injected (coulomb 3.069, viscous 0).
Metric: per-arm maxima + 2-way intersection (B and B+drag must both predict).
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

from research.crosscheck.compare_traj import _load_oracle, _load_twin, compare_pair, _oracle_at, _short_way


def _predict(samples, config_data, twin_dict, out_path):
    import overboard.main as cli
    from overboard.models.robot_model import RobotConfig
    from overboard.sysid.digital_twin import DigitalTwinConfig
    twin = DigitalTwinConfig.from_dict(copy.deepcopy(twin_dict))
    robot_cfg = RobotConfig(copy.deepcopy(config_data))
    robot_cfg.apply_sysid_fit(twin)
    validator_cls, robot_config_cls = cli._ensure_jax_classes()
    validator = validator_cls(robot_config_cls(robot_cfg), digital_twin=twin)
    report = validator.validate_trajectory(
        samples, robot_cfg.uncertainties["cof"],
        robot_cfg.uncertainties["torque_headroom"],
        robot_cfg.uncertainties["gear_backlash_m"],
        robot_cfg.uncertainties["track_width_range"],
        robot_cfg.uncertainties["wheel_radius_range"],
        robot_cfg.uncertainties["inertia_kg_m2"])
    if report.get("diverged"):
        return -1
    n = 0
    with open(out_path, "w", newline="", encoding="utf-8") as h:
        w = csv.DictWriter(h, fieldnames=["t", "x", "y", "heading", "tube_radius_m"])
        w.writeheader()
        for s, env in zip(samples, report["reachability"]["envelope"]):
            env = env or {}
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


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", default="research/results/q25_c1_work")
    ap.add_argument("--session-dir", default="research/results/q25_session")
    ap.add_argument("--out-dir", default="research/results")
    ap.add_argument("--config", default="examples/fll_choreo.json")
    args = ap.parse_args()
    work, session_dir, out_dir = Path(args.work_dir), Path(args.session_dir), Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dwork = out_dir / "q25_drag_work"
    dwork.mkdir(parents=True, exist_ok=True)
    armB = json.loads((session_dir / "q25_oracle_armB.json").read_text(encoding="utf-8"))
    armBd = json.loads((session_dir / "q25_oracle_armB_drag.json").read_text(encoding="utf-8"))
    config_data = json.loads(Path(args.config).read_text(encoding="utf-8"))
    cand_files = sorted(work.glob("*_candidates.json"))
    recs = []
    t0 = time.time()
    for cf in cand_files:
        tag = cf.name[:-len("_candidates.json")]
        if tag == "smoke":
            continue
        op = work / f"{tag}_oracle.csv"
        if not op.exists():
            continue
        data = json.loads(cf.read_text(encoding="utf-8"))
        idx = data.get("selected")
        cands = data.get("candidates", [])
        if not idx or idx < 1 or idx > len(cands):
            recs.append({"tag": tag, "error": "no selected"})
            continue
        samples = cands[idx - 1].get("samples")
        if not samples:
            recs.append({"tag": tag, "error": "no samples"})
            continue
        oracle = _load_oracle(op)
        n1 = _predict(samples, config_data, armB, dwork / f"{tag}_B.csv")
        n2 = _predict(samples, config_data, armBd, dwork / f"{tag}_Bd.csv")
        if n1 <= 0 or n2 <= 0:
            recs.append({"tag": tag, "error": f"diverged B={n1} Bd={n2}"})
            continue
        tB = _load_twin(dwork / f"{tag}_B.csv")
        tBd = _load_twin(dwork / f"{tag}_Bd.csv")
        pB = compare_pair(tB, oracle)
        pBd = compare_pair(tBd, oracle)
        # 2-way intersection
        by_t = {}
        for r in tB:
            by_t.setdefault(r["t"], {})["B"] = r
        for r in tBd:
            by_t.setdefault(r["t"], {})["Bd"] = r
        common = sorted([t for t, m in by_t.items() if len(m) == 2])
        per = {"B": {"e": 0.0, "h": 0.0, "c": 0}, "Bd": {"e": 0.0, "h": 0.0, "c": 0}}
        for t in common:
            o = _oracle_at(oracle, t)
            for arm, rows in (("B", tB), ("Bd", tBd)):
                s = by_t[t][arm]
                pos = math.hypot(s["x"] - o["x"], s["y"] - o["y"])
                head = abs(_short_way(s["heading"] - o["heading"]))
                per[arm]["e"] = max(per[arm]["e"], pos)
                per[arm]["h"] = max(per[arm]["h"], head)
                if s["tube"] is not None and pos <= s["tube"]:
                    per[arm]["c"] += 1
        recs.append({"tag": tag, "n_B": n1, "n_Bd": n2, "n_int": len(common),
                     "B_e": pB["e_pos_m"], "Bd_e": pBd["e_pos_m"],
                     "B_eh": pB["e_head_rad"], "Bd_eh": pBd["e_head_rad"],
                     "B_cont": pB["containment"], "Bd_cont": pBd["containment"],
                     "B_e_int": per["B"]["e"], "Bd_e_int": per["Bd"]["e"],
                     "B_h_int": per["B"]["h"], "Bd_h_int": per["Bd"]["h"],
                     "B_c_int": per["B"]["c"], "Bd_c_int": per["Bd"]["c"]})
        print(f"[{tag}] B {per['B']['e']*1000:.1f} Bd {per['Bd']['e']*1000:.1f} mm", flush=True)
    ok = [r for r in recs if "error" not in r]
    def mean(k): return sum(r[k] for r in ok)/len(ok) if ok else 0
    tot = sum(r["n_int"] for r in ok)
    summary = {
        "experiment": "Q25 drag - B vs B+drag",
        "n_missions": len(recs), "n_compared": len(ok),
        "excluded": [r["tag"] for r in recs if "error" in r],
        "drag": armBd.get("drag"),
        "mean_e_pos_m": {"B": mean("B_e_int"), "Bd": mean("Bd_e_int")},
        "worst_e_pos_m": {"B": max((r["B_e_int"] for r in ok), default=0),
                          "Bd": max((r["Bd_e_int"] for r in ok), default=0)},
        "mean_e_head_rad": {"B": mean("B_h_int"), "Bd": mean("Bd_h_int")},
        "containment_intersection": {
            "B": sum(r["B_c_int"] for r in ok)/tot if tot else None,
            "Bd": sum(r["Bd_c_int"] for r in ok)/tot if tot else None},
        "containment_note": f"intersection tubes={tot} (2-way)",
        "delta_Bd_minus_B_m": mean("Bd_e_int") - mean("B_e_int") if ok else 0,
        "wall_s": round(time.time()-t0, 1),
    }
    (out_dir/"q25_c2_drag.jsonl").write_text("".join(json.dumps(r)+"\n" for r in recs), encoding="utf-8")
    (out_dir/"q25_c2_drag_summary.json").write_text(json.dumps(summary,indent=2)+"\n", encoding="utf-8")
    print(json.dumps(summary,indent=2))


if __name__ == "__main__":
    main()
