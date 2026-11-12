"""Q25 slip trigger check: stratify the B-arm (full twin) residual by phase.

Question: is the post-component-1/2 residual concentrated in
braking/acceleration phases (TRIGGER Q25-4 slip state) or diffuse (SKIP)?

Population: 4-way intersection instants (t present in all four untangle twin
CSVs), the registered primary population of Q25-C1 untangle (1962 tubes),
B arm primary + F arm for stability. No WSL re-runs: twin CSVs from
research/results/q25_untangle_work, oracle traces + plan commands from
research/results/q25_c1_work (spec.json samples carry vl/vr/omega at the
exact twin instants).

Pre-registered constants (fixed before any error aggregate was computed;
chosen from COMMAND distributions only):
  OMEGA_TURN = 2.0 rad/s  (above the B1 in-place turn rate ~1.5 rad/s;
      isolates sharp yaw phases; covers ~29% of plan samples)
  A_THRESH = 0.5 m/s^2    (longitudinal accel from central differences of
      plan v=(vl+vr)/2; |a|>0.5 covers ~38% of plan samples)
  Dwell (v < 0.05 m/s, ~9% of samples) folds into cruise.
  Precedence: turn > braking > accel > cruise.

Pre-registered verdict gate (TRIGGER needs ALL three):
  1. B-arm (braking+accel) share of total squared e_pos >= 0.60
     while holding <= 0.45 of samples (concentration).
  2. B-arm mean e_pos(braking) >= 2.0 * mean e_pos(cruise) (contrast;
     the B1 repeatability floor is exactly 0, so any error is beyond
     floor - concentration + contrast is the test).
  3. F-arm (braking+accel) share of squared e_pos >= 0.50 (same direction).

Usage:
  python research/q25_stratify.py [--out-dir research/results]
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from research.crosscheck.compare_traj import (  # noqa: E402
    _load_oracle, _load_twin, _oracle_at, _short_way)

# Pre-registered (see docstring).
OMEGA_TURN = 2.0
A_THRESH = 0.5
DWELL_V = 0.05  # below this -> cruise (dwell folds into cruise)
GATE_SHARE_B = 0.60
GATE_SAMPLE_FRAC = 0.45
GATE_CONTRAST = 2.0
GATE_SHARE_F = 0.50

PHASES = ("braking", "accel", "cruise", "turn")


def _phases(spec_samples):
    """Phase label per plan sample index from plan commands (pre-registered)."""
    v = [(s["vl"] + s["vr"]) / 2.0 for s in spec_samples]
    t = [s["t"] for s in spec_samples]
    om = [abs(s["omega"]) for s in spec_samples]
    n = len(spec_samples)
    acc = []
    for i in range(n):
        if n == 1:
            acc.append(0.0)
        elif i == 0:
            dt = t[1] - t[0]
            acc.append((v[1] - v[0]) / dt if dt > 0 else 0.0)
        elif i == n - 1:
            dt = t[-1] - t[-2]
            acc.append((v[-1] - v[-2]) / dt if dt > 0 else 0.0)
        else:
            dt = t[i + 1] - t[i - 1]
            acc.append((v[i + 1] - v[i - 1]) / dt if dt > 0 else 0.0)
    labels = []
    for i in range(n):
        if om[i] > OMEGA_TURN:
            labels.append("turn")
        elif acc[i] < -A_THRESH:
            labels.append("braking")
        elif acc[i] > A_THRESH:
            labels.append("accel")
        else:
            labels.append("cruise")  # includes dwell (v < DWELL_V)
    return labels


def _git(args):
    try:
        return subprocess.run(["git"] + args, capture_output=True, text=True,
                              cwd=str(ROOT)).stdout.strip()
    except Exception:
        return "unknown"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", default="research/results")
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    work = Path("research/results/q25_c1_work")
    uwork = Path("research/results/q25_untangle_work")

    tags = sorted(p.name[:-len("_oracle.csv")] for p in work.glob("*_oracle.csv")
                  if "smoke" not in p.name)
    records = []
    full_tot = {p: {"n": 0, "sum_pos": 0.0, "worst_pos": 0.0,
                    "sum_head": 0.0, "sum_sq": 0.0} for p in PHASES}
    t0 = time.time()
    for tag in tags:
        spec = json.loads((work / f"{tag}.spec.json").read_text(encoding="utf-8"))
        samples = spec["samples"]
        labels = _phases(samples)
        oracle = _load_oracle(work / f"{tag}_oracle.csv")
        twins = {a: _load_twin(uwork / f"{tag}_twin{a}.csv")
                 for a in ("A", "R", "F", "B")}
        common = sorted(set(r["t"] for r in twins["A"])
                        & set(r["t"] for r in twins["R"])
                        & set(r["t"] for r in twins["F"])
                        & set(r["t"] for r in twins["B"]))
        by_twin_t = {a: {r["t"]: r for r in twins[a]} for a in twins}
        spec_lab = {s["t"]: l for s, l in zip(samples, labels)}
        rec = {"tag": tag, "n_intersection": len(common), "B": {}, "F": {}}
        fullB = {p: {"n": 0, "sum_pos": 0.0, "worst_pos": 0.0,
                     "sum_head": 0.0, "sum_sq": 0.0} for p in PHASES}
        for s in twins["B"]:
            o = _oracle_at(oracle, s["t"])
            pos = math.hypot(s["x"] - o["x"], s["y"] - o["y"])
            head = abs(_short_way(s["heading"] - o["heading"]))
            d = fullB[spec_lab[s["t"]]]
            d["n"] += 1
            d["sum_pos"] += pos
            d["worst_pos"] = max(d["worst_pos"], pos)
            d["sum_head"] += head
            d["sum_sq"] += pos * pos
        for arm in ("B", "F"):
            per = {p: {"n": 0, "sum_pos": 0.0, "worst_pos": 0.0,
                       "sum_head": 0.0, "sum_sq": 0.0} for p in PHASES}
            for tt in common:
                s = by_twin_t[arm][tt]
                o = _oracle_at(oracle, tt)
                pos = math.hypot(s["x"] - o["x"], s["y"] - o["y"])
                head = abs(_short_way(s["heading"] - o["heading"]))
                ph = spec_lab[tt]
                d = per[ph]
                d["n"] += 1
                d["sum_pos"] += pos
                d["worst_pos"] = max(d["worst_pos"], pos)
                d["sum_head"] += head
                d["sum_sq"] += pos * pos
            for p in PHASES:
                d = per[p]
                rec[arm][p] = {
                    "n": d["n"],
                    "mean_e_pos_m": d["sum_pos"] / d["n"] if d["n"] else 0.0,
                    "worst_e_pos_m": d["worst_pos"],
                    "mean_e_head_rad": d["sum_head"] / d["n"] if d["n"] else 0.0,
                    "sum_sq": d["sum_sq"],
                }
        records.append(rec)
        for p in PHASES:
            for k in ("n", "sum_pos", "worst_pos", "sum_head", "sum_sq"):
                if k == "worst_pos":
                    full_tot[p][k] = max(full_tot[p][k], fullB[p][k])
                else:
                    full_tot[p][k] += fullB[p][k]
        b = rec["B"]
        print(f"[{tag}] n={rec['n_intersection']} " +
              " ".join(f"{p}:{b[p]['n']}" for p in PHASES), flush=True)

    overall = {}
    for arm in ("B", "F"):
        tot_n = sum(r["n_intersection"] for r in records)
        tot_sq = sum(r[arm][p]["sum_sq"] for r in records for p in PHASES)
        agg = {}
        for p in PHASES:
            n = sum(r[arm][p]["n"] for r in records)
            sump = sum(r[arm][p]["n"] * r[arm][p]["mean_e_pos_m"] for r in records)
            sumh = sum(r[arm][p]["n"] * r[arm][p]["mean_e_head_rad"] for r in records)
            sq = sum(r[arm][p]["sum_sq"] for r in records)
            agg[p] = {
                "n": n,
                "sample_share": n / tot_n if tot_n else 0.0,
                "mean_e_pos_m": sump / n if n else 0.0,
                "worst_e_pos_m": max((r[arm][p]["worst_e_pos_m"] for r in records),
                                     default=0.0),
                "mean_e_head_rad": sumh / n if n else 0.0,
                "sq_share": sq / tot_sq if tot_sq else 0.0,
            }
        overall[arm] = agg

    b, f = overall["B"], overall["F"]
    long_b = b["braking"]["sq_share"] + b["accel"]["sq_share"]
    long_f = f["braking"]["sq_share"] + f["accel"]["sq_share"]
    samp_long_b = b["braking"]["sample_share"] + b["accel"]["sample_share"]
    contrast = (b["braking"]["mean_e_pos_m"] / b["cruise"]["mean_e_pos_m"]
                if b["cruise"]["mean_e_pos_m"] > 0 else float("inf"))
    gate = {
        "longitudinal_sq_share_B": long_b,
        "longitudinal_sample_share_B": samp_long_b,
        "braking_vs_cruise_contrast_B": contrast,
        "longitudinal_sq_share_F": long_f,
        "c1_concentration": long_b >= GATE_SHARE_B and samp_long_b <= GATE_SAMPLE_FRAC,
        "c2_contrast": contrast >= GATE_CONTRAST,
        "c3_stability": long_f >= GATE_SHARE_F,
    }
    gate["trigger_q25_4"] = gate["c1_concentration"] and gate["c2_contrast"] \
        and gate["c3_stability"]
    verdict = "TRIGGER Q25-4" if gate["trigger_q25_4"] else "SKIP Q25-4"

    full_n = sum(full_tot[p]["n"] for p in PHASES)
    full_sq = sum(full_tot[p]["sum_sq"] for p in PHASES)
    full_set_B = {}
    for p in PHASES:
        d = full_tot[p]
        full_set_B[p] = {
            "n": d["n"],
            "sample_share": d["n"] / full_n if full_n else 0.0,
            "mean_e_pos_m": d["sum_pos"] / d["n"] if d["n"] else 0.0,
            "worst_e_pos_m": d["worst_pos"],
            "mean_e_head_rad": d["sum_head"] / d["n"] if d["n"] else 0.0,
            "sq_share": d["sum_sq"] / full_sq if full_sq else 0.0,
        }

    summary = {
        "experiment": "Q25 slip trigger check - residual stratification by phase",
        "n_missions": len(records),
        "n_intersection_tubes": sum(r["n_intersection"] for r in records),
        "thresholds": {"omega_turn_rad_s": OMEGA_TURN, "a_thresh_m_s2": A_THRESH,
                       "dwell_v_m_s": DWELL_V,
                       "precedence": "turn > braking > accel > cruise"},
        "gate": gate,
        "gate_thresholds": {"share_B": GATE_SHARE_B,
                            "sample_frac": GATE_SAMPLE_FRAC,
                            "contrast": GATE_CONTRAST, "share_F": GATE_SHARE_F},
        "overall": overall,
        "full_set_B": full_set_B,
        "full_set_B_tubes": full_n,
        "verdict": verdict,
        "wall_s": round(time.time() - t0, 1),
        "tree_head": _git(["rev-parse", "HEAD"]),
        "reproduce": "python research/q25_stratify.py --out-dir research/results",
    }
    (out_dir / "q25_stratify.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    (out_dir / "q25_stratify_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    for arm in ("B", "F"):
        print(f"--- arm {arm} ---")
        for p in PHASES:
            d = overall[arm][p]
            print(f"{p:8s} n={d['n']:5d} ({d['sample_share']*100:5.1f}%) "
                  f"mean_pos={d['mean_e_pos_m']*1000:8.1f}mm "
                  f"worst={d['worst_e_pos_m']*1000:8.1f}mm "
                  f"mean_head={d['mean_e_head_rad']:.4f} "
                  f"sq_share={d['sq_share']*100:5.1f}%")
    print(f"longitudinal sq share B={long_b:.3f} (samples {samp_long_b:.3f}), "
          f"contrast braking/cruise={contrast:.2f}, F share={long_f:.3f}")
    fb = full_set_B
    print(f"full-set B ({full_n} tubes): " +
          ", ".join(f"{p} sq={fb[p]['sq_share']:.3f} on {fb[p]['sample_share']:.3f}"
                    for p in PHASES))
    print("verdict:", verdict)


if __name__ == "__main__":
    main()
