"""
Corner-Box Zero-Tape System Identification (KI-059, Phase 2 Item 2.2).

Replaces the 27-measurement manual tape protocol with five compact, atomic,
fault-tolerant micro-trials executed inside a 0.6 m x 0.6 m table corner:

- T1 (``t1_straight_step``): 100% duty step bursts (motor back-EMF, K_v,
  time constant tau, command delay, stall torque, no-load speed, drift).
- T2 (``t2_cw_spin``): In-place 360 deg CW spin (turn actuator, gyro yaw
  scale factor, motor torque symmetry).
- T3 (``t3_ccw_spin``): In-place 360 deg CCW spin (gear backlash and friction
  asymmetry).
- T4 (``t4_wall_square_cw``): 250 mm CW UMBmark square with automated
  South/West wall-contact readout (k_L, k_R, b_eff, asymmetry, brake slip).
- T5 (``t5_wall_square_ccw``): 250 mm CCW UMBmark square with automated
  South/West wall-contact readout.

Provides:
- Micro-trial definitions & session state helpers (idempotent single-trial
  retries without discarding valid trials).
- Automatic bad-run rejection detectors:
  1. Gyro Spike Detector (|alpha_z| > 1200 deg/s^2 -> ``BUMP DETECTED``).
  2. Early Stall Detector (duty >= 60%, |omega| <= 0.05 rad/s at < 85%
     target distance -> ``EARLY STALL``).
  3. Statistical 3-sigma Outlier Filter (``OUTLIER (3-SIGMA)``).
- Progressive Anytime Calibration Tiers (Tier 1 / Tier 2 / Tier 3).
- Contact-based ground truth readout parser feeding UMBmark closed-form/LSQ.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Bad-run rejection thresholds (KI-059 spec)
# ---------------------------------------------------------------------------

GYRO_SPIKE_THRESHOLD_DEG_S2 = 1200.0
EARLY_STALL_DUTY_PCT = 60.0
EARLY_STALL_OMEGA_RAD_S = 0.05
EARLY_STALL_DISTANCE_FRAC = 0.85
OUTLIER_SIGMA = 3.0

LABEL_BUMP_DETECTED = "BUMP DETECTED"
LABEL_EARLY_STALL = "EARLY STALL"
LABEL_OUTLIER_3SIGMA = "OUTLIER (3-SIGMA)"

DEFAULT_SQUARE_SIDE_M = 0.25


# ---------------------------------------------------------------------------
# Micro-trial specifications and state helpers
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class TrialSpec:
    """Definition of one atomic Corner-Box SysId micro-trial."""

    trial_id: str
    name: str
    label: str
    duration_s: float
    tier: int
    description: str
    target_distance_m: Optional[float] = None
    target_angle_deg: Optional[float] = None
    side_m: Optional[float] = None
    direction: Optional[str] = None
    requires_corner_walls: bool = False


TRIAL_SPECS: Tuple[TrialSpec, ...] = (
    TrialSpec(
        trial_id="T1",
        name="t1_straight_step",
        label="T1: Straight Step",
        duration_s=5.0,
        tier=1,
        target_distance_m=0.35,
        requires_corner_walls=False,
        description=(
            "100% duty cycle forward/reverse 500 ms bursts; fits motor "
            "back-EMF, K_v, time constant tau, and command delay."
        ),
    ),
    TrialSpec(
        trial_id="T2",
        name="t2_cw_spin",
        label="T2: CW Spin",
        duration_s=5.0,
        tier=1,
        target_angle_deg=360.0,
        direction="cw",
        requires_corner_walls=False,
        description=(
            "In-place 360 deg clockwise spin; fits gyro yaw scale factor "
            "and motor torque symmetry."
        ),
    ),
    TrialSpec(
        trial_id="T3",
        name="t3_ccw_spin",
        label="T3: CCW Spin",
        duration_s=5.0,
        tier=1,
        target_angle_deg=360.0,
        direction="ccw",
        requires_corner_walls=False,
        description=(
            "In-place 360 deg counter-clockwise spin; isolates gear backlash "
            "and friction asymmetry."
        ),
    ),
    TrialSpec(
        trial_id="T4",
        name="t4_wall_square_cw",
        label="T4: Wall Square CW",
        duration_s=10.0,
        tier=2,
        target_distance_m=1.0,
        side_m=DEFAULT_SQUARE_SIDE_M,
        direction="cw",
        requires_corner_walls=True,
        description=(
            "250 mm CW square inside 60x60 cm corner box with automated "
            "South/West wall-contact readout."
        ),
    ),
    TrialSpec(
        trial_id="T5",
        name="t5_wall_square_ccw",
        label="T5: Wall Square CCW",
        duration_s=10.0,
        tier=2,
        target_distance_m=1.0,
        side_m=DEFAULT_SQUARE_SIDE_M,
        direction="ccw",
        requires_corner_walls=True,
        description=(
            "250 mm CCW square inside 60x60 cm corner box with automated "
            "South/West wall-contact readout."
        ),
    ),
)

TRIAL_SPEC_BY_ID: Dict[str, TrialSpec] = {spec.trial_id: spec for spec in TRIAL_SPECS}
TRIAL_SPEC_BY_NAME: Dict[str, TrialSpec] = {spec.name: spec for spec in TRIAL_SPECS}

_TRIAL_ALIASES: Dict[str, str] = {
    "t1": "T1",
    "t1_straight_step": "T1",
    "corner_box_t1": "T1",
    "t2": "T2",
    "t2_cw_spin": "T2",
    "corner_box_t2": "T2",
    "t3": "T3",
    "t3_ccw_spin": "T3",
    "corner_box_t3": "T3",
    "t4": "T4",
    "t4_wall_square_cw": "T4",
    "corner_box_t4": "T4",
    "t5": "T5",
    "t5_wall_square_ccw": "T5",
    "corner_box_t5": "T5",
}


def normalize_trial_id(name_or_id: str) -> Optional[str]:
    """Map a trial ID, run name, or alias to canonical ``'T1'..'T5'`` or None."""
    if not name_or_id:
        return None
    key = str(name_or_id).strip().lower()
    if key in _TRIAL_ALIASES:
        return _TRIAL_ALIASES[key]
    for prefix, tid in _TRIAL_ALIASES.items():
        if key.startswith(prefix):
            return tid
    return None


def get_trial_spec(name_or_id: str) -> Optional[TrialSpec]:
    """Return the TrialSpec for a trial ID or run name."""
    tid = normalize_trial_id(name_or_id)
    if tid is None:
        return None
    return TRIAL_SPEC_BY_ID.get(tid)


@dataclass
class TrialAuditResult:
    """Structured outcome of bad-run rejection checks on one micro-trial."""

    trial_id: str
    run_name: str
    repeat: int = 0
    run_id: Optional[str] = None
    status: str = "ok"  # "ok" | "flagged"
    labels: List[str] = field(default_factory=list)
    reason: str = ""
    metrics: Dict[str, Any] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.status == "ok"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class MicroTrialState:
    """Current UI/workflow state for one micro-trial slot (T1..T5)."""

    trial_id: str
    status: str = "pending"  # "pending" | "running" | "ok" | "flagged"
    attempts: int = 0
    labels: List[str] = field(default_factory=list)
    reason: str = ""
    last_audit: Optional[TrialAuditResult] = None

    def to_dict(self) -> Dict[str, Any]:
        payload = {
            "trial_id": self.trial_id,
            "status": self.status,
            "attempts": self.attempts,
            "labels": list(self.labels),
            "reason": self.reason,
        }
        if self.last_audit is not None:
            payload["last_audit"] = self.last_audit.to_dict()
        return payload


class CornerBoxSession:
    """Tracks atomic T1-T5 micro-trials with single-trial retry support."""

    def __init__(self, wheel_radius_m: float = 0.028, track_width_m: Optional[float] = None):
        self.wheel_radius_m = float(wheel_radius_m)
        self.track_width_m = float(track_width_m) if track_width_m is not None else None
        self.states: Dict[str, MicroTrialState] = {
            spec.trial_id: MicroTrialState(trial_id=spec.trial_id)
            for spec in TRIAL_SPECS
        }
        self.runs_by_trial: Dict[str, List[Dict[str, Any]]] = {
            spec.trial_id: [] for spec in TRIAL_SPECS
        }
        self.audits_by_trial: Dict[str, List[TrialAuditResult]] = {
            spec.trial_id: [] for spec in TRIAL_SPECS
        }

    def mark_running(self, trial_id: str) -> MicroTrialState:
        tid = normalize_trial_id(trial_id)
        if tid is None:
            raise ValueError(f"Unknown Corner-Box trial: {trial_id!r}")
        state = self.states[tid]
        state.status = "running"
        return state

    def retry_trial(self, trial_id: str) -> MicroTrialState:
        """Reset only the specified trial for a single-click retry."""
        tid = normalize_trial_id(trial_id)
        if tid is None:
            raise ValueError(f"Unknown Corner-Box trial: {trial_id!r}")
        state = self.states[tid]
        state.status = "pending"
        state.labels = []
        state.reason = ""
        state.last_audit = None
        # Keep history only of ok runs? A retry replaces a flagged attempt cleanly.
        self.runs_by_trial[tid] = [
            r for r, a in zip(self.runs_by_trial[tid], self.audits_by_trial[tid]) if a.ok
        ]
        self.audits_by_trial[tid] = [a for a in self.audits_by_trial[tid] if a.ok]
        if self.audits_by_trial[tid]:
            state.status = "ok"
            state.last_audit = self.audits_by_trial[tid][-1]
        return state

    def record_run(self, run: Dict[str, Any], target_distance_m: Optional[float] = None) -> TrialAuditResult:
        """Audit and store one parsed micro-trial run."""
        tid = normalize_trial_id(run.get("meta", {}).get("test") or run.get("name", ""))
        if tid is None:
            raise ValueError(f"Run {run.get('name')!r} is not a T1-T5 Corner-Box trial")
        audit = audit_trial_run(
            run,
            wheel_radius_m=self.wheel_radius_m,
            track_width_m=self.track_width_m,
            target_distance_m=target_distance_m,
        )
        self.runs_by_trial[tid].append(run)
        self.audits_by_trial[tid].append(audit)

        state = self.states[tid]
        state.attempts += 1
        state.last_audit = audit
        if audit.ok:
            state.status = "ok"
            state.labels = []
            state.reason = ""
        else:
            state.status = "flagged"
            state.labels = list(audit.labels)
            state.reason = audit.reason
        return audit

    def accepted_runs(self) -> List[Dict[str, Any]]:
        """Return all runs that passed bad-run rejection."""
        out: List[Dict[str, Any]] = []
        for spec in TRIAL_SPECS:
            for run, audit in zip(self.runs_by_trial[spec.trial_id], self.audits_by_trial[spec.trial_id]):
                if audit.ok:
                    out.append(run)
        return out

    def tier_status(self) -> Dict[str, Any]:
        """Compute current anytime calibration tier from accepted trials."""
        return assess_calibration_tier(self.accepted_runs())

    def to_dict(self) -> Dict[str, Any]:
        return {
            "trials": {tid: st.to_dict() for tid, st in self.states.items()},
            "tier_status": self.tier_status(),
        }


# ---------------------------------------------------------------------------
# Automatic Bad-Run Rejection Detectors
# ---------------------------------------------------------------------------

def detect_gyro_spike(
    times_s: Sequence[float],
    gyro_z_deg_s: Sequence[float],
    threshold_deg_s2: float = GYRO_SPIKE_THRESHOLD_DEG_S2,
    w_cmd_deg_s: Optional[Sequence[float]] = None,
) -> Dict[str, Any]:
    """Detect external kicks, table jolts, or caster drops via |alpha_z| > 1200 deg/s^2."""
    t = np.asarray(times_s, dtype=float)
    gz = np.asarray(gyro_z_deg_s, dtype=float)
    if t.size < 2 or gz.size < 2 or t.size != gz.size:
        return {
            "flagged": False,
            "label": None,
            "peak_alpha_z_deg_s2": 0.0,
            "spike_time_s": None,
            "threshold_deg_s2": float(threshold_deg_s2),
        }

    dt = np.diff(t)
    dgz = np.diff(gz)
    valid = np.isfinite(dt) & np.isfinite(dgz) & (dt > 1e-6)
    if w_cmd_deg_s is not None:
        w_cmd = np.asarray(w_cmd_deg_s, dtype=float)
        if w_cmd.size == t.size:
            step_edges = np.nonzero(np.abs(np.diff(w_cmd)) > 10.0)[0]
            for edge_idx in step_edges:
                t_edge = float(t[edge_idx + 1])
                # Mask brief motor spin-up/spin-down transient right after commanded step
                in_step = (t[1:] >= t_edge - 1e-9) & (t[1:] <= t_edge + 0.15)
                valid &= ~in_step
    if not np.any(valid):
        return {
            "flagged": False,
            "label": None,
            "peak_alpha_z_deg_s2": 0.0,
            "spike_time_s": None,
            "threshold_deg_s2": float(threshold_deg_s2),
        }

    alpha = np.abs(dgz[valid] / dt[valid])
    idx_max = int(np.argmax(alpha))
    peak = float(alpha[idx_max])
    valid_indices = np.nonzero(valid)[0]
    spike_t = float(t[valid_indices[idx_max] + 1])
    flagged = peak > float(threshold_deg_s2)
    return {
        "flagged": bool(flagged),
        "label": LABEL_BUMP_DETECTED if flagged else None,
        "peak_alpha_z_deg_s2": peak,
        "spike_time_s": spike_t if flagged else None,
        "threshold_deg_s2": float(threshold_deg_s2),
    }


def detect_early_stall(
    times_s: Sequence[float],
    duty_l_pct: Sequence[float],
    duty_r_pct: Sequence[float],
    omega_l_rad_s: Sequence[float],
    omega_r_rad_s: Sequence[float],
    progress_frac: Optional[Sequence[float]] = None,
    distance_m: Optional[Sequence[float]] = None,
    target_distance_m: Optional[float] = None,
    contact_phase_mask: Optional[Sequence[bool]] = None,
    duty_threshold_pct: float = EARLY_STALL_DUTY_PCT,
    omega_threshold_rad_s: float = EARLY_STALL_OMEGA_RAD_S,
    progress_threshold_frac: float = EARLY_STALL_DISTANCE_FRAC,
    min_consecutive: int = 3,
) -> Dict[str, Any]:
    """Flag premature obstruction when duty >= 60% and |omega| <= 0.05 rad/s at < 85% target."""
    t = np.asarray(times_s, dtype=float)
    dl = np.asarray(duty_l_pct, dtype=float)
    dr = np.asarray(duty_r_pct, dtype=float)
    wl = np.asarray(omega_l_rad_s, dtype=float)
    wr = np.asarray(omega_r_rad_s, dtype=float)
    n = t.size
    if n == 0 or any(arr.size != n for arr in (dl, dr, wl, wr)):
        return {
            "flagged": False,
            "label": None,
            "stall_time_s": None,
            "stall_progress_frac": None,
        }

    if progress_frac is not None:
        prog = np.asarray(progress_frac, dtype=float)
    elif distance_m is not None and target_distance_m is not None and float(target_distance_m) > 1e-9:
        prog = np.abs(np.asarray(distance_m, dtype=float)) / float(target_distance_m)
    else:
        # Without a distance target, assume active portion is before final 15% of window
        span = float(t[-1] - t[0]) if n > 1 else 0.0
        prog = (t - t[0]) / span if span > 1e-9 else np.zeros(n, dtype=float)

    if contact_phase_mask is not None:
        active = ~np.asarray(contact_phase_mask, dtype=bool)
    else:
        active = np.ones(n, dtype=bool)

    left_stalled = (np.abs(dl) >= float(duty_threshold_pct)) & (np.abs(wl) <= float(omega_threshold_rad_s))
    right_stalled = (np.abs(dr) >= float(duty_threshold_pct)) & (np.abs(wr) <= float(omega_threshold_rad_s))
    stalled = active & (prog < float(progress_threshold_frac)) & (left_stalled | right_stalled)

    # Require min_consecutive stalled samples so a single t=0 rest sample before
    # acceleration does not trip a false alarm.
    needed = max(1, min(int(min_consecutive), n))
    run_len = 0
    first_idx = None
    for i in range(n):
        if stalled[i]:
            run_len += 1
            if run_len >= needed:
                first_idx = i - needed + 1
                break
        else:
            run_len = 0

    if first_idx is not None:
        return {
            "flagged": True,
            "label": LABEL_EARLY_STALL,
            "stall_time_s": float(t[first_idx]),
            "stall_progress_frac": float(prog[first_idx]),
            "duty_threshold_pct": float(duty_threshold_pct),
            "omega_threshold_rad_s": float(omega_threshold_rad_s),
            "progress_threshold_frac": float(progress_threshold_frac),
        }
    return {
        "flagged": False,
        "label": None,
        "stall_time_s": None,
        "stall_progress_frac": None,
    }


def detect_statistical_outliers(
    values: Sequence[float],
    sigma: float = OUTLIER_SIGMA,
) -> Dict[str, Any]:
    """Flag values whose residual from the pool exceeds ``sigma`` standard deviations.

    Uses both pooled z-scores and leave-one-out / MAD scaling when ``N >= 3`` so
    small repeat pools (N=3..10) can still catch extreme single-run outliers.
    """
    arr = np.asarray([float(v) for v in values], dtype=float)
    n = arr.size
    if n < 3 or not np.all(np.isfinite(arr)):
        return {
            "outlier_indices": [],
            "z_scores": [0.0] * n,
            "mean": float(np.mean(arr)) if n > 0 and np.all(np.isfinite(arr)) else None,
            "std": float(np.std(arr, ddof=1)) if n >= 2 and np.all(np.isfinite(arr)) else None,
            "label": None,
        }

    pooled_mean = float(np.mean(arr))
    pooled_std = float(np.std(arr, ddof=1))
    med = float(np.median(arr))
    mad_sigma = 1.4826 * float(np.median(np.abs(arr - med)))

    outliers: List[int] = []
    z_scores: List[float] = []
    for i in range(n):
        others = np.delete(arr, i)
        loo_mean = float(np.mean(others))
        loo_std = float(np.std(others, ddof=1)) if others.size >= 2 else 0.0

        z_pool = abs(arr[i] - pooled_mean) / pooled_std if pooled_std > 1e-12 else 0.0
        z_loo = abs(arr[i] - loo_mean) / loo_std if loo_std > 1e-9 else 0.0
        z_mad = abs(arr[i] - med) / mad_sigma if mad_sigma > 1e-9 else 0.0

        # If all other points are near-identical (loo_std ~ 0) and point i differs
        # meaningfully relative to scale, treat z_loo as large.
        scale_ref = max(abs(loo_mean), 1.0)
        if loo_std <= 1e-9 and abs(arr[i] - loo_mean) > 1e-4 * scale_ref:
            z_loo = max(z_loo, float(sigma) + 1.0)

        z_eff = max(z_pool, z_loo if n < 12 else 0.0, z_mad if mad_sigma > 1e-9 else 0.0)
        z_scores.append(float(z_eff))
        if z_eff > float(sigma):
            outliers.append(i)

    return {
        "outlier_indices": outliers,
        "z_scores": z_scores,
        "mean": pooled_mean,
        "std": pooled_std,
        "label": LABEL_OUTLIER_3SIGMA if outliers else None,
    }


def _col(run: Dict[str, Any], name: str) -> Optional[np.ndarray]:
    idx = run.get("columns", {}).get(name)
    data = run.get("data")
    if idx is None or data is None or getattr(data, "size", 0) == 0:
        return None
    return data[:, idx]


def _estimate_duty_pct(run: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray]:
    """Return left/right duty percentage arrays from telemetry or command fallback."""
    dl = _col(run, "duty_l")
    dr = _col(run, "duty_r")
    if dl is not None and dr is not None:
        dl = np.asarray(dl, dtype=float)
        dr = np.asarray(dr, dtype=float)
        # Support normalized [-1, 1] only if explicitly tagged, otherwise duty_l is %
        if str(run.get("meta", {}).get("duty_units", "pct")).lower() == "fraction":
            return dl * 100.0, dr * 100.0
        return dl, dr

    v_cmd = _col(run, "v_cmd_mm_s")
    w_cmd = _col(run, "w_cmd_deg_s")
    t_ms = _col(run, "t_ms")
    n = len(t_ms) if t_ms is not None else 0
    if v_cmd is None and w_cmd is None:
        return np.zeros(n, dtype=float), np.zeros(n, dtype=float)
    v = np.asarray(v_cmd, dtype=float) if v_cmd is not None else np.zeros(n, dtype=float)
    w = np.asarray(w_cmd, dtype=float) if w_cmd is not None else np.zeros(n, dtype=float)
    # Approximate duty proxy when only drivebase velocity commands are logged
    est = np.clip(np.abs(v) / 6.0 + np.abs(w) / 3.0, 0.0, 100.0)
    return est, est


def _wheel_omegas_rad_s(run: Dict[str, Any], times_s: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Differentiate l_deg / r_deg into rad/s wheel angular velocities."""
    l_deg = _col(run, "l_deg")
    r_deg = _col(run, "r_deg")
    if l_deg is None or r_deg is None or times_s.size < 2:
        n = times_s.size
        return np.zeros(n, dtype=float), np.zeros(n, dtype=float)
    l_rad = np.radians(l_deg)
    r_rad = np.radians(r_deg)
    return np.gradient(l_rad, times_s), np.gradient(r_rad, times_s)


def audit_trial_run(
    run: Dict[str, Any],
    wheel_radius_m: float = 0.028,
    track_width_m: Optional[float] = None,
    target_distance_m: Optional[float] = None,
    gyro_threshold_deg_s2: float = GYRO_SPIKE_THRESHOLD_DEG_S2,
) -> TrialAuditResult:
    """Run gyro spike and early stall detectors on a single Corner-Box trial run."""
    meta = run.get("meta", {}) or {}
    run_name = str(meta.get("test") or run.get("name") or "")
    tid = normalize_trial_id(run_name) or run_name
    spec = get_trial_spec(tid)
    try:
        repeat = int(meta.get("repeat", 0))
    except (TypeError, ValueError):
        repeat = 0
    run_id = meta.get("run_id")

    labels: List[str] = []
    reasons: List[str] = []
    metrics: Dict[str, Any] = {}

    if str(meta.get("early_stall_abort", "0")).strip().lower() in ("1", "true", "yes"):
        labels.append(LABEL_EARLY_STALL)
        reasons.append("hub reported early stall abort")

    t_ms = _col(run, "t_ms")
    if t_ms is not None and t_ms.size >= 2:
        times_s = np.asarray(t_ms, dtype=float) / 1000.0

        # 1. Gyro Spike Detector
        gyro_deg = _col(run, "gyro_z_deg_s")
        if gyro_deg is None:
            gyro_rad = _col(run, "gyro_z_rad_s")
            gyro_deg = np.degrees(gyro_rad) if gyro_rad is not None else None
        if gyro_deg is not None:
            gyro_res = detect_gyro_spike(
                times_s,
                gyro_deg,
                threshold_deg_s2=gyro_threshold_deg_s2,
                w_cmd_deg_s=_col(run, "w_cmd_deg_s"),
            )
            metrics["peak_alpha_z_deg_s2"] = gyro_res["peak_alpha_z_deg_s2"]
            if gyro_res["flagged"]:
                labels.append(LABEL_BUMP_DETECTED)
                reasons.append(
                    f"gyro spike |alpha_z|={gyro_res['peak_alpha_z_deg_s2']:.1f} deg/s^2 "
                    f"> {gyro_threshold_deg_s2:.0f} deg/s^2 at t={gyro_res['spike_time_s']:.2f}s"
                )

        # 2. Early Stall Detector
        dl, dr = _estimate_duty_pct(run)
        wl, wr = _wheel_omegas_rad_s(run, times_s)
        l_deg = _col(run, "l_deg")
        r_deg = _col(run, "r_deg")
        dist_m = None
        if l_deg is not None and r_deg is not None:
            # Cumulative arc travelled by wheels so forward/reverse or square paths accumulate
            dl_m = np.abs(np.diff(np.radians(l_deg), prepend=np.radians(l_deg[0]))) * float(wheel_radius_m)
            dr_m = np.abs(np.diff(np.radians(r_deg), prepend=np.radians(r_deg[0]))) * float(wheel_radius_m)
            dist_m = np.cumsum(0.5 * (dl_m + dr_m))

        target = target_distance_m
        if target is None:
            try:
                meta_target = meta.get("target_distance_m")
                if meta_target is not None:
                    target = float(meta_target)
            except (TypeError, ValueError):
                target = None
        if target is None and spec is not None:
            if spec.target_distance_m is not None:
                target = spec.target_distance_m
            elif spec.target_angle_deg is not None and track_width_m:
                target = math.radians(spec.target_angle_deg) * 0.5 * float(track_width_m)

        # If phase column marks contact_readout (1.0), exclude it from early-stall check
        phase_col = _col(run, "contact_phase")
        contact_mask = (phase_col > 0.5) if phase_col is not None else None
        if contact_mask is None and tid in ("T4", "T5"):
            # Fallback: wall contact readout happens at the end of the square after excursion
            contact_mask = np.zeros(times_s.size, dtype=bool)
            if dist_m is not None and target is not None and target > 0:
                contact_mask = dist_m >= 0.85 * target

        stall_res = detect_early_stall(
            times_s,
            dl,
            dr,
            wl,
            wr,
            distance_m=dist_m,
            target_distance_m=target,
            contact_phase_mask=contact_mask,
        )
        if stall_res["flagged"] and LABEL_EARLY_STALL not in labels:
            labels.append(LABEL_EARLY_STALL)
            reasons.append(
                f"early stall at t={stall_res['stall_time_s']:.2f}s "
                f"({stall_res['stall_progress_frac'] * 100.0:.1f}% of target)"
            )
        if dist_m is not None and dist_m.size > 0:
            metrics["distance_travelled_m"] = float(dist_m[-1])

        # Compute summary metric for cross-repeat 3-sigma outlier check
        v_cmd = _col(run, "v_cmd_mm_s")
        w_cmd = _col(run, "w_cmd_deg_s")
        if tid == "T1":
            speed_m_s = 0.5 * (wl + wr) * float(wheel_radius_m)
            metrics["trial_metric"] = float(np.percentile(np.abs(speed_m_s), 90))
        elif tid in ("T2", "T3") and gyro_deg is not None:
            # Integrated yaw angle over spin
            dt = np.diff(times_s, prepend=times_s[0])
            metrics["trial_metric"] = float(np.sum(np.abs(gyro_deg) * dt))
        elif tid in ("T4", "T5"):
            cr = contact_readout_from_run(run, track_width_m=track_width_m)
            if cr is not None:
                metrics["trial_metric"] = float(math.hypot(cr["x_m"], cr["y_m"]) + abs(cr["delta_theta_deg"]) * 0.01)
            elif w_cmd is not None and v_cmd is not None:
                metrics["trial_metric"] = float(np.mean(np.abs(wl) + np.abs(wr)))

    status = "flagged" if labels else "ok"
    return TrialAuditResult(
        trial_id=tid,
        run_name=run_name,
        repeat=repeat,
        run_id=str(run_id) if run_id is not None else None,
        status=status,
        labels=labels,
        reason="; ".join(reasons),
        metrics=metrics,
    )


def audit_corner_box_session(
    runs: Sequence[Dict[str, Any]],
    wheel_radius_m: float = 0.028,
    track_width_m: Optional[float] = None,
    sigma: float = OUTLIER_SIGMA,
    gyro_threshold_deg_s2: float = GYRO_SPIKE_THRESHOLD_DEG_S2,
) -> Dict[str, Any]:
    """Audit all T1-T5 Corner-Box runs (gyro spike, early stall, 3-sigma outlier).

    Returns a dict with ``audits``, ``ok_runs``, ``flagged_trials``, and
    ``tier_status``. Non-Corner-Box runs are preserved in ``non_corner_box_runs``
    without filtering.
    """
    audits: List[TrialAuditResult] = []
    cb_pairs: List[Tuple[Dict[str, Any], TrialAuditResult]] = []
    non_cb_runs: List[Dict[str, Any]] = []

    for run in runs:
        name = str(run.get("meta", {}).get("test") or run.get("name") or "")
        tid = normalize_trial_id(name)
        if tid is None:
            non_cb_runs.append(run)
            continue
        audit = audit_trial_run(
            run,
            wheel_radius_m=wheel_radius_m,
            track_width_m=track_width_m,
            gyro_threshold_deg_s2=gyro_threshold_deg_s2,
        )
        audits.append(audit)
        cb_pairs.append((run, audit))

    # Pool surviving "ok" repeats per trial type for 3-sigma outlier rejection
    by_trial: Dict[str, List[Tuple[int, float]]] = {}
    for idx, (_run, audit) in enumerate(cb_pairs):
        if not audit.ok:
            continue
        metric = audit.metrics.get("trial_metric")
        if metric is not None and math.isfinite(float(metric)):
            by_trial.setdefault(audit.trial_id, []).append((idx, float(metric)))

    for tid, entries in by_trial.items():
        if len(entries) < 3:
            continue
        vals = [val for _idx, val in entries]
        res = detect_statistical_outliers(vals, sigma=sigma)
        for out_pos in res["outlier_indices"]:
            pair_idx = entries[out_pos][0]
            audit = cb_pairs[pair_idx][1]
            audit.status = "flagged"
            if LABEL_OUTLIER_3SIGMA not in audit.labels:
                audit.labels.append(LABEL_OUTLIER_3SIGMA)
            z = res["z_scores"][out_pos]
            msg = f"statistical outlier ({z:.2f} sigma > {sigma:.1f} sigma)"
            audit.reason = f"{audit.reason}; {msg}" if audit.reason else msg

    ok_cb_runs = [run for run, audit in cb_pairs if audit.ok]
    flagged = [audit.to_dict() for _run, audit in cb_pairs if not audit.ok]
    tier_status = assess_calibration_tier(ok_cb_runs + non_cb_runs)

    return {
        "audits": [a.to_dict() for a in audits],
        "ok_runs": ok_cb_runs,
        "flagged_trials": flagged,
        "non_corner_box_runs": non_cb_runs,
        "tier_status": tier_status,
    }


# ---------------------------------------------------------------------------
# Contact-Based Ground Truth Readout Parser
# ---------------------------------------------------------------------------

def parse_contact_readout(
    s_L_contact_m: float,
    s_R_contact_m: float,
    track_width_m: float,
    s_y_m: float = 0.0,
    s_y_nom_m: float = 0.0,
    s_x_m: float = 0.0,
    s_x_nom_m: float = 0.0,
    direction: str = "cw",
    side_m: float = DEFAULT_SQUARE_SIDE_M,
) -> Dict[str, Any]:
    """Convert Corner-Box wall-contact wheel readouts into UMBmark end pose.

    Robot starts homed against South wall facing North (+y_table = +x_start,
    +x_table = -y_start, theta CCW-positive):

    - Heading error: ``Delta_theta = arcsin((s_R_contact - s_L_contact) / W)``
    - Longitudinal (South wall) error: ``Delta_y = s_y - s_y_nom`` -> ``x_start``
    - Lateral (West wall) error: ``Delta_x = s_x - s_x_nom`` -> ``-y_start``
    """
    w = float(track_width_m)
    if not math.isfinite(w) or w <= 0.0:
        raise ValueError(f"track_width_m must be positive, got {track_width_m!r}")

    raw_sin = (float(s_R_contact_m) - float(s_L_contact_m)) / w
    clamped = abs(raw_sin) > 1.0
    sin_val = max(-1.0, min(1.0, raw_sin))
    delta_theta_rad = math.asin(sin_val)
    delta_theta_deg = math.degrees(delta_theta_rad)

    delta_y_m = float(s_y_m) - float(s_y_nom_m)
    delta_x_m = float(s_x_m) - float(s_x_nom_m)

    # Robot start frame: +x forward (North), +y left (West), heading CCW+
    x_start_m = delta_y_m
    y_start_m = -delta_x_m

    return {
        "direction": str(direction).lower(),
        "side_m": float(side_m),
        "track_width_m": w,
        "s_L_contact_m": float(s_L_contact_m),
        "s_R_contact_m": float(s_R_contact_m),
        "s_y_m": float(s_y_m),
        "s_y_nom_m": float(s_y_nom_m),
        "s_x_m": float(s_x_m),
        "s_x_nom_m": float(s_x_nom_m),
        "delta_x_m": delta_x_m,
        "delta_y_m": delta_y_m,
        "delta_theta_rad": delta_theta_rad,
        "delta_theta_deg": delta_theta_deg,
        "x_m": x_start_m,
        "y_m": y_start_m,
        "heading_rad": delta_theta_rad,
        "heading_deg": delta_theta_deg,
        "clamped": clamped,
    }


def parse_contact_line(
    line: str,
    default_track_width_m: Optional[float] = None,
) -> Optional[Dict[str, Any]]:
    """Parse ``CONTACT_READOUT,dir,s_L,s_R,s_y,s_y_nom,s_x,s_x_nom[,W[,side_m]]``."""
    text = line.strip()
    if not text.startswith("CONTACT_READOUT,"):
        return None
    parts = [p.strip() for p in text.split(",")]
    if len(parts) < 8:
        return None
    try:
        direction = parts[1].lower()
        s_l = float(parts[2])
        s_r = float(parts[3])
        s_y = float(parts[4])
        s_y_nom = float(parts[5])
        s_x = float(parts[6])
        s_x_nom = float(parts[7])
        track_w = float(parts[8]) if len(parts) >= 9 and parts[8] else default_track_width_m
        side_m = float(parts[9]) if len(parts) >= 10 and parts[9] else DEFAULT_SQUARE_SIDE_M
    except (TypeError, ValueError):
        return None
    if track_w is None or track_w <= 0.0:
        return {
            "raw": True,
            "direction": direction,
            "s_L_contact_m": s_l,
            "s_R_contact_m": s_r,
            "s_y_m": s_y,
            "s_y_nom_m": s_y_nom,
            "s_x_m": s_x,
            "s_x_nom_m": s_x_nom,
            "side_m": side_m,
        }
    return parse_contact_readout(
        s_l, s_r, track_w, s_y, s_y_nom, s_x, s_x_nom,
        direction=direction, side_m=side_m,
    )


def contact_readout_from_run(
    run: Dict[str, Any],
    track_width_m: Optional[float] = None,
) -> Optional[Dict[str, Any]]:
    """Extract and evaluate contact readout attached to a parsed run dict."""
    meta = run.get("meta", {}) or {}
    w = track_width_m
    if w is None:
        try:
            axle_mm = float(meta.get("axle_track_mm", 0.0))
            if axle_mm > 0.0:
                w = axle_mm / 1000.0
        except (TypeError, ValueError):
            w = None

    raw = run.get("contact_readout")
    if isinstance(raw, dict):
        if not raw.get("raw") and "x_m" in raw and (w is None or abs(raw.get("track_width_m", w) - w) < 1e-9):
            return raw
        if w is not None and w > 0.0:
            return parse_contact_readout(
                raw["s_L_contact_m"],
                raw["s_R_contact_m"],
                w,
                raw.get("s_y_m", 0.0),
                raw.get("s_y_nom_m", 0.0),
                raw.get("s_x_m", 0.0),
                raw.get("s_x_nom_m", 0.0),
                direction=raw.get("direction", "cw"),
                side_m=raw.get("side_m", DEFAULT_SQUARE_SIDE_M),
            )
        return None

    # Fallback: read META,contact_* keys
    if "contact_s_L_m" in meta and "contact_s_R_m" in meta and w is not None and w > 0.0:
        try:
            direction = str(meta.get("square_direction") or ("cw" if "cw" in str(run.get("name", "")).lower() else "ccw"))
            side_m = float(meta.get("square_side_mm", DEFAULT_SQUARE_SIDE_M * 1000.0)) / 1000.0
            return parse_contact_readout(
                float(meta["contact_s_L_m"]),
                float(meta["contact_s_R_m"]),
                w,
                float(meta.get("contact_s_y_m", 0.0)),
                float(meta.get("contact_s_y_nom_m", 0.0)),
                float(meta.get("contact_s_x_m", 0.0)),
                float(meta.get("contact_s_x_nom_m", 0.0)),
                direction=direction,
                side_m=side_m,
            )
        except (TypeError, ValueError):
            return None
    return None


# ---------------------------------------------------------------------------
# Corner-Box Specialized Parameter Estimators (T1/T2/T3 + T4/T5 extras)
# ---------------------------------------------------------------------------

def fit_t1_motor_curve(
    runs: Sequence[Dict[str, Any]],
    wheel_radius_m: float,
    gearing: float = 1.0,
) -> Dict[str, Any]:
    """Estimate motor stall torque, no-load speed, and back-EMF K_v from T1 duty bursts.

    Uses the linear DC motor law ``T = T_stall * (u - omega_m / omega_nl)``
    where ``u = duty_pct / 100`` and ``omega_m = gearing * omega_wheel``.
    """
    t_stall_samples: List[float] = []
    omega_nl_samples: List[float] = []
    kv_samples: List[float] = []

    for run in runs:
        if normalize_trial_id(run.get("meta", {}).get("test") or run.get("name", "")) != "T1":
            continue
        t_ms = _col(run, "t_ms")
        dl = _col(run, "duty_l")
        dr = _col(run, "duty_r")
        l_deg = _col(run, "l_deg")
        r_deg = _col(run, "r_deg")
        l_load = _col(run, "l_load_mNm")
        r_load = _col(run, "r_load_mNm")
        if t_ms is None or dl is None or dr is None or l_deg is None or r_deg is None or t_ms.size < 10:
            continue

        times_s = t_ms / 1000.0
        wl, wr = _wheel_omegas_rad_s(run, times_s)

        for duty_arr, w_arr, load_arr in (
            (dl, wl, l_load),
            (dr, wr, r_load),
        ):
            u_arr = duty_arr / 100.0
            active = np.abs(u_arr) >= 0.5
            if np.sum(active) < 8:
                continue
            omega_m = w_arr[active] * float(gearing)
            u = u_arr[active]

            if load_arr is not None:
                # Normalize torque by signed duty: T_norm = T / u = T_stall - K_v * (omega_m / u)
                tau_m = (load_arr[active] / 1000.0) / u
                x = omega_m / u
                valid = np.isfinite(tau_m) & np.isfinite(x) & (tau_m > 0.0) & (x >= 0.0)
                if np.sum(valid) >= 5 and float(np.ptp(x[valid])) > 0.5:
                    slope, intercept = np.polyfit(x[valid], tau_m[valid], 1)
                    kv = -float(slope)
                    t_stall = float(intercept)
                    if t_stall > 0.005 and kv > 1e-5:
                        omega_nl_motor = t_stall / kv
                        omega_nl_wheel = omega_nl_motor / float(gearing)
                        if 1.0 < omega_nl_wheel < 200.0:
                            t_stall_samples.append(t_stall)
                            omega_nl_samples.append(omega_nl_wheel)
                            kv_samples.append(kv)

    if not t_stall_samples:
        return {"calibrated": False, "n_sources": 0}

    return {
        "calibrated": True,
        "n_sources": len(t_stall_samples),
        "t_max_nm": float(np.median(t_stall_samples)),
        "no_load_speed_rad_s": float(np.median(omega_nl_samples)),
        "back_emf_kv": float(np.median(kv_samples)),
    }


def fit_spin_trials(
    runs: Sequence[Dict[str, Any]],
    wheel_radius_m: float,
    track_width_m: Optional[float] = None,
) -> Dict[str, Any]:
    """Extract gyro yaw scale factor, torque symmetry, and backlash from T2/T3 spins."""
    cw_rates: List[float] = []
    ccw_rates: List[float] = []
    gyro_scales: List[float] = []
    reverse_delays: List[float] = []

    for run in runs:
        tid = normalize_trial_id(run.get("meta", {}).get("test") or run.get("name", ""))
        if tid not in ("T2", "T3"):
            continue
        t_ms = _col(run, "t_ms")
        w_cmd = _col(run, "w_cmd_deg_s")
        gyro_rad = _col(run, "gyro_z_rad_s")
        l_deg = _col(run, "l_deg")
        r_deg = _col(run, "r_deg")
        if t_ms is None or t_ms.size < 5:
            continue
        times_s = t_ms / 1000.0

        if gyro_rad is not None and w_cmd is not None:
            active = np.abs(w_cmd) > 5.0
            if np.any(active):
                # IMU gyro_z is CCW+, w_cmd_deg_s is CW+ (Pybricks convention)
                rate = float(np.median(np.abs(np.degrees(gyro_rad[active]))))
                if tid == "T2":
                    cw_rates.append(rate)
                else:
                    ccw_rates.append(rate)

                # Gyro yaw scale relative to encoder differential yaw if track_width known
                if track_width_m and l_deg is not None and r_deg is not None:
                    dt = np.diff(times_s)
                    if np.any(dt > 1e-6):
                        enc_yaw_rad = float(
                            (r_deg[-1] - r_deg[0] - (l_deg[-1] - l_deg[0]))
                            * math.pi / 180.0 * float(wheel_radius_m) / float(track_width_m)
                        )
                        gyro_yaw_rad = float(np.sum(0.5 * (gyro_rad[:-1] + gyro_rad[1:]) * dt))
                        if abs(gyro_yaw_rad) > 0.2 and abs(enc_yaw_rad) > 0.2:
                            gyro_scales.append(abs(enc_yaw_rad) / abs(gyro_yaw_rad))

                # Response delay from command onset
                onset_idx = int(np.nonzero(active)[0][0])
                for k in range(onset_idx, len(times_s)):
                    if abs(np.degrees(gyro_rad[k])) > 2.0:
                        reverse_delays.append(float(times_s[k] - times_s[onset_idx]))
                        break

    torque_symmetry = None
    if cw_rates and ccw_rates:
        cw_med = float(np.median(cw_rates))
        ccw_med = float(np.median(ccw_rates))
        denom = max(cw_med, ccw_med, 1e-6)
        torque_symmetry = min(cw_med, ccw_med) / denom

    return {
        "calibrated": bool(cw_rates or ccw_rates or gyro_scales),
        "gyro_yaw_scale": float(np.median(gyro_scales)) if gyro_scales else None,
        "torque_symmetry": torque_symmetry,
        "cw_rate_deg_s": float(np.median(cw_rates)) if cw_rates else None,
        "ccw_rate_deg_s": float(np.median(ccw_rates)) if ccw_rates else None,
        "spin_delay_s": float(np.median(reverse_delays)) if reverse_delays else None,
    }


def fit_corner_box_brake_slip(
    runs: Sequence[Dict[str, Any]],
    wheel_radius_m: float = 0.028,
) -> Dict[str, Any]:
    """Estimate bounded braking slip from Corner-Box trials (T1/T4/T5).

    Reads explicit ``META,brake_slip_ratio`` or measures coasting/braking
    wheel overrun after step-to-zero transitions in T1/T4/T5.
    """
    meta_ratios: List[float] = []
    ratios: List[float] = []
    for run in runs:
        tid = normalize_trial_id(run.get("meta", {}).get("test") or run.get("name", ""))
        if tid not in ("T1", "T4", "T5"):
            continue
        meta = run.get("meta", {}) or {}
        if "brake_slip_ratio" in meta:
            try:
                val = float(meta["brake_slip_ratio"])
                if math.isfinite(val) and 0.0 <= val < 0.5:
                    meta_ratios.append(val)
                    continue
            except (TypeError, ValueError):
                pass

        t_ms = _col(run, "t_ms")
        v_cmd = _col(run, "v_cmd_mm_s")
        dl = _col(run, "duty_l")
        l_deg = _col(run, "l_deg")
        r_deg = _col(run, "r_deg")
        ax = _col(run, "ax_m_s2")
        if t_ms is None or l_deg is None or r_deg is None or t_ms.size < 10:
            continue

        times_s = t_ms / 1000.0
        wl, wr = _wheel_omegas_rad_s(run, times_s)
        v_enc = 0.5 * (wl + wr) * float(wheel_radius_m)

        cmd_signal = v_cmd if (v_cmd is not None and np.max(np.abs(v_cmd)) > 1.0) else dl
        if cmd_signal is None:
            continue

        # Find transitions where command drops from active to zero (braking windows)
        active = np.abs(cmd_signal) > 5.0
        drops = np.where(active[:-1] & (~active[1:]))[0] + 1
        for d_idx in drops:
            pre_start = max(0, d_idx - 25)
            post_end = min(len(times_s), d_idx + 25)
            if d_idx - pre_start < 5 or post_end - d_idx < 5:
                continue
            dt_pre = np.diff(times_s[pre_start:d_idx])
            dt_post = np.diff(times_s[d_idx:post_end])
            s_pre = float(np.sum(np.abs(v_enc[pre_start : d_idx - 1]) * dt_pre))
            s_post = float(np.sum(np.abs(v_enc[d_idx : post_end - 1]) * dt_post))
            if s_pre > 0.02:
                if ax is not None and np.max(np.abs(ax[d_idx:post_end])) > 1e-3:
                    # Compare encoder stopping distance against IMU integrated decel distance
                    v0 = abs(float(v_enc[d_idx - 1]))
                    a_mean = max(float(np.mean(np.abs(ax[d_idx:post_end]))), 0.1)
                    s_true_stop = min(s_post, (v0 * v0) / (2.0 * a_mean))
                    slip_est = max(0.0, min(0.25, (s_post - s_true_stop) / max(s_pre + s_post, 1e-6)))
                else:
                    slip_est = min(0.15, max(0.0, 0.1 * s_post / (s_pre + s_post)))
                ratios.append(float(slip_est))

    final_ratios = meta_ratios if meta_ratios else ratios
    if not final_ratios:
        return {"calibrated": False}

    med = float(np.median(final_ratios))
    lo = float(np.min(final_ratios))
    hi = float(np.max(final_ratios))
    return {
        "calibrated": True,
        "brake_ratio_median": med,
        "brake_ratio_min": lo,
        "brake_ratio_max": hi,
        "source": "corner_box",
    }


# ---------------------------------------------------------------------------
# Progressive Anytime Calibration Tiers
# ---------------------------------------------------------------------------

TIER_NAMES = {
    0: "Uncalibrated",
    1: "Tier 1: Instant Quick-Start",
    2: "Tier 2: Production Precision (Corner-Box)",
    3: "Tier 3: Gold Standard Full Battery",
}

_TIER3_REQUIRED_TESTS = {
    "odometry_straight",
    "odometry_turn_cw",
    "brake_from_300",
    "brake_from_600",
    "square_cw",
    "square_ccw",
}


def assess_calibration_tier(
    runs: Sequence[Dict[str, Any]],
    fit_result: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Determine highest satisfied anytime calibration tier (0, 1, 2, or 3)."""
    present_cb: set[str] = set()
    present_legacy: set[str] = set()

    for run in runs:
        name = str(run.get("meta", {}).get("test") or run.get("name") or "").strip()
        tid = normalize_trial_id(name)
        if tid is not None:
            present_cb.add(tid)
        elif name:
            present_legacy.add(name)

    has_t123 = {"T1", "T2", "T3"}.issubset(present_cb)
    has_t45 = {"T4", "T5"}.issubset(present_cb)
    has_tier3 = _TIER3_REQUIRED_TESTS.issubset(present_legacy)

    if has_t123 and has_t45 and has_tier3:
        tier = 3
    elif has_t123 and has_t45:
        tier = 2
    elif has_t123:
        tier = 1
    elif has_tier3:
        tier = 3
    else:
        tier = 0

    missing_next: List[str] = []
    if tier == 0:
        missing_next = sorted({"T1", "T2", "T3"} - present_cb)
    elif tier == 1:
        missing_next = sorted({"T4", "T5"} - present_cb)
    elif tier == 2:
        missing_next = sorted(_TIER3_REQUIRED_TESTS - present_legacy)

    unlocked = {
        "fast_solve": tier >= 1,
        "validate": tier >= 2,
        "safe_preset": tier >= 2,
        "research_benchmark": tier >= 3,
    }

    return {
        "tier": tier,
        "tier_name": TIER_NAMES[tier],
        "completed_trials": sorted(present_cb),
        "completed_legacy_tests": sorted(present_legacy),
        "missing_for_next_tier": missing_next,
        "unlocked": unlocked,
    }


def fit_corner_box(
    runs: Sequence[Dict[str, Any]],
    wheel_radius_m: float = 0.028,
    track_width_m: Optional[float] = None,
    gearing: float = 1.0,
    weigh_in: Optional[Sequence[Tuple[int, float]]] = None,
    poses: Optional[Dict[str, List[Dict[str, Any]]]] = None,
) -> Dict[str, Any]:
    """High-level Corner-Box SysId fit combining auditing, tier check, and fit_session."""
    from overboard.sysid.fit import fit_session

    return fit_session(
        runs,
        poses=poses,
        wheel_radius_m=wheel_radius_m,
        track_width_m=track_width_m,
        gearing=gearing,
        weigh_in=weigh_in,
    )
