"""
Smooth Signed Distance Functions (SDF) and obstacle constraint helpers (KI-061).

Provides C^2-continuous, solver-friendly obstacle geometry representations for
both CasADi symbolic expressions (SX/MX) and NumPy float/vector evaluation:

1. Primary: Smooth Log-Sum-Exp (LSE) Box Signed Distance Function:
     SDF_LSE(x, y; alpha) = (1 / alpha) * ln( sum_{i=1}^4 exp(alpha * f_i(x, y)) )
   with unit-bounded gradient (||grad SDF_LSE|| <= 1 everywhere) and positive
   semi-definite Hessian uniformly bounded by ||nabla^2 SDF_LSE|| <= alpha.

2. Secondary: Smooth Hyperboloid Corner-Rounding Norm:
     Phi_eps(x, y) = sqrt( psi_eps(|dx|_eps - a)^2 + psi_eps(|dy|_eps - b)^2 + eps^2 ) - eps
   where psi_eps(u) = 0.5 * (u + sqrt(u^2 + eps^2)) is the Chen-Harker-Kanzow-Smale
   smooth plus function and |u|_eps = sqrt(u^2 + eps^2).

3. Intentional Contact Deconfliction Mask (allow_contact_obstacles):
   Per-mission, per-segment, and per-waypoint filtering so active docking/wall-squaring
   or interaction targets are excluded from repulsive keep-out constraints.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple, Union

import casadi as ca
import numpy as np

from overboard.viz.fields import FieldModel, Obstacle

# Default LSE smoothing sharpness alpha (m^-1); 25-40 m^-1 gives ~2.5-4 cm corner rounding.
DEFAULT_LSE_ALPHA: float = 35.0

# Default hyperboloid regularization epsilon (m).
DEFAULT_HYPERBOLOID_EPS: float = 0.01


def _is_casadi(val: Any) -> bool:
    """Return True if val is a CasADi symbolic or matrix expression."""
    return isinstance(val, (ca.SX, ca.MX, ca.DM))


def _any_casadi(*vals: Any) -> bool:
    """Return True if any argument is a CasADi object."""
    return any(_is_casadi(v) for v in vals)


def robot_radius_m(robot_config: Any = 0.0) -> float:
    """Extract the effective circumscribed chassis radius in metres."""
    if robot_config is None:
        return 0.0
    if hasattr(robot_config, "chassis_radius_m") and callable(robot_config.chassis_radius_m):
        return float(robot_config.chassis_radius_m())
    if hasattr(robot_config, "track_width"):
        return float(robot_config.track_width) / 2.0
    if isinstance(robot_config, (int, float, np.number)):
        return float(robot_config)
    return 0.0


@dataclass(frozen=True)
class ObstacleSpec:
    """Normalized obstacle specification for smooth SDF evaluation and NLP constraints.

    Attributes:
        id: Unique identifier string.
        name: Human-readable obstacle name.
        kind: Geometry kind ('rect' or 'circle').
        x_m: Center x coordinate in the mat frame (metres).
        y_m: Center y coordinate in the mat frame (metres).
        width_m: Box extent along local x-axis (2*a), or diameter for a circle (metres).
        length_m: Box extent along local y-axis (2*b), or diameter for a circle (metres).
        margin_m: Additional safety margin d_margin beyond robot radius (metres).
        rot_deg: Counter-clockwise rotation of the local frame in degrees.
    """

    id: str
    name: str
    kind: str = "rect"
    x_m: float = 0.0
    y_m: float = 0.0
    width_m: float = 0.10
    length_m: float = 0.10
    margin_m: float = 0.0
    rot_deg: float = 0.0

    def __post_init__(self) -> None:
        if self.kind not in ("rect", "circle"):
            raise ValueError(
                f"Obstacle {self.id!r}: kind must be 'rect' or 'circle', got {self.kind!r}"
            )
        if self.width_m <= 0.0 or self.length_m <= 0.0:
            raise ValueError(
                f"Obstacle {self.id!r}: width_m ({self.width_m}) and length_m ({self.length_m}) must be positive"
            )
        if self.margin_m < 0.0:
            raise ValueError(
                f"Obstacle {self.id!r}: margin_m ({self.margin_m}) must be non-negative"
            )

    @property
    def half_width_m(self) -> float:
        """Half-extent a along local x-axis (metres)."""
        return 0.5 * self.width_m

    @property
    def half_length_m(self) -> float:
        """Half-extent b along local y-axis (metres)."""
        return 0.5 * self.length_m

    @property
    def radius_m(self) -> float:
        """Radius for a circular obstacle, or circumscribed half-diagonal for a box."""
        if self.kind == "circle":
            return 0.5 * self.width_m
        return math.hypot(self.half_width_m, self.half_length_m)

    def safe_radius_m(self, robot_config: Any = 0.0, extra_margin_m: float = 0.0) -> float:
        """Total required clearance R_safe = R_robot + d_margin + extra_margin_m."""
        return robot_radius_m(robot_config) + self.margin_m + float(extra_margin_m)

    def matches_identifier(self, target: str) -> bool:
        """Check whether a contact deconfliction token matches this obstacle's id or name."""
        norm_target = str(target).strip().lower()
        if not norm_target:
            return False
        return norm_target in (self.id.strip().lower(), self.name.strip().lower())

    def as_dict(self) -> Dict[str, Any]:
        """Serialize to mission obstacle dictionary format."""
        return {
            "id": self.id,
            "name": self.name,
            "kind": self.kind,
            "x": self.x_m,
            "y": self.y_m,
            "width": self.width_m,
            "length": self.length_m,
            "margin": self.margin_m,
            "rot_deg": self.rot_deg,
        }


def normalize_obstacle(
    item: Union[ObstacleSpec, Obstacle, Dict[str, Any]],
    default_margin_m: float = 0.0,
    index: int = 0,
) -> ObstacleSpec:
    """Convert a mission obstacle dict, FieldModel Obstacle, or ObstacleSpec into an ObstacleSpec.

    Supports both mission schema keys:
        {"name", "x", "y", "width", "length", "margin", optional "rot_deg", "kind", "id"}
    and FieldModel schema keys:
        {"id", "name", "kind", "x_m", "y_m", "w_m", "h_m", "rot_deg"}.
    """
    if isinstance(item, ObstacleSpec):
        return item
    if isinstance(item, Obstacle):
        return ObstacleSpec(
            id=str(item.id),
            name=str(item.name),
            kind=str(item.kind),
            x_m=float(item.x_m),
            y_m=float(item.y_m),
            width_m=float(item.w_m),
            length_m=float(item.h_m),
            margin_m=max(0.0, float(default_margin_m)),
            rot_deg=float(item.rot_deg),
        )
    if not isinstance(item, dict):
        raise TypeError(f"Unsupported obstacle type {type(item).__name__}; expected dict, Obstacle, or ObstacleSpec")

    raw_name = item.get("name") or item.get("id") or f"obstacle_{index}"
    raw_id = item.get("id") or item.get("name") or f"obstacle_{index}"
    kind = str(item.get("kind", "rect") or "rect").strip().lower()

    x_val = item.get("x", item.get("x_m"))
    y_val = item.get("y", item.get("y_m"))
    if x_val is None or y_val is None:
        raise ValueError(f"Obstacle {raw_name!r} is missing 'x'/'x_m' or 'y'/'y_m' coordinates")

    if kind == "circle":
        radius = item.get("radius", item.get("radius_m"))
        if radius is not None:
            w_val = 2.0 * float(radius)
            l_val = 2.0 * float(radius)
        else:
            w_val = item.get("width", item.get("w_m", item.get("length", item.get("h_m"))))
            l_val = item.get("length", item.get("h_m", w_val))
    else:
        w_val = item.get("width", item.get("w_m"))
        l_val = item.get("length", item.get("h_m", item.get("height")))

    if w_val is None or l_val is None:
        raise ValueError(f"Obstacle {raw_name!r} is missing 'width'/'w_m' or 'length'/'h_m'")

    margin_val = item.get("margin", item.get("margin_m", default_margin_m))
    rot_val = item.get("rot_deg", item.get("rotation_deg", 0.0))

    return ObstacleSpec(
        id=str(raw_id),
        name=str(raw_name),
        kind=kind,
        x_m=float(x_val),
        y_m=float(y_val),
        width_m=float(w_val),
        length_m=float(l_val),
        margin_m=float(margin_val if margin_val is not None else default_margin_m),
        rot_deg=float(rot_val if rot_val is not None else 0.0),
    )


def table_border_obstacles(
    mat_width_m: float,
    mat_height_m: float,
    margin_m: float = 0.0,
    wall_thickness_m: float = 0.50,
) -> List[ObstacleSpec]:
    """Build the four named table border keep-out obstacles surrounding [0, W] x [0, H].

    Names match the roadmap convention:
        'table_border_south', 'table_border_north', 'table_border_west', 'table_border_east'
    so allow_contact_obstacles=['table_border_south'] or contact_mode='wall_align'
    can selectively disable a target border.
    """
    w = float(mat_width_m)
    h = float(mat_height_m)
    t = float(wall_thickness_m)
    if w <= 0.0 or h <= 0.0 or t <= 0.0:
        return []
    m = max(0.0, float(margin_m))
    return [
        ObstacleSpec(
            id="table_border_south",
            name="table_border_south",
            kind="rect",
            x_m=0.5 * w,
            y_m=-0.5 * t,
            width_m=w + 2.0 * t,
            length_m=t,
            margin_m=m,
            rot_deg=0.0,
        ),
        ObstacleSpec(
            id="table_border_north",
            name="table_border_north",
            kind="rect",
            x_m=0.5 * w,
            y_m=h + 0.5 * t,
            width_m=w + 2.0 * t,
            length_m=t,
            margin_m=m,
            rot_deg=0.0,
        ),
        ObstacleSpec(
            id="table_border_west",
            name="table_border_west",
            kind="rect",
            x_m=-0.5 * t,
            y_m=0.5 * h,
            width_m=t,
            length_m=h + 2.0 * t,
            margin_m=m,
            rot_deg=0.0,
        ),
        ObstacleSpec(
            id="table_border_east",
            name="table_border_east",
            kind="rect",
            x_m=w + 0.5 * t,
            y_m=0.5 * h,
            width_m=t,
            length_m=h + 2.0 * t,
            margin_m=m,
            rot_deg=0.0,
        ),
    ]


def normalize_obstacles(
    obstacles: Any,
    default_margin_m: float = 0.0,
    include_mat_borders: bool = False,
) -> List[ObstacleSpec]:
    """Normalize any collection of obstacles (FieldModel, mission dict, or sequence) into ObstacleSpecs."""
    if obstacles is None:
        return []
    if isinstance(obstacles, FieldModel):
        specs = [
            normalize_obstacle(obs, default_margin_m=default_margin_m, index=idx)
            for idx, obs in enumerate(obstacles.obstacles)
        ]
        if include_mat_borders and obstacles.mat_width_m > 0.0 and obstacles.mat_height_m > 0.0:
            specs.extend(
                table_border_obstacles(
                    obstacles.mat_width_m,
                    obstacles.mat_height_m,
                    margin_m=default_margin_m,
                )
            )
        return specs
    if isinstance(obstacles, (ObstacleSpec, Obstacle)):
        return [normalize_obstacle(obstacles, default_margin_m=default_margin_m, index=0)]
    if isinstance(obstacles, dict):
        if "obstacles" in obstacles and isinstance(obstacles["obstacles"], (list, tuple)):
            raw_list = obstacles["obstacles"]
            specs = [
                normalize_obstacle(obs, default_margin_m=default_margin_m, index=idx)
                for idx, obs in enumerate(raw_list)
            ]
            if include_mat_borders:
                mat = obstacles.get("mat") or {}
                w = float(mat.get("width_m", 0.0) or 0.0)
                h = float(mat.get("height_m", 0.0) or 0.0)
                if w > 0.0 and h > 0.0:
                    specs.extend(table_border_obstacles(w, h, margin_m=default_margin_m))
            return specs
        return [normalize_obstacle(obstacles, default_margin_m=default_margin_m, index=0)]
    if isinstance(obstacles, Iterable):
        return [
            normalize_obstacle(obs, default_margin_m=default_margin_m, index=idx)
            for idx, obs in enumerate(obstacles)
        ]
    raise TypeError(f"Unsupported obstacles container type {type(obstacles).__name__}")


# ---------------------------------------------------------------------------
# Coordinate Frame Transformation
# ---------------------------------------------------------------------------

def local_frame_coords(
    x: Any,
    y: Any,
    x_obs: float,
    y_obs: float,
    rot_deg: float = 0.0,
) -> Tuple[Any, Any]:
    """Transform world coordinates (x, y) into the obstacle's local frame."""
    dx = x - float(x_obs)
    dy = y - float(y_obs)
    if abs(float(rot_deg)) < 1e-12:
        return dx, dy
    angle = math.radians(float(rot_deg))
    cos_a = math.cos(angle)
    sin_a = math.sin(angle)
    return dx * cos_a + dy * sin_a, -dx * sin_a + dy * cos_a


# ---------------------------------------------------------------------------
# Primary: Smooth Log-Sum-Exp (LSE) Signed Distance Function
# ---------------------------------------------------------------------------

def sdf_lse_box(
    x: Any,
    y: Any,
    x_obs: float,
    y_obs: float,
    half_width: float,
    half_length: float,
    alpha: float = DEFAULT_LSE_ALPHA,
    rot_deg: float = 0.0,
) -> Any:
    """Evaluate C^2-smooth Log-Sum-Exp (LSE) signed distance to a (possibly rotated) box.

    For an obstacle centered at (x_obs, y_obs) with half-extents (a, b) = (half_width, half_length)
    and face signed distances in local coordinates (lx, ly):
        f_1 = lx - a,  f_2 = -a - lx,  f_3 = ly - b,  f_4 = -b - ly
    computes:
        SDF_LSE(x, y; alpha) = (1 / alpha) * ln( sum_{i=1}^4 exp(alpha * f_i) )
    using the shift m = max_i f_i for overflow-free numerical stability across R^2,
    while preserving exact CasADi SX/MX expandability and AD derivatives.

    Mathematical guarantees:
        - ||grad SDF_LSE||_2 <= 1 everywhere (never vanishes near/inside boundary faces).
        - Hessian nabla^2 SDF_LSE is positive semi-definite (convex) and bounded by
          0 <= lambda_max(nabla^2 SDF_LSE) <= alpha everywhere.
    """
    alpha_val = float(alpha)
    if alpha_val <= 0.0:
        raise ValueError(f"LSE sharpness alpha must be strictly positive, got {alpha_val}")
    a = float(half_width)
    b = float(half_length)
    if a <= 0.0 or b <= 0.0:
        raise ValueError(f"Box half-extents must be positive, got ({a}, {b})")

    lx, ly = local_frame_coords(x, y, x_obs, y_obs, rot_deg)
    f1 = lx - a
    f2 = -a - lx
    f3 = ly - b
    f4 = -b - ly

    if _any_casadi(x, y):
        m = ca.fmax(ca.fmax(f1, f2), ca.fmax(f3, f4))
        sum_exp = (
            ca.exp(alpha_val * (f1 - m))
            + ca.exp(alpha_val * (f2 - m))
            + ca.exp(alpha_val * (f3 - m))
            + ca.exp(alpha_val * (f4 - m))
        )
        return m + ca.log(sum_exp) / alpha_val

    f1_arr = np.asarray(f1, dtype=float)
    f2_arr = np.asarray(f2, dtype=float)
    f3_arr = np.asarray(f3, dtype=float)
    f4_arr = np.asarray(f4, dtype=float)
    m = np.maximum(np.maximum(f1_arr, f2_arr), np.maximum(f3_arr, f4_arr))
    sum_exp = (
        np.exp(alpha_val * (f1_arr - m))
        + np.exp(alpha_val * (f2_arr - m))
        + np.exp(alpha_val * (f3_arr - m))
        + np.exp(alpha_val * (f4_arr - m))
    )
    res = m + np.log(sum_exp) / alpha_val
    if np.ndim(x) == 0 and np.ndim(y) == 0:
        return float(res)
    return res


def sdf_lse_circle(
    x: Any,
    y: Any,
    x_obs: float,
    y_obs: float,
    radius: float,
    alpha: float = DEFAULT_LSE_ALPHA,
) -> Any:
    """Evaluate C^2-smooth signed distance to a circular obstacle with curvature bound alpha.

    Uses hyperboloid smoothing scale eps = 1 / alpha:
        SDF_circle(x, y; alpha) = sqrt((x - x_obs)^2 + (y - y_obs)^2 + alpha^-2) - alpha^-1 - r
    so ||grad|| < 1 and 0 < lambda_max(nabla^2) <= alpha everywhere.
    """
    alpha_val = float(alpha)
    if alpha_val <= 0.0:
        raise ValueError(f"Sharpness alpha must be strictly positive, got {alpha_val}")
    r = float(radius)
    if r <= 0.0:
        raise ValueError(f"Circle radius must be positive, got {r}")

    eps = 1.0 / alpha_val
    dx = x - float(x_obs)
    dy = y - float(y_obs)
    dist_sq = dx * dx + dy * dy + eps * eps

    if _any_casadi(x, y):
        return ca.sqrt(dist_sq) - eps - r

    res = np.sqrt(np.asarray(dist_sq, dtype=float)) - eps - r
    if np.ndim(x) == 0 and np.ndim(y) == 0:
        return float(res)
    return res


def sdf_lse(
    x: Any,
    y: Any,
    obstacle: Union[ObstacleSpec, Obstacle, Dict[str, Any]],
    alpha: float = DEFAULT_LSE_ALPHA,
) -> Any:
    """Evaluate the primary C^2-smooth signed distance SDF_LSE(x, y; alpha) for an obstacle."""
    spec = normalize_obstacle(obstacle)
    if spec.kind == "circle":
        return sdf_lse_circle(x, y, spec.x_m, spec.y_m, spec.radius_m, alpha=alpha)
    return sdf_lse_box(
        x,
        y,
        spec.x_m,
        spec.y_m,
        spec.half_width_m,
        spec.half_length_m,
        alpha=alpha,
        rot_deg=spec.rot_deg,
    )


def sdf_lse_grad_and_hessian_numpy(
    x: float,
    y: float,
    obstacle: Union[ObstacleSpec, Obstacle, Dict[str, Any]],
    alpha: float = DEFAULT_LSE_ALPHA,
) -> Tuple[float, np.ndarray, np.ndarray]:
    """Closed-form value, gradient (2,), and Hessian (2, 2) of SDF_LSE in pure NumPy.

    For a box obstacle, the gradient is the softmax-weighted combination of face
    outward unit normals:
        grad = sum_{i=1}^4 w_i n_i,   w_i = exp(alpha f_i) / sum_j exp(alpha f_j)
    and the Hessian is the scaled covariance of the face normals:
        H = alpha * sum_{i=1}^4 w_i (n_i - grad)(n_i - grad)^T
    which is manifestly positive semi-definite with ||H||_2 <= alpha.
    """
    spec = normalize_obstacle(obstacle)
    alpha_val = float(alpha)
    if alpha_val <= 0.0:
        raise ValueError(f"alpha must be positive, got {alpha_val}")

    if spec.kind == "circle":
        eps = 1.0 / alpha_val
        dx = float(x) - spec.x_m
        dy = float(y) - spec.y_m
        r2 = dx * dx + dy * dy + eps * eps
        r_norm = math.sqrt(r2)
        val = r_norm - eps - spec.radius_m
        grad = np.array([dx / r_norm, dy / r_norm], dtype=float)
        dp = np.array([dx, dy], dtype=float)
        hess = (np.eye(2) - np.outer(dp, dp) / r2) / r_norm
        return val, grad, hess

    lx, ly = local_frame_coords(float(x), float(y), spec.x_m, spec.y_m, spec.rot_deg)
    a = spec.half_width_m
    b = spec.half_length_m
    f = np.array([lx - a, -a - lx, ly - b, -b - ly], dtype=float)
    m = float(np.max(f))
    exp_f = np.exp(alpha_val * (f - m))
    sum_exp = float(np.sum(exp_f))
    w = exp_f / sum_exp
    val = m + math.log(sum_exp) / alpha_val

    # Local-frame face normals: (+1, 0), (-1, 0), (0, +1), (0, -1)
    normals_local = np.array(
        [[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]], dtype=float
    )
    angle = math.radians(spec.rot_deg)
    cos_a = math.cos(angle)
    sin_a = math.sin(angle)
    # World-to-local is R = [[cos_a, sin_a], [-sin_a, cos_a]], so local-to-world is R^T
    rot_local_to_world = np.array([[cos_a, -sin_a], [sin_a, cos_a]], dtype=float)
    normals_world = normals_local @ rot_local_to_world.T

    grad = w @ normals_world
    diff = normals_world - grad[None, :]
    hess = alpha_val * (diff.T @ (w[:, None] * diff))
    return float(val), grad, hess


# ---------------------------------------------------------------------------
# Secondary: Smooth Hyperboloid Corner-Rounding Norm
# ---------------------------------------------------------------------------

def smooth_abs(u: Any, eps: float = DEFAULT_HYPERBOLOID_EPS) -> Any:
    """Hyperboloid smooth absolute value |u|_eps = sqrt(u^2 + eps^2)."""
    eps_val = float(eps)
    if eps_val <= 0.0:
        raise ValueError(f"Regularization eps must be strictly positive, got {eps_val}")
    if _is_casadi(u):
        return ca.sqrt(u * u + eps_val * eps_val)
    res = np.sqrt(np.asarray(u, dtype=float) ** 2 + eps_val * eps_val)
    return float(res) if np.ndim(u) == 0 else res


def psi_smooth_plus(u: Any, eps: float = DEFAULT_HYPERBOLOID_EPS) -> Any:
    """Chen-Harker-Kanzow-Smale smooth plus function psi_eps(u) = 0.5 * (u + sqrt(u^2 + eps^2))."""
    eps_val = float(eps)
    if eps_val <= 0.0:
        raise ValueError(f"Regularization eps must be strictly positive, got {eps_val}")
    if _is_casadi(u):
        return 0.5 * (u + ca.sqrt(u * u + eps_val * eps_val))
    u_arr = np.asarray(u, dtype=float)
    res = 0.5 * (u_arr + np.sqrt(u_arr * u_arr + eps_val * eps_val))
    return float(res) if np.ndim(u) == 0 else res


def hyperboloid_corner_norm(
    x: Any,
    y: Any,
    x_obs: float,
    y_obs: float,
    half_width: float,
    half_length: float,
    eps: float = DEFAULT_HYPERBOLOID_EPS,
    rot_deg: float = 0.0,
) -> Any:
    """Evaluate the secondary smooth hyperboloid corner-rounding norm Phi_eps(x, y):

        Phi_eps(x, y) = sqrt( psi_eps(|dx|_eps - a)^2 + psi_eps(|dy|_eps - b)^2 + eps^2 ) - eps

    Maintains unit-gradient asymptotes (||grad Phi_eps|| -> 1 outside the box,
    ||grad Phi_eps|| <= 1 everywhere) and O(1/r) decaying Hessians far from the obstacle.
    """
    eps_val = float(eps)
    if eps_val <= 0.0:
        raise ValueError(f"Regularization eps must be strictly positive, got {eps_val}")
    a = float(half_width)
    b = float(half_length)
    if a <= 0.0 or b <= 0.0:
        raise ValueError(f"Box half-extents must be positive, got ({a}, {b})")

    lx, ly = local_frame_coords(x, y, x_obs, y_obs, rot_deg)
    ux = smooth_abs(lx, eps_val) - a
    uy = smooth_abs(ly, eps_val) - b
    px = psi_smooth_plus(ux, eps_val)
    py = psi_smooth_plus(uy, eps_val)

    radicand = px * px + py * py + eps_val * eps_val
    if _any_casadi(x, y):
        return ca.sqrt(radicand) - eps_val

    res = np.sqrt(np.asarray(radicand, dtype=float)) - eps_val
    if np.ndim(x) == 0 and np.ndim(y) == 0:
        return float(res)
    return res


def obstacle_hyperboloid_norm(
    x: Any,
    y: Any,
    obstacle: Union[ObstacleSpec, Obstacle, Dict[str, Any]],
    eps: float = DEFAULT_HYPERBOLOID_EPS,
) -> Any:
    """Evaluate Phi_eps(x, y) for an ObstacleSpec, FieldModel Obstacle, or mission obstacle dict."""
    spec = normalize_obstacle(obstacle)
    if spec.kind == "circle":
        eps_val = float(eps)
        dx = x - spec.x_m
        dy = y - spec.y_m
        r_eff = smooth_abs(
            ca.sqrt(dx * dx + dy * dy + eps_val * eps_val) - eps_val
            if _any_casadi(x, y)
            else np.sqrt(np.asarray(dx, dtype=float) ** 2 + np.asarray(dy, dtype=float) ** 2 + eps_val * eps_val) - eps_val,
            eps_val,
        )
        u = r_eff - spec.radius_m
        p = psi_smooth_plus(u, eps_val)
        if _any_casadi(x, y):
            return ca.sqrt(p * p + eps_val * eps_val) - eps_val
        res = np.sqrt(np.asarray(p, dtype=float) ** 2 + eps_val * eps_val) - eps_val
        return float(res) if (np.ndim(x) == 0 and np.ndim(y) == 0) else res

    return hyperboloid_corner_norm(
        x,
        y,
        spec.x_m,
        spec.y_m,
        spec.half_width_m,
        spec.half_length_m,
        eps=eps,
        rot_deg=spec.rot_deg,
    )


# ---------------------------------------------------------------------------
# Intentional Contact Deconfliction Masking (allow_contact_obstacles)
# ---------------------------------------------------------------------------

def is_obstacle_allowed_contact(
    obstacle: Union[ObstacleSpec, Obstacle, Dict[str, Any]],
    allow_contact_obstacles: Optional[Iterable[str]],
) -> bool:
    """Return True if obstacle is listed in allow_contact_obstacles (matched by id or name)."""
    if not allow_contact_obstacles:
        return False
    spec = normalize_obstacle(obstacle)
    for token in allow_contact_obstacles:
        if token and spec.matches_identifier(str(token)):
            return True
    return False


def filter_active_obstacles(
    obstacles: Any,
    allow_contact_obstacles: Optional[Iterable[str]] = None,
    default_margin_m: float = 0.0,
) -> List[ObstacleSpec]:
    """Filter normalized obstacles, excluding any matched by allow_contact_obstacles."""
    specs = normalize_obstacles(obstacles, default_margin_m=default_margin_m)
    if not allow_contact_obstacles:
        return specs
    allowed_list = [str(item) for item in allow_contact_obstacles if item]
    if not allowed_list:
        return specs
    return [spec for spec in specs if not is_obstacle_allowed_contact(spec, allowed_list)]


def _infer_wall_align_targets(
    waypoint: Any,
    obstacles: Sequence[ObstacleSpec],
) -> Set[str]:
    """Infer target obstacle identifiers when a waypoint declares contact_mode == 'wall_align'."""
    targets: Set[str] = set()
    if isinstance(waypoint, dict):
        explicit = waypoint.get("contact_target") or waypoint.get("contact_obstacle")
        if isinstance(explicit, str) and explicit.strip():
            targets.add(explicit.strip())
        elif isinstance(explicit, (list, tuple)):
            for item in explicit:
                if item:
                    targets.add(str(item).strip())
        allowed = waypoint.get("allow_contact_obstacles")
        if isinstance(allowed, (list, tuple)):
            for item in allowed:
                if item:
                    targets.add(str(item).strip())
        wx = waypoint.get("x")
        wy = waypoint.get("y")
    elif isinstance(waypoint, (list, tuple)) and len(waypoint) >= 2:
        wx, wy = waypoint[0], waypoint[1]
    else:
        wx, wy = None, None

    if targets:
        return targets

    # If no explicit border was named, match the nearest table_border_* obstacle (or all table_border_* if no pose).
    border_specs = [
        obs for obs in obstacles
        if obs.id.lower().startswith("table_border_") or obs.name.lower().startswith("table_border_")
    ]
    if not border_specs:
        return targets
    if wx is None or wy is None:
        return {obs.id for obs in border_specs}

    px, py = float(wx), float(wy)
    nearest = min(
        border_specs,
        key=lambda obs: float(sdf_lse(px, py, obs)),
    )
    targets.add(nearest.id)
    return targets


def resolve_segment_contact_masks(
    num_segments: int,
    obstacles: Any,
    allow_contact_obstacles: Optional[Iterable[str]] = None,
    waypoints: Optional[Sequence[Any]] = None,
    segment_allow_contact: Optional[Union[Dict[int, Iterable[str]], Sequence[Iterable[str]]]] = None,
    interaction_forces: Optional[Sequence[Dict[str, Any]]] = None,
    default_margin_m: float = 0.0,
) -> List[List[ObstacleSpec]]:
    """Resolve the active (repulsive) obstacles for each trajectory segment 0 .. num_segments - 1.

    Combines deconfliction rules from:
      1. Mission-wide `allow_contact_obstacles`.
      2. Per-segment `segment_allow_contact` mapping or list.
      3. Per-waypoint `allow_contact_obstacles` and `contact_mode == "wall_align"`
         (applied to segments incident to that waypoint).
      4. `interaction_forces` entries referencing a `segment_index` and target `obstacle` / `name`.
    """
    specs = normalize_obstacles(obstacles, default_margin_m=default_margin_m)
    if num_segments <= 0:
        return []

    global_allowed: Set[str] = set()
    if allow_contact_obstacles:
        for item in allow_contact_obstacles:
            if item:
                global_allowed.add(str(item).strip())

    per_seg_allowed: List[Set[str]] = [set(global_allowed) for _ in range(num_segments)]

    # 1. Explicit per-segment allow lists
    if isinstance(segment_allow_contact, dict):
        for seg_idx, names in segment_allow_contact.items():
            idx = int(seg_idx)
            if 0 <= idx < num_segments and names:
                for n in names:
                    if n:
                        per_seg_allowed[idx].add(str(n).strip())
    elif isinstance(segment_allow_contact, (list, tuple)):
        for idx, names in enumerate(segment_allow_contact):
            if idx < num_segments and names:
                for n in names:
                    if n:
                        per_seg_allowed[idx].add(str(n).strip())

    # 2. Per-waypoint allow_contact_obstacles and contact_mode="wall_align"
    if waypoints:
        for wp_idx, wp in enumerate(waypoints):
            if not isinstance(wp, dict):
                continue
            wp_allowed: Set[str] = set()
            raw_allow = wp.get("allow_contact_obstacles")
            if isinstance(raw_allow, str) and raw_allow.strip():
                wp_allowed.add(raw_allow.strip())
            elif isinstance(raw_allow, (list, tuple, set)):
                for item in raw_allow:
                    if item:
                        wp_allowed.add(str(item).strip())

            contact_mode = str(wp.get("contact_mode", "") or "").strip().lower()
            if contact_mode.startswith("wall_align"):
                wp_allowed.update(_infer_wall_align_targets(wp, specs))
                if contact_mode in ("wall_align_south", "wall_align_north", "wall_align_west", "wall_align_east"):
                    suffix = contact_mode.split("_")[-1]
                    wp_allowed.add(f"table_border_{suffix}")

            if wp_allowed:
                # Apply to segments immediately preceding and following this waypoint
                if wp_idx - 1 >= 0 and wp_idx - 1 < num_segments:
                    per_seg_allowed[wp_idx - 1].update(wp_allowed)
                if wp_idx < num_segments:
                    per_seg_allowed[wp_idx].update(wp_allowed)

    # 3. Interaction force zones
    if interaction_forces:
        for zone in interaction_forces:
            if not isinstance(zone, dict):
                continue
            seg_idx = zone.get("segment_index")
            if seg_idx is None:
                continue
            idx = int(seg_idx)
            if not (0 <= idx < num_segments):
                continue
            for key in ("obstacle", "target_obstacle", "obstacle_id", "obstacle_name", "name"):
                val = zone.get(key)
                if isinstance(val, str) and val.strip():
                    per_seg_allowed[idx].add(val.strip())
            zone_allow = zone.get("allow_contact_obstacles")
            if isinstance(zone_allow, (list, tuple, set)):
                for item in zone_allow:
                    if item:
                        per_seg_allowed[idx].add(str(item).strip())

    return [
        [spec for spec in specs if not is_obstacle_allowed_contact(spec, per_seg_allowed[seg_idx])]
        for seg_idx in range(num_segments)
    ]


# ---------------------------------------------------------------------------
# NLP Constraint Scaling & Evaluation Helpers for TrajectoryOptimizer
# ---------------------------------------------------------------------------

def scaled_obstacle_clearance(
    x: Any,
    y: Any,
    obstacle: Union[ObstacleSpec, Obstacle, Dict[str, Any]],
    robot_config: Any = 0.0,
    alpha: float = DEFAULT_LSE_ALPHA,
    method: str = "lse",
    eps: float = DEFAULT_HYPERBOLOID_EPS,
    extra_margin_m: float = 0.0,
) -> Any:
    """Compute the dimensionless scaled clearance margin:

        (SDF(x, y) - R_safe) / max(R_safe, 1e-3)

    so the NLP keep-out constraint is simply `scaled_obstacle_clearance(...) >= 0`
    (or `>= -slack_k` when soft slack variables are active), scaled by 1 / R_safe
    as specified in Roadmap 2.1.
    """
    spec = normalize_obstacle(obstacle)
    r_safe = spec.safe_radius_m(robot_config, extra_margin_m=extra_margin_m)
    scale = 1.0 / max(r_safe, 1e-3)

    if method == "hyperboloid":
        dist = obstacle_hyperboloid_norm(x, y, spec, eps=eps)
    elif method == "lse":
        dist = sdf_lse(x, y, spec, alpha=alpha)
    else:
        raise ValueError(f"Unknown obstacle SDF method {method!r}; expected 'lse' or 'hyperboloid'")

    return (dist - r_safe) * scale


# ---------------------------------------------------------------------------
# Convex-Hull Seed Detouring Helpers (for frontier_seed.py)
# ---------------------------------------------------------------------------

def _expanded_box_corners_world(
    spec: ObstacleSpec,
    expand_m: float,
) -> np.ndarray:
    """Return the 4 world-frame corners (4, 2) of the obstacle's expanded convex bounding box."""
    a = spec.half_width_m + expand_m
    b = spec.half_length_m + expand_m
    local_corners = np.array(
        [[-a, -b], [a, -b], [a, b], [-a, b]],
        dtype=float,
    )
    angle = math.radians(spec.rot_deg)
    cos_a = math.cos(angle)
    sin_a = math.sin(angle)
    rot_local_to_world = np.array([[cos_a, -sin_a], [sin_a, cos_a]], dtype=float)
    return local_corners @ rot_local_to_world.T + np.array([spec.x_m, spec.y_m], dtype=float)


def _segment_intersects_expanded_obstacle(
    p0: np.ndarray,
    p1: np.ndarray,
    spec: ObstacleSpec,
    r_safe: float,
    alpha: float = DEFAULT_LSE_ALPHA,
    num_probes: int = 33,
) -> bool:
    """Check whether straight chord p0 -> p1 penetrates the keep-out zone of spec."""
    u = np.linspace(0.0, 1.0, num_probes)
    xs = p0[0] + (p1[0] - p0[0]) * u
    ys = p0[1] + (p1[1] - p0[1]) * u
    vals = np.asarray(sdf_lse(xs, ys, spec, alpha=alpha), dtype=float)
    return bool(np.any(vals < r_safe))


def detour_segment_samples_outside_obstacles(
    px: np.ndarray,
    py: np.ndarray,
    obstacles: Sequence[Union[ObstacleSpec, Obstacle, Dict[str, Any]]],
    robot_config: Any = 0.0,
    alpha: float = DEFAULT_LSE_ALPHA,
    clearance_buffer_m: float = 0.015,
    prefer_side: int = 1,
    pin_start: bool = True,
    pin_end: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """Detour a segment's sample coordinates (px, py) smoothly outside obstacle convex hulls.

    Preserves pinned segment endpoints while bowing intermediate collocation samples
    around any penetrated obstacle keep-out hull and projecting any remaining
    penetrating interior samples outside SDF_LSE >= R_safe + clearance_buffer_m.
    """
    x_out = np.asarray(px, dtype=float).copy()
    y_out = np.asarray(py, dtype=float).copy()
    n_pts = len(x_out)
    if n_pts <= 2 or not obstacles:
        return x_out, y_out

    specs = normalize_obstacles(obstacles)
    if not specs:
        return x_out, y_out

    p0 = np.array([x_out[0], y_out[0]], dtype=float)
    p1 = np.array([x_out[-1], y_out[-1]], dtype=float)
    chord = p1 - p0
    chord_len = float(np.hypot(chord[0], chord[1]))
    if chord_len > 1e-6:
        tx, ty = chord[0] / chord_len, chord[1] / chord_len
    else:
        tx, ty = 1.0, 0.0
    # Left normal to the chord
    nx, ny = -ty, tx

    u = np.linspace(0.0, 1.0, n_pts)
    start_idx = 1 if pin_start else 0
    end_idx = n_pts - 1 if pin_end else n_pts
    if start_idx >= end_idx:
        return x_out, y_out

    # Corner-rounding allowance of LSE (ln(2)/alpha ~ 0.02 m at alpha=35)
    lse_pad = math.log(2.0) / max(float(alpha), 1.0)

    # Pass 1: Smooth lateral bow around each penetrated obstacle convex hull
    for spec in specs:
        r_safe = spec.safe_radius_m(robot_config, extra_margin_m=clearance_buffer_m)
        vals = np.asarray(
            sdf_lse(x_out[start_idx:end_idx], y_out[start_idx:end_idx], spec, alpha=alpha),
            dtype=float,
        )
        if not np.any(vals < r_safe):
            continue

        expand = r_safe + lse_pad
        corners = _expanded_box_corners_world(spec, expand)
        rel_corners = corners - p0[None, :]
        lat_proj = rel_corners[:, 0] * nx + rel_corners[:, 1] * ny

        # Needed lateral displacement from the chord to clear the expanded hull on +n vs -n side
        disp_pos = max(0.0, float(np.max(lat_proj)))
        disp_neg = max(0.0, float(-np.min(lat_proj)))

        center_lat = (spec.x_m - p0[0]) * nx + (spec.y_m - p0[1]) * ny
        # Pick the side that clears the obstacle with the smaller detour;
        # when nearly centered, use prefer_side so homotopy mirror seeds explore both sides.
        if abs(center_lat) < 0.02 and prefer_side < 0:
            side = -1.0 if disp_pos <= disp_neg else 1.0
        else:
            side = 1.0 if disp_pos <= disp_neg else -1.0

        req_offset = disp_pos if side > 0 else disp_neg
        cur_rel_lat = (x_out - p0[0]) * nx + (y_out - p0[1]) * ny
        # Smooth arch vanishing at u=0 and u=1
        window = np.sin(math.pi * u)
        peak_needed = max(0.0, req_offset - float(np.min(side * cur_rel_lat[start_idx:end_idx])))
        x_out[start_idx:end_idx] += side * nx * peak_needed * window[start_idx:end_idx]
        y_out[start_idx:end_idx] += side * ny * peak_needed * window[start_idx:end_idx]

    # Pass 2: Pointwise outward projection along SDF gradient for any remaining interior penetration
    for _ in range(4):
        any_pushed = False
        for spec in specs:
            r_safe = spec.safe_radius_m(robot_config, extra_margin_m=clearance_buffer_m)
            for k in range(start_idx, end_idx):
                val, grad, _ = sdf_lse_grad_and_hessian_numpy(
                    float(x_out[k]), float(y_out[k]), spec, alpha=alpha
                )
                if val >= r_safe:
                    continue
                any_pushed = True
                g_norm = float(np.hypot(grad[0], grad[1]))
                if g_norm > 1e-3:
                    ux_dir, uy_dir = grad[0] / g_norm, grad[1] / g_norm
                else:
                    # Exact symmetry center of the obstacle: push along chosen chord normal
                    center_lat = (spec.x_m - p0[0]) * nx + (spec.y_m - p0[1]) * ny
                    s_dir = -1.0 if center_lat > 0.0 else (1.0 if center_lat < 0.0 else float(prefer_side or 1))
                    ux_dir, uy_dir = s_dir * nx, s_dir * ny
                step = (r_safe - val) / max(g_norm, 0.05) + 0.005
                x_out[k] += step * ux_dir
                y_out[k] += step * uy_dir
        if not any_pushed:
            break

    return x_out, y_out


def route_waypoints_around_obstacles(
    waypoints: Sequence[Tuple[float, float, Optional[float]]],
    obstacles: Any,
    robot_config: Any = 0.0,
    allow_contact_obstacles: Optional[Iterable[str]] = None,
    alpha: float = DEFAULT_LSE_ALPHA,
    clearance_buffer_m: float = 0.015,
    prefer_side: int = 1,
) -> List[Tuple[float, float, Optional[float]]]:
    """Insert unpinned avoidance waypoints so segment chords route outside obstacle convex hulls.

    Existing waypoints and their pinned headings are preserved in order; when a chord
    between consecutive waypoints intersects an active obstacle's keep-out hull, an
    intermediate fly-by waypoint (x, y, None) is inserted outside the expanded hull.
    """
    wp_list = [
        (float(w[0]), float(w[1]), float(w[2]) if len(w) > 2 and w[2] is not None else None)
        for w in waypoints
    ]
    if len(wp_list) < 2:
        return wp_list

    active_specs = filter_active_obstacles(obstacles, allow_contact_obstacles=allow_contact_obstacles)
    if not active_specs:
        return wp_list

    lse_pad = math.log(2.0) / max(float(alpha), 1.0)
    routed: List[Tuple[float, float, Optional[float]]] = [wp_list[0]]

    for i in range(len(wp_list) - 1):
        w0 = wp_list[i]
        w1 = wp_list[i + 1]
        p0 = np.array([w0[0], w0[1]], dtype=float)
        p1 = np.array([w1[0], w1[1]], dtype=float)
        chord = p1 - p0
        chord_len = float(np.hypot(chord[0], chord[1]))
        if chord_len <= 1e-6:
            routed.append(w1)
            continue

        tx, ty = chord[0] / chord_len, chord[1] / chord_len
        nx, ny = -ty, tx

        # Find all obstacles intersected by this chord, ordered along the chord
        hit_specs: List[Tuple[float, ObstacleSpec]] = []
        for spec in active_specs:
            r_safe = spec.safe_radius_m(robot_config, extra_margin_m=clearance_buffer_m)
            if _segment_intersects_expanded_obstacle(p0, p1, spec, r_safe, alpha=alpha):
                proj_along = (spec.x_m - p0[0]) * tx + (spec.y_m - p0[1]) * ty
                hit_specs.append((proj_along, spec))

        hit_specs.sort(key=lambda item: item[0])

        for _, spec in hit_specs:
            r_safe = spec.safe_radius_m(robot_config, extra_margin_m=clearance_buffer_m)
            expand = r_safe + lse_pad
            corners = _expanded_box_corners_world(spec, expand)
            rel = corners - p0[None, :]
            lat_proj = rel[:, 0] * nx + rel[:, 1] * ny

            idx_pos = int(np.argmax(lat_proj))
            idx_neg = int(np.argmin(lat_proj))
            cand_pos = corners[idx_pos] + 0.005 * np.array([nx, ny], dtype=float)
            cand_neg = corners[idx_neg] - 0.005 * np.array([nx, ny], dtype=float)

            # Check if candidates are clear of all active obstacles
            pos_clear = all(
                float(sdf_lse(cand_pos[0], cand_pos[1], other, alpha=alpha))
                >= other.safe_radius_m(robot_config, extra_margin_m=clearance_buffer_m)
                for other in active_specs
            )
            neg_clear = all(
                float(sdf_lse(cand_neg[0], cand_neg[1], other, alpha=alpha))
                >= other.safe_radius_m(robot_config, extra_margin_m=clearance_buffer_m)
                for other in active_specs
            )

            dist_pos = abs(float(lat_proj[idx_pos]))
            dist_neg = abs(float(lat_proj[idx_neg]))
            if pos_clear and not neg_clear:
                chosen = cand_pos
            elif neg_clear and not pos_clear:
                chosen = cand_neg
            elif abs(dist_pos - dist_neg) < 0.02 and prefer_side < 0:
                chosen = cand_neg if dist_pos <= dist_neg else cand_pos
            else:
                chosen = cand_pos if dist_pos <= dist_neg else cand_neg

            # Refine with gradient push if needed so all active obstacles are cleared
            pt = chosen.copy()
            for _ in range(4):
                for other in active_specs:
                    other_safe = other.safe_radius_m(robot_config, extra_margin_m=clearance_buffer_m)
                    val, grad, _ = sdf_lse_grad_and_hessian_numpy(float(pt[0]), float(pt[1]), other, alpha=alpha)
                    if val < other_safe:
                        gn = float(np.hypot(grad[0], grad[1]))
                        if gn > 1e-3:
                            pt += ((other_safe - val) / gn + 0.005) * (grad / gn)
            routed.append((float(pt[0]), float(pt[1]), None))

        routed.append(w1)

    return routed
