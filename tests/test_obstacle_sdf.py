"""
Unit tests for C^2-smooth obstacle Signed Distance Functions (SDF_LSE and
hyperboloid corner-rounding norm), contact deconfliction masks, and obstacle-aware
frontier seed routing (KI-061).
"""

from __future__ import annotations

import math
import unittest

import casadi as ca
import numpy as np

from overboard.core.frontier_seed import (
    detour_segment_samples_outside_obstacles,
    generate_frontier_seed,
    route_waypoints_around_obstacles,
)
from overboard.core.obstacle_sdf import (
    DEFAULT_HYPERBOLOID_EPS,
    DEFAULT_LSE_ALPHA,
    ObstacleSpec,
    filter_active_obstacles,
    hyperboloid_corner_norm,
    is_obstacle_allowed_contact,
    normalize_obstacle,
    normalize_obstacles,
    obstacle_hyperboloid_norm,
    psi_smooth_plus,
    resolve_segment_contact_masks,
    robot_radius_m,
    scaled_obstacle_clearance,
    sdf_lse,
    sdf_lse_box,
    sdf_lse_circle,
    sdf_lse_grad_and_hessian_numpy,
    smooth_abs,
    table_border_obstacles,
)
from overboard.models.robot_model import RobotConfig
from overboard.viz.fields import Obstacle, field_from_dict, load_field


class TestObstacleSdf(unittest.TestCase):
    """Tests for smooth LSE SDF, hyperboloid corner norm, deconfliction masks, and seed routing."""

    def setUp(self) -> None:
        self.robot_config = RobotConfig({})
        self.crane_dict = {
            "name": "mission_model_crane",
            "x": 0.85,
            "y": 0.45,
            "width": 0.20,
            "length": 0.15,
            "margin": 0.02,
        }
        self.rotated_rect_dict = {
            "id": "angled_ramp",
            "name": "Angled Ramp",
            "x": 1.10,
            "y": 0.60,
            "width": 0.24,
            "length": 0.16,
            "margin": 0.015,
            "rot_deg": 35.0,
        }
        self.circle_obs = Obstacle(
            id="m01",
            name="Drone Survey",
            kind="circle",
            x_m=1.152,
            y_m=0.055,
            w_m=0.12,
            h_m=0.12,
            rot_deg=0.0,
        )

    def test_normalize_mission_dict_and_field_model(self) -> None:
        """Mission obstacle dicts and FieldModel Obstacles normalize to ObstacleSpec."""
        spec = normalize_obstacle(self.crane_dict)
        self.assertIsInstance(spec, ObstacleSpec)
        self.assertEqual(spec.name, "mission_model_crane")
        self.assertAlmostEqual(spec.x_m, 0.85)
        self.assertAlmostEqual(spec.y_m, 0.45)
        self.assertAlmostEqual(spec.half_width_m, 0.10)
        self.assertAlmostEqual(spec.half_length_m, 0.075)
        self.assertAlmostEqual(spec.margin_m, 0.02)

        circle_spec = normalize_obstacle(self.circle_obs, default_margin_m=0.01)
        self.assertEqual(circle_spec.kind, "circle")
        self.assertAlmostEqual(circle_spec.radius_m, 0.06)
        self.assertAlmostEqual(circle_spec.margin_m, 0.01)

        field = load_field("2026-27")
        if field is not None:
            specs = normalize_obstacles(field, include_mat_borders=True)
            self.assertGreaterEqual(len(specs), len(field.obstacles) + 4)
            names = {s.name for s in specs}
            self.assertIn("table_border_south", names)
            self.assertIn("table_border_north", names)
            self.assertIn("table_border_west", names)
            self.assertIn("table_border_east", names)

    def test_sdf_lse_sign_inside_and_outside(self) -> None:
        """SDF_LSE is negative inside the box and strictly positive outside."""
        alpha = 35.0
        # Center of crane box (0.85, 0.45), half-extents (0.10, 0.075)
        val_center = sdf_lse(0.85, 0.45, self.crane_dict, alpha=alpha)
        self.assertLess(val_center, -0.03, "Center of box must have negative SDF_LSE")

        # Interior point away from center
        val_inner = sdf_lse(0.82, 0.43, self.crane_dict, alpha=alpha)
        self.assertLess(val_inner, 0.0, "Interior point must have negative SDF_LSE")

        # Points outside all four faces and corners
        outside_points = [
            (0.85 + 0.15, 0.45),        # East of +x face (0.05 m outside)
            (0.85 - 0.18, 0.45),        # West of -x face (0.08 m outside)
            (0.85, 0.45 + 0.125),       # North of +y face (0.05 m outside)
            (0.85, 0.45 - 0.125),       # South of -y face (0.05 m outside)
            (0.85 + 0.15, 0.45 + 0.12), # NE corner quadrant
            (0.0, 0.0),                 # Far away
            (2.0, 1.1),                 # Far away
        ]
        for px, py in outside_points:
            val_out = sdf_lse(px, py, self.crane_dict, alpha=alpha)
            self.assertGreater(val_out, 0.0, f"Outside point {(px, py)} must have positive SDF_LSE")

        # Along face midpoint far from corners, SDF_LSE closely matches normal face distance
        val_east = sdf_lse(0.85 + 0.10 + 0.08, 0.45, self.crane_dict, alpha=alpha)
        self.assertAlmostEqual(val_east, 0.08, delta=2e-3)

        # Circle obstacle sign inside and outside
        val_circle_in = sdf_lse(1.152, 0.055, self.circle_obs, alpha=alpha)
        self.assertLess(val_circle_in, -0.04)
        val_circle_out = sdf_lse(1.152 + 0.15, 0.055, self.circle_obs, alpha=alpha)
        self.assertGreater(val_circle_out, 0.05)

    def test_sdf_lse_gradient_norm_and_psd_hessian_bounds(self) -> None:
        """Verify ||grad SDF_LSE||_2 <= 1 and 0 <= eig(nabla^2 SDF_LSE) <= alpha everywhere."""
        for alpha in (25.0, 35.0, 40.0):
            for obs in (self.crane_dict, self.rotated_rect_dict, self.circle_obs):
                xs = np.linspace(-0.5, 2.5, 19)
                ys = np.linspace(-0.5, 1.5, 15)
                # Also include exact center and exact corners of the obstacle
                spec = normalize_obstacle(obs)
                probe_pts = [(spec.x_m, spec.y_m)]
                for dx in (-spec.half_width_m, 0.0, spec.half_width_m):
                    for dy in (-spec.half_length_m, 0.0, spec.half_length_m):
                        probe_pts.append((spec.x_m + dx, spec.y_m + dy))
                for gx in xs:
                    for gy in ys:
                        probe_pts.append((float(gx), float(gy)))

                for px, py in probe_pts:
                    val, grad, hess = sdf_lse_grad_and_hessian_numpy(px, py, spec, alpha=alpha)
                    self.assertTrue(math.isfinite(val))
                    grad_norm = float(np.linalg.norm(grad))
                    self.assertLessEqual(
                        grad_norm,
                        1.0 + 1e-12,
                        f"Gradient norm {grad_norm} exceeded 1.0 at {(px, py)} for {spec.name}",
                    )
                    # Symmetry of Hessian
                    self.assertAlmostEqual(float(hess[0, 1]), float(hess[1, 0]), places=12)
                    eigvals = np.linalg.eigvalsh(hess)
                    self.assertGreaterEqual(
                        float(eigvals[0]),
                        -1e-10,
                        f"Hessian not PSD (min eig {eigvals[0]}) at {(px, py)}",
                    )
                    self.assertLessEqual(
                        float(eigvals[-1]),
                        alpha + 1e-9,
                        f"Hessian max eigenvalue {eigvals[-1]} exceeded alpha={alpha} at {(px, py)}",
                    )

                # Verify gradient does not vanish near boundary faces (restorative outward push)
                face_pt_x = spec.x_m + spec.half_width_m * math.cos(math.radians(spec.rot_deg))
                face_pt_y = spec.y_m + spec.half_width_m * math.sin(math.radians(spec.rot_deg))
                _, grad_face, _ = sdf_lse_grad_and_hessian_numpy(face_pt_x, face_pt_y, spec, alpha=alpha)
                self.assertGreater(float(np.linalg.norm(grad_face)), 0.70)

    def test_casadi_symbolic_and_numpy_agreement(self) -> None:
        """CasADi SX and MX evaluations, gradients, and Hessians match NumPy across the field."""
        alpha = 35.0
        for obs in (self.crane_dict, self.rotated_rect_dict, self.circle_obs):
            # 1. SX symbolic function
            p_sx = ca.SX.sym("p", 2)
            sdf_sx = sdf_lse(p_sx[0], p_sx[1], obs, alpha=alpha)
            grad_sx = ca.gradient(sdf_sx, p_sx)
            hess_sx = ca.hessian(sdf_sx, p_sx)[0]
            fn_sx = ca.Function("fn_sx", [p_sx], [sdf_sx, grad_sx, hess_sx])

            # 2. MX symbolic function
            p_mx = ca.MX.sym("p", 2)
            sdf_mx = sdf_lse(p_mx[0], p_mx[1], obs, alpha=alpha)
            grad_mx = ca.gradient(sdf_mx, p_mx)
            hess_mx = ca.hessian(sdf_mx, p_mx)[0]
            fn_mx = ca.Function("fn_mx", [p_mx], [sdf_mx, grad_mx, hess_mx])

            test_coords = [
                (0.85, 0.45),
                (0.95, 0.525),
                (1.10, 0.60),
                (1.25, 0.72),
                (0.20, 0.15),
                (15.0, -12.0),  # Far point testing overflow-safe shift
            ]
            for px, py in test_coords:
                val_np, grad_np, hess_np = sdf_lse_grad_and_hessian_numpy(px, py, obs, alpha=alpha)
                v_sx, g_sx, h_sx = fn_sx([px, py])
                v_mx, g_mx, h_mx = fn_mx([px, py])

                self.assertAlmostEqual(val_np, float(v_sx), places=10)
                self.assertAlmostEqual(val_np, float(v_mx), places=10)
                np.testing.assert_allclose(grad_np, np.asarray(g_sx, dtype=float).ravel(), atol=1e-9)
                np.testing.assert_allclose(grad_np, np.asarray(g_mx, dtype=float).ravel(), atol=1e-9)
                np.testing.assert_allclose(hess_np, np.asarray(h_sx, dtype=float), atol=1e-8)
                np.testing.assert_allclose(hess_np, np.asarray(h_mx, dtype=float), atol=1e-8)

            # Vectorized NumPy evaluation matches scalar evaluation
            xs_vec = np.array([c[0] for c in test_coords], dtype=float)
            ys_vec = np.array([c[1] for c in test_coords], dtype=float)
            vals_vec = sdf_lse(xs_vec, ys_vec, obs, alpha=alpha)
            for idx, (px, py) in enumerate(test_coords):
                self.assertAlmostEqual(float(vals_vec[idx]), sdf_lse(px, py, obs, alpha=alpha), places=12)

    def test_hyperboloid_corner_rounding_norm(self) -> None:
        """Secondary hyperboloid corner-rounding norm Phi_eps has unit gradient asymptote and decaying Hessian."""
        eps = DEFAULT_HYPERBOLOID_EPS
        p_sx = ca.SX.sym("p", 2)
        phi_sx = obstacle_hyperboloid_norm(p_sx[0], p_sx[1], self.crane_dict, eps=eps)
        grad_sx = ca.gradient(phi_sx, p_sx)
        hess_sx = ca.hessian(phi_sx, p_sx)[0]
        fn_phi = ca.Function("fn_phi", [p_sx], [phi_sx, grad_sx, hess_sx])

        # Outside the box, Phi_eps > 0 and matches NumPy evaluation
        for px, py in [(0.85, 0.45), (0.95, 0.45), (1.10, 0.65), (1.85, 1.45), (3.85, 3.45)]:
            val_np = obstacle_hyperboloid_norm(px, py, self.crane_dict, eps=eps)
            v_ca, g_ca, h_ca = fn_phi([px, py])
            self.assertAlmostEqual(val_np, float(v_ca), places=10)
            self.assertGreaterEqual(val_np, 0.0)
            g_norm = float(np.linalg.norm(np.asarray(g_ca, dtype=float)))
            self.assertLessEqual(g_norm, 1.0 + 1e-9)

        # Far from the box, ||grad Phi_eps|| -> 1 and ||Hessian|| decays as O(1/r)
        _, g_near, h_near = fn_phi([0.85 + 0.30, 0.45 + 0.30])
        _, g_far, h_far = fn_phi([0.85 + 3.00, 0.45 + 3.00])
        self.assertAlmostEqual(float(np.linalg.norm(np.asarray(g_far, dtype=float))), 1.0, delta=1e-3)
        norm_h_near = float(np.linalg.norm(np.asarray(h_near, dtype=float), ord=2))
        norm_h_far = float(np.linalg.norm(np.asarray(h_far, dtype=float), ord=2))
        self.assertLess(norm_h_far, 0.2 * norm_h_near)

    def test_casadi_opti_expand_and_scaled_clearance(self) -> None:
        """Both LSE and hyperboloid constraints solve cleanly inside ca.Opti with expand=True."""
        for method in ("lse", "hyperboloid"):
            opti = ca.Opti()
            p = opti.variable(2)
            margin = scaled_obstacle_clearance(
                p[0],
                p[1],
                self.crane_dict,
                robot_config=self.robot_config,
                method=method,
            )
            opti.subject_to(margin >= 0.0)
            # Pull point toward obstacle center (0.85, 0.45) from outside
            opti.minimize((p[0] - 0.85) ** 2 + (p[1] - 0.45) ** 2)
            opti.solver("ipopt", {"expand": True, "print_time": False}, {"print_level": 0})
            opti.set_initial(p, [1.20, 0.45])
            sol = opti.solve()
            sol_p = np.asarray(sol.value(p), dtype=float)
            # Solution must sit outside the keep-out boundary
            clearance_val = float(
                scaled_obstacle_clearance(
                    sol_p[0], sol_p[1], self.crane_dict, robot_config=self.robot_config, method=method
                )
            )
            self.assertGreaterEqual(clearance_val, -1e-5)

    def test_allow_contact_obstacles_masking(self) -> None:
        """Intentional contact deconfliction masks exclude allowed obstacles globally, per-waypoint, and per-segment."""
        borders = table_border_obstacles(2.004, 1.143)
        all_obs = [normalize_obstacle(self.crane_dict), normalize_obstacle(self.rotated_rect_dict)] + borders

        # 1. Direct filtering by name or id (case-insensitive)
        self.assertTrue(is_obstacle_allowed_contact(self.crane_dict, ["mission_model_crane"]))
        self.assertTrue(is_obstacle_allowed_contact(self.rotated_rect_dict, ["ANGLED_RAMP"]))
        filtered = filter_active_obstacles(
            all_obs, allow_contact_obstacles=["table_border_south", "mission_model_crane"]
        )
        filtered_names = {o.name for o in filtered}
        self.assertNotIn("table_border_south", filtered_names)
        self.assertNotIn("mission_model_crane", filtered_names)
        self.assertIn("table_border_north", filtered_names)
        self.assertIn("Angled Ramp", filtered_names)

        # 2. Per-segment resolution from waypoint contact_mode="wall_align" and interaction_forces
        waypoints_meta = [
            {"x": 0.50, "y": 0.15, "heading": 0.0},
            {"x": 0.50, "y": 0.08, "heading": -math.pi / 2.0, "contact_mode": "wall_align"},
            {"x": 0.85, "y": 0.45, "heading": 0.0, "allow_contact_obstacles": ["angled_ramp"]},
            {"x": 1.40, "y": 0.60, "heading": 0.0},
        ]
        interaction_forces = [
            {"segment_index": 2, "obstacle": "mission_model_crane", "force_n": 2.5},
        ]
        seg_masks = resolve_segment_contact_masks(
            num_segments=3,
            obstacles=all_obs,
            waypoints=waypoints_meta,
            interaction_forces=interaction_forces,
        )
        self.assertEqual(len(seg_masks), 3)
        # Segment 0 and 1 touch waypoint 1 (near south border with wall_align) -> table_border_south excluded
        seg0_ids = {o.id for o in seg_masks[0]}
        seg1_ids = {o.id for o in seg_masks[1]}
        seg2_ids = {o.id for o in seg_masks[2]}
        self.assertNotIn("table_border_south", seg0_ids)
        self.assertNotIn("table_border_south", seg1_ids)
        self.assertIn("table_border_south", seg2_ids)

        # Waypoint 2 allows angled_ramp -> excluded on segments 1 and 2, active on segment 0
        self.assertIn("angled_ramp", seg0_ids)
        self.assertNotIn("angled_ramp", seg1_ids)
        self.assertNotIn("angled_ramp", seg2_ids)

        # Interaction force on segment 2 against mission_model_crane -> excluded on segment 2 only
        self.assertIn("mission_model_crane", seg0_ids)
        self.assertIn("mission_model_crane", seg1_ids)
        self.assertNotIn("mission_model_crane", seg2_ids)

    def test_frontier_seed_detours_outside_obstacle_convex_hull(self) -> None:
        """Frontier seed generator detours intermediate samples outside obstacle convex hulls."""
        wps = [(0.30, 0.45, 0.0), (1.40, 0.45, 0.0)]
        seg_samples = [20]

        # Without obstacles, straight line passes directly through crane at (0.85, 0.45)
        seed_unconstrained = generate_frontier_seed(
            wps, segment_samples=seg_samples, robot_config=self.robot_config, style="sprint"
        )
        states_unconstrained = seed_unconstrained[1:].reshape(-1, 5)
        min_sdf_unconstrained = float(
            np.min(sdf_lse(states_unconstrained[:, 0], states_unconstrained[:, 1], self.crane_dict))
        )
        self.assertLess(min_sdf_unconstrained, 0.0)

        # With obstacles supplied, interior samples detour outside R_safe
        seed_detoured = generate_frontier_seed(
            wps,
            segment_samples=seg_samples,
            robot_config=self.robot_config,
            style="sprint",
            obstacles=[self.crane_dict],
        )
        self.assertEqual(seed_detoured.shape, seed_unconstrained.shape)
        states_detoured = seed_detoured[1:].reshape(-1, 5)

        # Endpoints remain pinned to waypoints
        self.assertAlmostEqual(float(states_detoured[0, 0]), 0.30, places=6)
        self.assertAlmostEqual(float(states_detoured[0, 1]), 0.45, places=6)
        self.assertAlmostEqual(float(states_detoured[-1, 0]), 1.40, places=6)
        self.assertAlmostEqual(float(states_detoured[-1, 1]), 0.45, places=6)

        r_safe = normalize_obstacle(self.crane_dict).safe_radius_m(self.robot_config)
        interior_sdfs = np.asarray(
            sdf_lse(states_detoured[1:-1, 0], states_detoured[1:-1, 1], self.crane_dict),
            dtype=float,
        )
        self.assertTrue(
            np.all(interior_sdfs >= r_safe),
            f"Interior seed samples violated R_safe={r_safe}: min SDF={np.min(interior_sdfs)}",
        )

        # If obstacle is in allow_contact_obstacles, seed does not detour around it
        seed_allowed = generate_frontier_seed(
            wps,
            segment_samples=seg_samples,
            robot_config=self.robot_config,
            style="sprint",
            obstacles=[self.crane_dict],
            allow_contact_obstacles=["mission_model_crane"],
        )
        np.testing.assert_allclose(seed_allowed, seed_unconstrained, atol=1e-12)

        # Waypoint routing helper inserts an avoidance waypoint outside the obstacle hull
        routed_wps = route_waypoints_around_obstacles(
            wps, obstacles=[self.crane_dict], robot_config=self.robot_config
        )
        self.assertEqual(len(routed_wps), 3)
        mid_wp = routed_wps[1]
        self.assertIsNone(mid_wp[2])
        self.assertGreaterEqual(float(sdf_lse(mid_wp[0], mid_wp[1], self.crane_dict)), r_safe)


if __name__ == "__main__":
    unittest.main()
