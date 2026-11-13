"""Q25 component 1: the UMBmark pair from cw/ccw squares.

The closed form is the primary identification and a Gauss-Newton LSQ on
the exact arc kinematics cross-checks it on the same session. Both are
tested against synthetic squares with known geometry, and an old fit
without the section still loads with the pair absent (Arm A unchanged).
"""

import math
import unittest
from pathlib import Path

from overboard.sysid import fit as fit_mod
from overboard.sysid.digital_twin import DigitalTwinConfig
from overboard.sysid.fit import fit_session, parse_session


def _square_session(k_l, k_r, b_eff_m, b_nom_m=0.0965, side_m=0.5,
                    repeats=3):
    """A session of cw/ccw square end poses for a known geometry."""
    lines = []
    poses = {}
    run_id = 0
    for repeat in range(repeats):
        for direction in ("cw", "ccw"):
            run_id += 1
            end = fit_mod._square_end_pose(
                (k_l + k_r) / 2.0, k_r - k_l, b_eff_m, direction, side_m,
                b_nom_m)
            lines += [
                f"TEST_START square_{direction}",
                f"META,run_id,{run_id}",
                f"META,test,square_{direction}",
                f"META,repeat,{repeat}",
                "META,poses,1",
                "META,wheel_diameter_mm,56",
                "META,axle_track_mm,96",
                f"META,square_side_mm,{int(side_m * 1000)}",
                f"META,square_direction,{direction}",
                "DATA",
                "t_ms,v_cmd_mm_s,w_cmd_deg_s,db_d_mm,db_v_mm_s,db_a_deg,"
                "db_w_deg_s,batt_mv",
                "0,0,0,0,0,0,0,7200",
                "1000,0,0,0,0,0,0,7200",
                "TEST_END,2",
            ]
            poses[str(run_id)] = [{
                "stop": 0,
                "x_m": float(end[0]),
                "y_m": float(end[1]),
                "heading_deg": float(math.degrees(end[2])),
            }]
    return "\n".join(lines) + "\n", poses


class TestWheelGeometry(unittest.TestCase):
    """The UMBmark pair is identified from the cw/ccw square pair."""

    def test_recovers_injected_geometry(self):
        session, poses = _square_session(0.99, 1.01, 0.098)
        result = fit_session(
            parse_session(session), poses=poses, wheel_radius_m=0.028,
            track_width_m=0.0965)["wheel_geometry"]

        self.assertTrue(result["calibrated"])
        self.assertEqual(result["n_repeats"], 3)
        self.assertTrue(result["lsq_agreement"])
        self.assertAlmostEqual(result["kL"], 0.99, delta=0.02)
        self.assertAlmostEqual(result["kR"], 1.01, delta=0.02)
        self.assertAlmostEqual(result["b_eff_m"], 0.098, delta=0.002)

    def test_symmetric_square_is_identity(self):
        session, poses = _square_session(1.0, 1.0, 0.0965)
        result = fit_session(
            parse_session(session), poses=poses, wheel_radius_m=0.028,
            track_width_m=0.0965)["wheel_geometry"]

        self.assertTrue(result["calibrated"])
        self.assertAlmostEqual(result["kL"], 1.0, places=6)
        self.assertAlmostEqual(result["kR"], 1.0, places=6)
        self.assertAlmostEqual(result["b_eff_m"], 0.0965, places=6)

    def test_no_squares_is_uncalibrated(self):
        result = fit_session(
            parse_session("TEST_START static\nMETA,run_id,1\nDATA\n"
                          "t_ms,v_cmd_mm_s\n0,0\nTEST_END,1\n"),
            poses={}, wheel_radius_m=0.028)["wheel_geometry"]

        self.assertFalse(result["calibrated"])

    def test_old_fit_loads_without_geometry(self):
        config = DigitalTwinConfig.from_dict({})

        self.assertIsNone(config.wheel_geometry_tuple())
        self.assertFalse(config.wheel_geometry.calibrated)

    def test_geometry_loads_and_enables(self):
        config = DigitalTwinConfig.from_dict({"wheel_geometry": {
            "calibrated": True, "kL": 0.99, "kR": 1.01,
            "b_eff_m": 0.098, "n_sources": 3}})

        self.assertEqual(config.wheel_geometry_tuple(), (0.99, 1.01, 0.098))
        self.assertTrue(config.enabled)


    def test_square_session_poses_are_degrees(self):
        """The oracle traces are SI/radians; the poses are metres/degrees."""
        from research.q25_session import _end_pose
        trace = [
            {"true_x_m": "0.3", "true_y_m": "0.3",
             "true_heading_rad": "0.0"},
            {"true_x_m": "0.3", "true_y_m": "0.3",
             "true_heading_rad": "-1.5707963267948966"},
        ]
        pose = _end_pose(trace)

        self.assertAlmostEqual(pose["x_m"], 0.0, places=9)
        self.assertAlmostEqual(pose["heading_deg"], -90.0, places=6)


class TestMeasureHelpers(unittest.TestCase):
    """The measure driver's small pure functions."""

    def test_shift_back_returns_mission_frame(self):
        from research.q25_measure import _shift_back
        import csv as csv_mod
        import tempfile
        import os
        path = os.path.join(tempfile.gettempdir(), "q25_shift_test.csv")
        with open(path, "w", newline="") as handle:
            writer = csv_mod.DictWriter(
                handle, fieldnames=["t_ms", "true_x_m", "true_y_m"])
            writer.writeheader()
            writer.writerow({"t_ms": "0", "true_x_m": "1.5",
                             "true_y_m": "0.57"})
        rows = _shift_back(Path(path), 0.5, 0.57)

        self.assertAlmostEqual(float(rows[0]["true_x_m"]), 1.0, places=9)
        self.assertAlmostEqual(float(rows[0]["true_y_m"]), 0.0, places=9)
        with open(path, newline="") as handle:
            reread = list(csv_mod.DictReader(handle))
        self.assertAlmostEqual(float(reread[0]["true_x_m"]), 1.0, places=9)

    def test_twin_csv_maps_envelope_midpoint(self):
        from research import q25_measure
        import csv as csv_mod
        import tempfile
        import os
        path = os.path.join(tempfile.gettempdir(), "q25_twin_test.csv")
        samples = [{"t": 0.0, "x": 0.0, "y": 0.0, "heading": 0.0,
                    "reachability_envelope": {
                        "x_min": 0.0, "x_max": 0.004,
                        "y_min": -0.002, "y_max": 0.002,
                        "theta_min": -0.01, "theta_max": 0.01}}]
        n = q25_measure._twin_csv(samples, Path(path))

        self.assertEqual(n, 1)
        with open(path, newline="") as handle:
            row = list(csv_mod.DictReader(handle))[0]
        self.assertAlmostEqual(float(row["x"]), 0.002, places=9)
        self.assertAlmostEqual(float(row["tube_radius_m"]),
                               0.0028284271247461903, places=9)

    def test_twin_csv_skips_unknown_envelope(self):
        from research import q25_measure
        import tempfile
        import os
        path = os.path.join(tempfile.gettempdir(), "q25_twin_unknown.csv")
        samples = [{"t": 0.0, "x": 0.0, "y": 0.0, "heading": 0.0,
                    "reachability_envelope": {"unknown": True}}]
        self.assertEqual(q25_measure._twin_csv(samples, Path(path)), 0)


try:
    from overboard.verification.immrax_validator import (
        ClosedLoopTickMap, ImmraxValidator)
    from overboard.models.jax_robot_model import JAXRobotConfig
    import jax.numpy as jnp
    HAS_IMMRAX = True
except ImportError:  # pragma: no cover - plain-solve environments
    HAS_IMMRAX = False


@unittest.skipUnless(HAS_IMMRAX, "immrax not installed")
class TestBeliefFirstDefault(unittest.TestCase):
    """Q25-1 lock: belief-first is the default, radii stay with the wiring.

    The untangle (40 missions, intersection) attributes C1's gain to the
    encoder-belief wiring (F-A -231.4mm, ~99.5%) and not to radii in the
    truth kinematics (R-A -1.1mm, -0.2%; B-F -1.0mm). These pins keep the
    wiring while letting radii claim nothing on their own.
    """

    def _five_state_twin(self):
        # Documented accel limit alone selects the 5-state plant (Q11),
        # so the belief rides even before any geometry fit lands.
        return DigitalTwinConfig.from_dict({"actuator": {"straight": {
            "calibrated": False, "accel_limit": 7.8}}})

    def _geom_twin(self):
        return DigitalTwinConfig.from_dict({
            "actuator": {"straight": {
                "calibrated": True, "gain": 1.0,
                "gain_min": 0.99, "gain_max": 1.01,
                "tau_s": 0.02, "accel_limit": 7.8, "n_steps": 3}},
            "wheel_geometry": {
                "calibrated": True, "kL": 1.00065, "kR": 0.99758,
                "b_eff_m": 0.11817, "n_sources": 6},
            "sensors": {"calibrated": True, "gyro_z_bias_deg_s": 0.1},
        })

    def test_tick_map_carries_belief_by_default(self):
        class _Plant:
            xlen = 5

        class _Ctrl:
            def __call__(self, *args, **kwargs):
                raise AssertionError("controller not called in ctor")

        tick = ClosedLoopTickMap(_Plant(), _Ctrl(), 0.0965)
        self.assertTrue(tick.carry_belief)
        self.assertEqual(tick.belief_mode, "estimate")
        self.assertEqual(tick.n_belief, 3)

    def test_five_state_plant_carries_belief_without_opt_in(self):
        cfg = JAXRobotConfig({"robot": {
            "mass": 0.723, "inertia": 0.0024, "track_width": 0.0965,
            "wheel_radius": 0.028, "v_max_rad_s": 18.94,
            "t_max_nm": 0.138, "gearing": 1.0, "cof": 0.95}})
        val = ImmraxValidator(cfg, digital_twin=self._five_state_twin())
        self.assertEqual(val.plant.xlen, 5)
        self.assertTrue(val._carry_belief)
        self.assertEqual(val.belief_mode, "estimate")

    def test_truth_uses_geometry_while_belief_uses_declared_track(self):
        cfg = JAXRobotConfig({"robot": {
            "mass": 0.723, "inertia": 0.0024, "track_width": 0.0965,
            "wheel_radius": 0.028, "v_max_rad_s": 18.94,
            "t_max_nm": 0.138, "gearing": 1.0, "cof": 0.95}})
        val = ImmraxValidator(cfg, digital_twin=self._geom_twin(),
                              propagation="tick", tick_inclusion="jac")
        self.assertTrue(val._carry_belief)
        tick = val.tick_map
        self.assertEqual(tick.wheel_geom, (1.00065, 0.99758, 0.11817))
        # A pure turn: encoder mean 0, difference nonzero. The truth turns
        # on the effective wheelbase; the belief on the declared track.
        plant_x = jnp.array([0.0, 0.0, 0.0, 0.0, 0.02])
        v_true, omega_true = tick._truth_motion(plant_x)
        odo_v, odo_w = tick._belief_rates(plant_x)
        # Asymmetric radii couple a pure encoder turn into a small ground
        # speed in the truth; the belief (declared track) stays at zero.
        self.assertAlmostEqual(float(v_true), 0.02 * (0.99758 - 1.00065) / 4.0,
                               places=9)
        self.assertNotAlmostEqual(float(omega_true), float(odo_w), places=6)
        self.assertAlmostEqual(float(odo_w), 0.02 / 0.0965 + math.radians(0.1),
                               places=6)
        self.assertAlmostEqual(float(odo_v), 0.0, places=9)

    def test_no_fit_fallback_stays_identity(self):
        cfg = JAXRobotConfig({"robot": {
            "mass": 0.723, "inertia": 0.001, "track_width": 0.0965,
            "wheel_radius": 0.028, "v_max_rad_s": 18.94,
            "t_max_nm": 0.138, "gearing": 1.0, "cof": 1.37}})
        val = ImmraxValidator(cfg)
        self.assertIsNone(val.digital_twin_wheel_geom)
        self.assertEqual(val.digital_twin_distance_scale, 1.0)
        self.assertEqual(val.digital_twin_heading_scale, 1.0)
        self.assertEqual(val.digital_twin_gyro_bias_rad_s, 0.0)


if __name__ == "__main__":
    unittest.main()
