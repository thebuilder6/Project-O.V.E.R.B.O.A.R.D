"""
RAMSETE COMPACT CONTROLLER (Pybricks MicroPython)
-------------------------------------------------
RAM-lean pathing controller for packed trajectories.

This module is the eventless counterpart of ramsete_compact_events.py.
It delegates directly to ramsete_compact_events.follow_trajectory with events=None,
while forwarding optional 50 Hz telemetry buffering (Phase 2.3) and Type A
wall-datum alignment (Phase 2.4).

Packed layout, little-endian:
    header: <HH  version, count
    sample: <6f  t, x, y, heading, v, omega
"""

from micropython import const
from ramsete import KinematicLimiter, Odometry, RamseteController
import ramsete_compact_events
from ramsete_compact_events import (
    _VERSION,
    _HEADER_SIZE,
    _RECORD_SIZE,
    _HEADER_FMT,
    _RECORD_FMT,
    _TIME_FMT,
    _TELEM_RECORD_FMT,
    _TELEM_RECORD_SIZE,
    TELEMETRY_HEADER,
    WALL_ALIGN_OMEGA_MAX_DEG_S,
    WALL_ALIGN_DUTY_MIN_PCT,
    WALL_ALIGN_GYRO_MAX_DEG_S,
    WALL_ALIGN_HOLD_MIN_MS,
    WALL_ALIGN_DEFAULT_WINDOW_MS,
    WallAlignDetector,
    _check_blob,
    encode_telemetry_binary,
    execute_wall_align,
    get_last_telemetry,
    is_wall_stall_tick,
    parse_wall_align_spec,
    reset_odometry_to_wall,
    unpack_telemetry_buffer,
)

_LOOP_MS = const(20)


async def follow_trajectory(
    drivebase,
    samples,
    config=None,
    b=2.0,
    zeta=0.7,
    debug=False,
    log_telemetry=False,
    motor_left=None,
    motor_right=None,
    hub=None,
    wall_align_events=None,
):
    """Follow a packed trajectory without events (delegates to ramsete_compact_events)."""
    return await ramsete_compact_events.follow_trajectory(
        drivebase,
        samples,
        config=config,
        b=b,
        zeta=zeta,
        events=None,
        event_map=None,
        debug=debug,
        log_telemetry=log_telemetry,
        motor_left=motor_left,
        motor_right=motor_right,
        hub=hub,
        wall_align_events=wall_align_events,
    )
