"""
RAMSETE COMPACT EVENT CONTROLLER (Pybricks MicroPython)
-------------------------------------------------------
Event-capable counterpart of ramsete_compact.py.

It reads the same packed bytes blob and adds the reference controller's
Odometry, RamseteController, and KinematicLimiter, plus:
  - Phase 2.3: Optional 50 Hz execution telemetry buffering in Hub RAM
    (<9f: t_ms, v_L, v_R, duty_L, duty_R, yaw_rate_deg_s, pose_x, pose_y, heading)
    emitted cleanly after trajectory completion.
  - Phase 2.4: Type A Wall Datum Alignment (wall_align) stall detection
    (|omega| < 2.0 deg/s for > 50 ms under |duty| >= 25% and |theta_dot| < 1.0 deg/s)
    with atomic dead-reckoning pose reset.

Packed layout, little-endian:
    header: <HH  version, count
    sample: <6f  t, x, y, heading, v, omega

Events are exported separately:
    events = ((sample_index, "name"), ...)

Only ustruct, umath, gc, micropython.const, pybricks.tools, and the three
classes imported from ramsete.py are used. The array module is disabled on
Pybricks, so do not add it here.
"""

import gc
import umath as math
import ustruct
from micropython import const
from pybricks.tools import StopWatch, wait

from ramsete import KinematicLimiter, Odometry, RamseteController

_VERSION = const(1)
_HEADER_SIZE = const(4)
_RECORD_SIZE = const(24)
_HEADER_FMT = "<HH"
_RECORD_FMT = "<6f"
_TIME_FMT = "<f"

_PI = const(3141593) / 1000000.0
_TWO_PI = const(6283185) / 1000000.0
_I1000 = const(1) / 1000.0

# The control period, in milliseconds (50 Hz).
_LOOP_MS = const(20)
_GC_EVERY = const(50)       # Target collection interval (~1 second)
_MIN_GC_SLACK_MS = const(8) # Minimum required idle margin to run GC safely

# 50 Hz Telemetry buffer layout (Phase 2.3):
#   <9f: t_ms, v_L, v_R, duty_L, duty_R, yaw_rate_deg_s, pose_x, pose_y, heading
_TELEM_RECORD_FMT = "<9f"
_TELEM_RECORD_SIZE = const(36)
_TELEM_BIN_HEADER_FMT = "<4sHH"
_TELEM_MAGIC = b"OBTL"
_TELEM_VERSION = const(1)
TELEMETRY_HEADER = "t_ms,v_L,v_R,duty_L,duty_R,yaw_rate_deg_s,pose_x,pose_y,heading"

# Module-level copy of the most recent run's packed telemetry buffer.
LAST_TELEMETRY_BLOB = b""

# Type A Wall Datum Alignment thresholds (Phase 2.4):
WALL_ALIGN_OMEGA_MAX_DEG_S = 2.0
WALL_ALIGN_DUTY_MIN_PCT = 25.0
WALL_ALIGN_GYRO_MAX_DEG_S = 1.0
WALL_ALIGN_HOLD_MIN_MS = const(50)
WALL_ALIGN_DEFAULT_WINDOW_MS = const(250)


def _check_blob(samples):
    """Validate the packed header and return the sample count."""
    if not isinstance(samples, (bytes, bytearray, memoryview)):
        raise ValueError(
            "ramsete_compact_events needs packed trajectory bytes; "
            "use ramsete.py for list-of-dict missions"
        )
    if len(samples) < _HEADER_SIZE:
        raise ValueError("packed trajectory is too short")

    version, count = ustruct.unpack_from(_HEADER_FMT, samples, 0)
    if version != _VERSION:
        raise ValueError("unsupported packed trajectory version")
    if len(samples) != _HEADER_SIZE + count * _RECORD_SIZE:
        raise ValueError("packed trajectory length does not match its header")
    if count < 2:
        raise ValueError("packed trajectory needs at least two samples")
    return count


def _to_duty_pct(duty_val):
    """Normalize a duty value (fractional [-1, 1] or percent [-100, 100]) to percent."""
    mag = abs(float(duty_val))
    if 0.0 < mag <= 1.0:
        return mag * 100.0
    return mag


def is_wall_stall_tick(
    omega_l_deg_s,
    omega_r_deg_s,
    duty_l_pct,
    duty_r_pct,
    yaw_rate_deg_s,
):
    """Return True when a single tick satisfies Type A wall-align stall criteria.

    Mechanical stall criteria (Phase 2.4):
      - Wheel speed: |omega_L| < 2.0 deg/s and |omega_R| < 2.0 deg/s
      - Duty cycle:  max(|duty_L|, |duty_R|) >= 25.0%
      - Gyro rate:   |theta_dot| < 1.0 deg/s
    """
    dl_pct = _to_duty_pct(duty_l_pct)
    dr_pct = _to_duty_pct(duty_r_pct)
    return (
        abs(float(omega_l_deg_s)) < WALL_ALIGN_OMEGA_MAX_DEG_S
        and abs(float(omega_r_deg_s)) < WALL_ALIGN_OMEGA_MAX_DEG_S
        and max(dl_pct, dr_pct) >= WALL_ALIGN_DUTY_MIN_PCT
        and abs(float(yaw_rate_deg_s)) < WALL_ALIGN_GYRO_MAX_DEG_S
    )


def reset_odometry_to_wall(
    odom,
    y_wall=None,
    l_rear=0.0,
    x_wall=None,
    l_x_offset=0.0,
    theta_wall=None,
):
    """Atomically reset hub Odometry dead-reckoning state to a wall datum.

    Updates:
      - y_hat <- y_wall + l_rear  (when y_wall is not None)
      - x_hat <- x_wall + l_x_offset (when x_wall is not None)
      - theta_hat <- theta_wall   (when theta_wall is not None, wrapped to [-pi, pi])
    Also synchronizes odom.last_dist and odom.last_angle with the current
    drivebase accumulators so the next odom.update() starts from zero delta.
    """
    if hasattr(odom, "db") and odom.db is not None:
        odom.last_dist = odom.db.distance() * _I1000
        odom.last_angle = math.radians(-odom.db.angle())
    if x_wall is not None:
        odom.x = float(x_wall) + float(l_x_offset)
    if y_wall is not None:
        odom.y = float(y_wall) + float(l_rear)
    if theta_wall is not None:
        odom.heading = ((float(theta_wall) + _PI) % _TWO_PI) - _PI
    return odom.x, odom.y, odom.heading


def parse_wall_align_spec(spec, ref_x=None, ref_y=None, ref_theta=None):
    """Normalize a wall_align event name or dict into a datum reset specification.

    Supports:
      - dict with keys: y_wall, l_rear, x_wall, l_x_offset, theta_wall,
        window_ms, duty_pct
      - string event names such as:
          "wall_align"
          "wall_align:y=0.0,l_rear=0.08,theta=1.570796"
          "wall_align:x=0.0,l_x=0.08,theta_deg=0.0"
    """
    out = {
        "y_wall": None,
        "l_rear": 0.0,
        "x_wall": None,
        "l_x_offset": 0.0,
        "theta_wall": ref_theta,
        "window_ms": WALL_ALIGN_DEFAULT_WINDOW_MS,
        "duty_pct": 30.0,
    }
    if isinstance(spec, dict):
        if "y_wall" in spec:
            out["y_wall"] = spec["y_wall"]
        elif "y" in spec:
            out["y_wall"] = spec["y"]
        if "l_rear" in spec:
            out["l_rear"] = float(spec["l_rear"])
        elif "back_bumper_m" in spec:
            out["l_rear"] = float(spec["back_bumper_m"])
        if "x_wall" in spec:
            out["x_wall"] = spec["x_wall"]
        elif "x" in spec:
            out["x_wall"] = spec["x"]
        if "l_x_offset" in spec:
            out["l_x_offset"] = float(spec["l_x_offset"])
        elif "l_x" in spec:
            out["l_x_offset"] = float(spec["l_x"])
        if "theta_wall" in spec and spec["theta_wall"] is not None:
            out["theta_wall"] = float(spec["theta_wall"])
        elif "theta" in spec and spec["theta"] is not None:
            out["theta_wall"] = float(spec["theta"])
        elif "theta_deg" in spec and spec["theta_deg"] is not None:
            out["theta_wall"] = math.radians(float(spec["theta_deg"]))
        if "window_ms" in spec and spec["window_ms"] is not None:
            out["window_ms"] = int(spec["window_ms"])
        elif "hold_s" in spec and spec["hold_s"] is not None:
            out["window_ms"] = int(float(spec["hold_s"]) * 1000.0)
        if "duty_pct" in spec and spec["duty_pct"] is not None:
            out["duty_pct"] = float(spec["duty_pct"])
    elif isinstance(spec, str):
        text = spec.strip()
        if ":" in text:
            _, payload = text.split(":", 1)
            for item in payload.split(","):
                if "=" not in item:
                    continue
                k, v = item.split("=", 1)
                k = k.strip().lower()
                v = v.strip()
                try:
                    val = float(v)
                except ValueError:
                    continue
                if k in ("y", "y_wall"):
                    out["y_wall"] = val
                elif k in ("l_rear", "back_bumper_m"):
                    out["l_rear"] = val
                elif k in ("x", "x_wall"):
                    out["x_wall"] = val
                elif k in ("l_x", "l_x_offset"):
                    out["l_x_offset"] = val
                elif k in ("theta", "theta_wall"):
                    out["theta_wall"] = val
                elif k == "theta_deg":
                    out["theta_wall"] = math.radians(val)
                elif k == "window_ms":
                    out["window_ms"] = int(val)
                elif k == "hold_s":
                    out["window_ms"] = int(val * 1000.0)
                elif k in ("duty", "duty_pct"):
                    out["duty_pct"] = val

    # If neither y_wall nor x_wall was explicitly given, infer from reference pose
    if out["y_wall"] is None and out["x_wall"] is None:
        if ref_theta is not None and abs(math.cos(ref_theta)) > abs(math.sin(ref_theta)):
            if ref_x is not None:
                out["x_wall"] = float(ref_x)
            if ref_y is not None:
                out["y_wall"] = float(ref_y)
        else:
            if ref_y is not None:
                out["y_wall"] = float(ref_y)
            if ref_x is not None:
                out["x_wall"] = float(ref_x)

    return out


class WallAlignDetector:
    """Stateful Type A wall-contact stall detector and atomic datum resetter.

    Confirms mechanical stall when |omega_L| < 2.0 deg/s, |omega_R| < 2.0 deg/s,
    |theta_dot| < 1.0 deg/s under |duty| >= 25% for strictly > 50 ms.
    """

    def __init__(
        self,
        y_wall=None,
        l_rear=0.0,
        x_wall=None,
        l_x_offset=0.0,
        theta_wall=None,
        min_stall_ms=WALL_ALIGN_HOLD_MIN_MS,
        window_ms=WALL_ALIGN_DEFAULT_WINDOW_MS,
        duty_pct=30.0,
    ):
        self.y_wall = y_wall
        self.l_rear = float(l_rear)
        self.x_wall = x_wall
        self.l_x_offset = float(l_x_offset)
        self.theta_wall = theta_wall
        self.min_stall_ms = float(min_stall_ms)
        self.window_ms = float(window_ms)
        self.duty_pct = float(duty_pct)
        self.stalled_ms = 0.0
        self.elapsed_ms = 0.0
        self.triggered = False

    @classmethod
    def from_spec(cls, spec, ref_x=None, ref_y=None, ref_theta=None):
        parsed = parse_wall_align_spec(
            spec, ref_x=ref_x, ref_y=ref_y, ref_theta=ref_theta
        )
        return cls(
            y_wall=parsed["y_wall"],
            l_rear=parsed["l_rear"],
            x_wall=parsed["x_wall"],
            l_x_offset=parsed["l_x_offset"],
            theta_wall=parsed["theta_wall"],
            window_ms=parsed["window_ms"],
            duty_pct=parsed["duty_pct"],
        )

    def reset(self):
        self.stalled_ms = 0.0
        self.elapsed_ms = 0.0
        self.triggered = False

    def is_expired(self):
        return self.triggered or (self.elapsed_ms >= self.window_ms)

    def step(
        self,
        dt_ms,
        omega_l_deg_s,
        omega_r_deg_s,
        duty_l_pct,
        duty_r_pct,
        yaw_rate_deg_s,
        odom=None,
    ):
        """Advance detector by dt_ms; atomically reset odom when stall > 50 ms."""
        if self.triggered:
            return True
        dt_val = float(dt_ms) if dt_ms > 0.0 else float(_LOOP_MS)
        self.elapsed_ms += dt_val

        if is_wall_stall_tick(
            omega_l_deg_s,
            omega_r_deg_s,
            duty_l_pct,
            duty_r_pct,
            yaw_rate_deg_s,
        ):
            self.stalled_ms += dt_val
            if self.stalled_ms > self.min_stall_ms:
                self.triggered = True
                if odom is not None:
                    reset_odometry_to_wall(
                        odom,
                        y_wall=self.y_wall,
                        l_rear=self.l_rear,
                        x_wall=self.x_wall,
                        l_x_offset=self.l_x_offset,
                        theta_wall=self.theta_wall,
                    )
                return True
        else:
            self.stalled_ms = 0.0
        return False


async def execute_wall_align(
    drivebase,
    odom,
    spec=None,
    y_wall=None,
    l_rear=0.0,
    x_wall=None,
    l_x_offset=0.0,
    theta_wall=None,
    speed_mm_s=-60.0,
    duty_pct=30.0,
    timeout_ms=WALL_ALIGN_DEFAULT_WINDOW_MS,
    motor_left=None,
    motor_right=None,
    hub=None,
):
    """Execute an active Type A wall-squaring maneuver and reset odometry on stall.

    Drives at speed_mm_s (<= 80 mm/s approach ceiling) until mechanical stall is
    confirmed (|omega| < 2.0 deg/s for > 50 ms under |duty| >= 25% and
    |theta_dot| < 1.0 deg/s), then atomically resets odom to the wall datum.
    Returns True if stall was confirmed and odom was reset, False on timeout.
    """
    if spec is not None:
        detector = WallAlignDetector.from_spec(
            spec,
            ref_x=odom.x if odom is not None else None,
            ref_y=odom.y if odom is not None else None,
            ref_theta=odom.heading if odom is not None else None,
        )
    else:
        detector = WallAlignDetector(
            y_wall=y_wall,
            l_rear=l_rear,
            x_wall=x_wall,
            l_x_offset=l_x_offset,
            theta_wall=theta_wall,
            window_ms=timeout_ms,
            duty_pct=duty_pct,
        )

    has_speed = (
        motor_left is not None
        and motor_right is not None
        and hasattr(motor_left, "speed")
        and hasattr(motor_right, "speed")
    )
    has_angle = (
        motor_left is not None
        and motor_right is not None
        and hasattr(motor_left, "angle")
        and hasattr(motor_right, "angle")
    )
    has_duty = (
        motor_left is not None
        and motor_right is not None
        and hasattr(motor_left, "duty")
        and hasattr(motor_right, "duty")
    )
    has_imu = (
        hub is not None
        and hasattr(hub, "imu")
        and hasattr(hub.imu, "angular_velocity")
    )

    prev_ang_l = float(motor_left.angle()) if has_angle else 0.0
    prev_ang_r = float(motor_right.angle()) if has_angle else 0.0
    prev_dist_mm = float(drivebase.distance()) if hasattr(drivebase, "distance") else 0.0
    prev_db_ang = float(drivebase.angle()) if hasattr(drivebase, "angle") else 0.0
    dt_s = _LOOP_MS * _I1000

    try:
        drivebase.drive(float(speed_mm_s), 0.0)
        while not detector.is_expired():
            await wait(_LOOP_MS)
            if has_speed:
                omega_l_deg_s = float(motor_left.speed())
                omega_r_deg_s = float(motor_right.speed())
            elif has_angle:
                ang_l = float(motor_left.angle())
                ang_r = float(motor_right.angle())
                omega_l_deg_s = (ang_l - prev_ang_l) / dt_s
                omega_r_deg_s = (ang_r - prev_ang_r) / dt_s
                prev_ang_l = ang_l
                prev_ang_r = ang_r
            else:
                cur_dist_mm = float(drivebase.distance())
                d_mm = cur_dist_mm - prev_dist_mm
                prev_dist_mm = cur_dist_mm
                # Convert linear speed (mm/s) on 28 mm wheel radius to deg/s
                v_mm_s = d_mm / dt_s
                omega_l_deg_s = math.degrees((v_mm_s * _I1000) / 0.028)
                omega_r_deg_s = omega_l_deg_s

            if has_imu:
                g_val = hub.imu.angular_velocity()
                yaw_deg_s = float(g_val[2]) if isinstance(g_val, (tuple, list)) else float(g_val)
            else:
                cur_db_ang = float(drivebase.angle())
                yaw_deg_s = -(cur_db_ang - prev_db_ang) / dt_s
                prev_db_ang = cur_db_ang

            if has_duty:
                dl_pct = _to_duty_pct(motor_left.duty())
                dr_pct = _to_duty_pct(motor_right.duty())
            else:
                dl_pct = _to_duty_pct(detector.duty_pct)
                dr_pct = _to_duty_pct(detector.duty_pct)

            if detector.step(
                _LOOP_MS,
                omega_l_deg_s,
                omega_r_deg_s,
                dl_pct,
                dr_pct,
                yaw_deg_s,
                odom=odom,
            ):
                return True
        return False
    finally:
        drivebase.stop()


def unpack_telemetry_buffer(buf):
    """Unpack a raw <9f telemetry buffer into a list of 9-tuples."""
    if not buf:
        return []
    unpack_from = ustruct.unpack_from
    n = len(buf) // _TELEM_RECORD_SIZE
    out = []
    for idx in range(n):
        out.append(unpack_from(_TELEM_RECORD_FMT, buf, idx * _TELEM_RECORD_SIZE))
    return out


def get_last_telemetry():
    """Return the most recent trajectory run's telemetry as a list of 9-tuples."""
    return unpack_telemetry_buffer(LAST_TELEMETRY_BLOB)


def encode_telemetry_binary(buf):
    """Frame a raw <9f telemetry buffer with the OBTL v1 binary header (<4sHH)."""
    count = len(buf) // _TELEM_RECORD_SIZE
    header = ustruct.pack(_TELEM_BIN_HEADER_FMT, _TELEM_MAGIC, _TELEM_VERSION, count)
    return header + bytes(buf)


def _dump_telemetry(buf):
    """Emit buffered 50 Hz telemetry rows to stdout after trajectory completion."""
    if not buf:
        return
    print("TELEMETRY_START")
    print(TELEMETRY_HEADER)
    unpack_from = ustruct.unpack_from
    n = len(buf) // _TELEM_RECORD_SIZE
    for idx in range(n):
        row = unpack_from(_TELEM_RECORD_FMT, buf, idx * _TELEM_RECORD_SIZE)
        print(
            "%.1f,%.4f,%.4f,%.4f,%.4f,%.2f,%.4f,%.4f,%.4f"
            % row
        )
    print("TELEMETRY_END")


def _is_wall_align_event_name(name):
    """Return True if an exported event name designates a Type A wall alignment."""
    if not isinstance(name, str):
        return False
    lower = name.strip().lower()
    return lower == "wall_align" or lower.startswith("wall_align:")


async def follow_trajectory(
    drivebase,
    samples,
    config=None,
    b=2.0,
    zeta=0.7,
    events=None,
    event_map=None,
    debug=False,
    log_telemetry=False,
    motor_left=None,
    motor_right=None,
    hub=None,
    wall_align_events=None,
):
    """Follow a packed trajectory, fire exported events, and optionally buffer 50 Hz telemetry.

    samples: bytes/bytearray blob from --export-format python-compact.
    config: robot configuration for KinematicLimiter (same shape as ramsete.py).
    events: ((sample_index, name), ...) from the generated module.
    event_map: dict mapping event name to a callable, as in ramsete.py.
    log_telemetry: when True, buffer 50 Hz telemetry in Hub RAM and print a
                   TELEMETRY_START ... TELEMETRY_END block after stop().
    motor_left, motor_right: optional Pybricks Motor instances for encoder/load readout.
    hub: optional PrimeHub instance for IMU gyro yaw rate readout.
    wall_align_events: optional dict mapping sample_index or event_name to a
                       wall_align datum specification.

    Returns the final odometry pose as (x, y, heading) in metres and radians.
    """
    global LAST_TELEMETRY_BLOB

    num_pts = _check_blob(samples)
    cfg = config if config else {}

    # Local variable caching to avoid dict lookups in the inner loop
    unpack_from = ustruct.unpack_from
    pack = ustruct.pack
    rec_fmt = _RECORD_FMT
    rec_size = _RECORD_SIZE
    hdr_size = _HEADER_SIZE
    loop_ms = _LOOP_MS
    gc_every = _GC_EVERY
    min_gc_slack = _MIN_GC_SLACK_MS
    pi_val = _PI
    two_pi_val = _TWO_PI
    i1000 = _I1000
    deg = math.degrees
    rad = math.radians
    wait_coro = wait
    collect = gc.collect

    # Unpack sample 0 directly; avoid redundant unpacking and slicing
    t1, x1, y1, h1, v1, w1 = unpack_from(rec_fmt, samples, hdr_size)

    # Unpack sample 1
    p2 = hdr_size + rec_size
    t2, x2, y2, h2, v2, w2 = unpack_from(rec_fmt, samples, p2)

    total_time = unpack_from(
        _TIME_FMT, samples, hdr_size + (num_pts - 1) * rec_size
    )[0]

    odom = Odometry(drivebase, x1, y1, h1)
    controller = RamseteController(b, zeta)
    limiter = KinematicLimiter(cfg)
    n_events = len(events) if events else 0

    track_w = float(cfg.get("track_width", 0.0965))
    wheel_r = float(cfg.get("wheel_radius", 0.028))
    gearing = float(cfg.get("gearing", 1.0))
    v_max_rad_s = float(cfg.get("v_max_rad_s", 19.4))
    t_max_nm = float(cfg.get("t_max_nm", 0.138))
    mass = float(cfg.get("mass", 1.5))
    inertia = float(cfg.get("inertia", 0.001))

    if wall_align_events is None and isinstance(cfg.get("wall_align_events"), dict):
        wall_align_events = cfg.get("wall_align_events")

    has_motor_speed = (
        motor_left is not None
        and motor_right is not None
        and hasattr(motor_left, "speed")
        and hasattr(motor_right, "speed")
    )
    has_motor_angle = (
        motor_left is not None
        and motor_right is not None
        and hasattr(motor_left, "angle")
        and hasattr(motor_right, "angle")
    )
    has_motor_duty = (
        motor_left is not None
        and motor_right is not None
        and hasattr(motor_left, "duty")
        and hasattr(motor_right, "duty")
    )
    has_motor_load = (
        motor_left is not None
        and motor_right is not None
        and hasattr(motor_left, "load")
        and hasattr(motor_right, "load")
    )
    has_imu = (
        hub is not None
        and hasattr(hub, "imu")
        and hasattr(hub.imu, "angular_velocity")
    )

    prev_ang_l = float(motor_left.angle()) if has_motor_angle else 0.0
    prev_ang_r = float(motor_right.angle()) if has_motor_angle else 0.0

    telem_buf = bytearray() if log_telemetry else None
    active_wall_align = None

    watch = StopWatch()
    now_time = watch.time

    # Precalculate first segment geometry and dynamics
    dt_traj = t2 - t1
    inv_dt = (1.0 / dt_traj) if dt_traj > 0.0 else 0.0
    dx = x2 - x1
    dy = y2 - y1
    dh = (h2 - h1 + pi_val) % two_pi_val - pi_val
    vr = 0.5 * (v1 + v2)
    wr = dh * inv_dt

    s_idx = 0
    ev_idx = 0
    last_t = 0.0
    current_v = 0.0
    current_w = 0.0
    next_loop = now_time()

    loop_count = 0
    last_gc_loop = 0
    total_calc = 0.0
    max_calc = 0.0
    max_dt = 0.0

    # Ensure clean heap before the control loop starts
    collect()
    # Disable automatic GC threshold if supported (prevent mid-step GC latency)
    if hasattr(gc, "threshold"):
        gc.threshold(-1)

    print("Mission Start: compact event loop, %dms period..." % loop_ms)

    try:
        while True:
            t_ms_now = now_time()
            t = t_ms_now * i1000
            if t >= total_time:
                break

            calc_start = now_time()

            # Advance waypoint segment only when t >= t2.
            # While t < t2, zero unpacking calls are made.
            while s_idx < num_pts - 2 and t >= t2:
                s_idx += 1
                t1, x1, y1, h1, v1, w1 = t2, x2, y2, h2, v2, w2
                p2 += rec_size
                t2, x2, y2, h2, v2, w2 = unpack_from(rec_fmt, samples, p2)

                dt_traj = t2 - t1
                inv_dt = (1.0 / dt_traj) if dt_traj > 0.0 else 0.0
                dx = x2 - x1
                dy = y2 - y1
                dh = (h2 - h1 + pi_val) % two_pi_val - pi_val
                vr = 0.5 * (v1 + v2)
                wr = dh * inv_dt

            # Interpolate state along current segment
            alpha = (t - t1) * inv_dt if dt_traj > 0.0 else 0.0
            if alpha < 0.0:
                alpha = 0.0
            elif alpha > 1.0:
                alpha = 1.0

            xr = x1 + alpha * dx
            yr = y1 + alpha * dy
            tr = (h1 + alpha * dh + pi_val) % two_pi_val - pi_val

            # Fire events attached to samples reached so far
            while ev_idx < n_events and events[ev_idx][0] <= s_idx:
                ev = events[ev_idx]
                ev_sample_idx = ev[0]
                ev_idx += 1
                event_name = ev[1]
                if debug:
                    print("[%.2fs] Event triggered: %s" % (t, event_name))

                # Activate Type A wall alignment if designated by event name or map
                wa_spec = None
                if isinstance(wall_align_events, dict):
                    if ev_sample_idx in wall_align_events:
                        wa_spec = wall_align_events[ev_sample_idx]
                    elif event_name in wall_align_events:
                        wa_spec = wall_align_events[event_name]
                if wa_spec is None and _is_wall_align_event_name(event_name):
                    wa_spec = event_name
                if wa_spec is not None:
                    active_wall_align = WallAlignDetector.from_spec(
                        wa_spec, ref_x=xr, ref_y=yr, ref_theta=tr
                    )

                if event_map:
                    fn = event_map.get(event_name)
                    if fn:
                        fn()

            # Also check sample-indexed wall_align_events even when events tuple is empty
            if (
                active_wall_align is None
                and isinstance(wall_align_events, dict)
                and s_idx in wall_align_events
            ):
                active_wall_align = WallAlignDetector.from_spec(
                    wall_align_events[s_idx], ref_x=xr, ref_y=yr, ref_theta=tr
                )

            # Tick-level interval average with T/2 = 10 ms lead cancels ZOH hold lag
            t_mid = t + 0.010
            is_final_stop = (s_idx >= num_pts - 2) and (abs(v2) < 1e-4)
            if is_final_stop and t_mid >= t2:
                vr = 0.0
                wr = 0.0
            elif dt_traj > 0.0:
                alpha_mid = (t_mid - t1) * inv_dt
                if alpha_mid < 0.0:
                    alpha_mid = 0.0
                elif alpha_mid > 1.0:
                    alpha_mid = 1.0
                vr = v1 + alpha_mid * (v2 - v1)
                wr = dh * inv_dt
            else:
                vr = 0.0
                wr = 0.0

            prev_x, prev_y, prev_h = odom.x, odom.y, odom.heading
            odom.update()
            v_cmd, w_cmd = controller.calculate(
                odom.x, odom.y, odom.heading,
                xr, yr, tr, vr, wr,
            )

            dt = t - last_t
            prev_v = current_v
            prev_w = current_w
            if dt > 0.0:
                v_cmd, w_cmd = limiter.limit(
                    v_cmd, w_cmd, current_v, current_w, dt
                )
                if dt > max_dt:
                    max_dt = dt

            last_t = t
            current_v = v_cmd
            current_w = w_cmd

            drivebase.drive(v_cmd * 1000.0, deg(-w_cmd))

            # Evaluate 50 Hz telemetry / wall-align signals when active
            if telem_buf is not None or active_wall_align is not None:
                dt_eff = dt if dt > 1e-6 else (loop_ms * i1000)

                # 1. Wheel speeds (v_L, v_R in m/s; omega_L, omega_R in deg/s)
                if has_motor_speed:
                    omega_l_deg_s = float(motor_left.speed()) / gearing
                    omega_r_deg_s = float(motor_right.speed()) / gearing
                    v_l = rad(omega_l_deg_s) * wheel_r
                    v_r = rad(omega_r_deg_s) * wheel_r
                elif has_motor_angle:
                    ang_l = float(motor_left.angle())
                    ang_r = float(motor_right.angle())
                    omega_l_deg_s = ((ang_l - prev_ang_l) / dt_eff) / gearing
                    omega_r_deg_s = ((ang_r - prev_ang_r) / dt_eff) / gearing
                    prev_ang_l = ang_l
                    prev_ang_r = ang_r
                    v_l = rad(omega_l_deg_s) * wheel_r
                    v_r = rad(omega_r_deg_s) * wheel_r
                else:
                    d_odom_s = math.sqrt(
                        (odom.x - prev_x) ** 2 + (odom.y - prev_y) ** 2
                    )
                    d_odom_h = (odom.heading - prev_h + pi_val) % two_pi_val - pi_val
                    if d_odom_s > 1e-7 or abs(d_odom_h) > 1e-7:
                        sign_v = -1.0 if v_cmd < 0.0 else 1.0
                        v_m = sign_v * (d_odom_s / dt_eff)
                        w_m = d_odom_h / dt_eff
                    else:
                        v_m = v_cmd
                        w_m = w_cmd
                    v_l = v_m - 0.5 * w_m * track_w
                    v_r = v_m + 0.5 * w_m * track_w
                    omega_l_deg_s = deg(v_l / wheel_r)
                    omega_r_deg_s = deg(v_r / wheel_r)

                # 2. Yaw rate (CCW-positive, deg/s)
                if has_imu:
                    gyro_val = hub.imu.angular_velocity()
                    if isinstance(gyro_val, (tuple, list)):
                        yaw_rate_deg_s = float(gyro_val[2])
                    else:
                        yaw_rate_deg_s = float(gyro_val)
                else:
                    d_odom_h = (odom.heading - prev_h + pi_val) % two_pi_val - pi_val
                    if abs(d_odom_h) > 1e-7:
                        yaw_rate_deg_s = deg(d_odom_h / dt_eff)
                    else:
                        yaw_rate_deg_s = deg(w_cmd)

                # 3. Duty cycles (duty_L, duty_R in [-1, 1])
                omega_m_l = gearing * (v_l / wheel_r)
                omega_m_r = gearing * (v_r / wheel_r)
                if has_motor_duty:
                    raw_dl = float(motor_left.duty())
                    raw_dr = float(motor_right.duty())
                    duty_l = raw_dl * 0.01 if abs(raw_dl) > 1.05 else raw_dl
                    duty_r = raw_dr * 0.01 if abs(raw_dr) > 1.05 else raw_dr
                elif has_motor_load and t_max_nm > 1e-6 and v_max_rad_s > 1e-6:
                    tau_l_nm = float(motor_left.load()) * 0.001
                    tau_r_nm = float(motor_right.load()) * 0.001
                    duty_l = (tau_l_nm / t_max_nm) + (omega_m_l / v_max_rad_s)
                    duty_r = (tau_r_nm / t_max_nm) + (omega_m_r / v_max_rad_s)
                else:
                    a_c = (v_cmd - prev_v) / dt_eff
                    alpha_c = (w_cmd - prev_w) / dt_eff
                    f_tot = mass * a_c
                    m_tot = inertia * alpha_c
                    f_r = 0.5 * (f_tot + 2.0 * m_tot / track_w)
                    f_l = f_tot - f_r
                    tau_l_nm = (f_l * wheel_r) / gearing
                    tau_r_nm = (f_r * wheel_r) / gearing
                    duty_l = (
                        (tau_l_nm / t_max_nm) + (omega_m_l / v_max_rad_s)
                        if (t_max_nm > 1e-6 and v_max_rad_s > 1e-6)
                        else 0.0
                    )
                    duty_r = (
                        (tau_r_nm / t_max_nm) + (omega_m_r / v_max_rad_s)
                        if (t_max_nm > 1e-6 and v_max_rad_s > 1e-6)
                        else 0.0
                    )

                if duty_l > 1.0:
                    duty_l = 1.0
                elif duty_l < -1.0:
                    duty_l = -1.0
                if duty_r > 1.0:
                    duty_r = 1.0
                elif duty_r < -1.0:
                    duty_r = -1.0

                # 4. Type A Wall Datum Alignment check
                if active_wall_align is not None:
                    dl_pct = duty_l * 100.0
                    dr_pct = duty_r * 100.0
                    if (
                        not has_motor_duty
                        and not has_motor_load
                        and max(abs(dl_pct), abs(dr_pct)) < WALL_ALIGN_DUTY_MIN_PCT
                    ):
                        dl_pct = active_wall_align.duty_pct
                        dr_pct = active_wall_align.duty_pct
                    if active_wall_align.step(
                        dt_eff * 1000.0,
                        omega_l_deg_s,
                        omega_r_deg_s,
                        dl_pct,
                        dr_pct,
                        yaw_rate_deg_s,
                        odom=odom,
                    ):
                        if debug:
                            print(
                                "WALL_ALIGN,%.3f,%.4f,%.4f,%.2f"
                                % (t, odom.x, odom.y, deg(odom.heading))
                            )
                        active_wall_align = None
                    elif active_wall_align.is_expired():
                        active_wall_align = None

                # 5. Buffer 50 Hz telemetry sample in Hub RAM
                if telem_buf is not None:
                    telem_buf.extend(
                        pack(
                            _TELEM_RECORD_FMT,
                            float(t_ms_now),
                            float(v_l),
                            float(v_r),
                            float(duty_l),
                            float(duty_r),
                            float(yaw_rate_deg_s),
                            float(odom.x),
                            float(odom.y),
                            float(odom.heading),
                        )
                    )

            dur = now_time() - calc_start
            total_calc += dur
            if dur > max_calc:
                max_calc = dur
            loop_count += 1

            if debug:
                print(
                    "LOG,%.3f,%.4f,%.4f,%.4f,%.4f"
                    % (t, odom.x, odom.y, xr, yr)
                )

            # Fixed-rate heartbeat synchronization
            next_loop += loop_ms
            slack = next_loop - now_time()

            # Deterministic GC: only collect when due AND plenty of slack remains.
            # If slack is tight, defer to the next tick to prevent overrunning.
            if (loop_count - last_gc_loop) >= gc_every and slack > min_gc_slack:
                collect()
                last_gc_loop = loop_count
                slack = next_loop - now_time()

            if slack > 0:
                await wait_coro(slack)
            else:
                next_loop = now_time()
                await wait_coro(1)

    finally:
        drivebase.stop()
        if hasattr(gc, "threshold"):
            gc.threshold(-1)

    # Fire any events attached to the final sample (KI-012)
    while ev_idx < n_events:
        ev = events[ev_idx]
        ev_idx += 1
        event_name = ev[1]
        if debug:
            print("Event triggered: %s" % event_name)
        if event_map:
            fn = event_map.get(event_name)
            if fn:
                fn()

    if telem_buf is not None:
        LAST_TELEMETRY_BLOB = bytes(telem_buf)
        _dump_telemetry(telem_buf)
    else:
        LAST_TELEMETRY_BLOB = b""

    print("Trajectory complete.")
    if loop_count > 0:
        print("--- Compact Event Metrics ---")
        print("Samples:", num_pts, "Packed bytes:", len(samples))
        print("Total Loops:", loop_count)
        print("Avg Loop Time (ms):", (total_time * 1000.0) / loop_count)
        print("Max Loop Time (ms):", max_dt * 1000.0)
        print("Avg Math Calc Time (ms):", total_calc / loop_count)
        print("Max Math Calc Time (ms):", max_calc)
        print("-----------------------------")

    odom.update()
    return odom.x, odom.y, odom.heading
