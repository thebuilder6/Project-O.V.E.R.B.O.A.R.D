"""
CORNER-BOX ZERO-TAPE SYSTEM IDENTIFICATION RUNNER (KI-059)
----------------------------------------------------------
Robot-side datum homing, atomic T1-T5 micro-trials, early-stall safety
watchdog, and South/West wall-contact ground-truth readout.

Compatible with Pybricks Hub MicroPython:
- NO ``array`` module (uses ``bytearray`` + ``ustruct``).
- Synchronous top-level execution (no blocking ``wait()`` inside ``run_task``).
"""

import gc
import ustruct
import umath as math

from pybricks.parameters import Button, Color
from pybricks.tools import StopWatch, wait

from robot_config import (
    hub,
    motorLeft,
    motorRight,
    drivebase,
    WHEEL_DIAMETER_MM,
    AXLE_TRACK_MM,
)
from odometry import Odometry

gc.collect()

try:
    from sysid_selection import SELECTED, AUTO_START
except ImportError:
    SELECTED = None
    AUTO_START = False

try:
    from sysid_selection import TIER
except ImportError:
    TIER = 2


CONTROL_MS = 20
SAMPLE_MS = 10
DEG_TO_RAD = 0.017453292519943295

# Corner-Box geometry & safety constants
SQUARE_SIDE_MM = 250
SQUARE_SPEED_MM_S = 140
SQUARE_TURN_DEG_S = 60
SQUARE_SETTLE_MS = 300

DATUM_BACK_SPEED_MM_S = -40
CONTACT_BACK_SPEED_MM_S = -30
DATUM_STALL_DUTY_PCT = 40.0
EARLY_STALL_DUTY_PCT = 60.0
STALL_OMEGA_RAD_S = 0.05
DATUM_YAW_RATE_DEG_S = 0.05
DATUM_SETTLE_MS = 150
WEST_PULL_FORWARD_MM = 50

CORNER_BOX_HEADER = (
    "t_ms,loop_ms,v_cmd_mm_s,w_cmd_deg_s,duty_l,duty_r,l_deg,r_deg,"
    "gyro_z_rad_s,ax_m_s2,ay_m_s2,batt_mv,batt_ma,l_load_mNm,r_load_mNm"
)
CORNER_BOX_COLS = 15

_RUN_ID = 0
_REPEAT = 0
_FIRST_WAIT = True


def _selected(trial_id, name):
    if SELECTED is None:
        return True
    return (
        trial_id in SELECTED
        or trial_id.lower() in SELECTED
        or name in SELECTED
    )


def _motor_angle_deg(motor):
    try:
        return float(motor.angle())
    except Exception:
        return 0.0


def _motor_load_mnm(motor):
    try:
        return float(motor.load())
    except Exception:
        return 0.0


def _set_open_loop_duty(duty_l, duty_r):
    """Drive motors at open-loop duty cycle if supported, else DriveBase speed."""
    if hasattr(motorLeft, "dc") and hasattr(motorRight, "dc"):
        motorLeft.dc(duty_l)
        motorRight.dc(duty_r)
    else:
        v_cmd = 0.5 * (duty_l + duty_r) * 6.0
        w_cmd = (duty_r - duty_l) * 1.8
        drivebase.drive(v_cmd, w_cmd)


def _wait_for_start(name, instructions, auto_advance=False):
    global _FIRST_WAIT
    first = _FIRST_WAIT
    _FIRST_WAIT = False
    gc.collect()
    hub.light.on(Color.YELLOW)
    print("")
    print("=" * 50)
    print("READY FOR:", name)
    print("SETUP:", instructions)
    if (first and AUTO_START) or (auto_advance and not first):
        print("Auto-starting", name)
        print("=" * 50)
    else:
        print("Press CENTER to start. BLUETOOTH is emergency stop.")
        print("=" * 50)
        while Button.CENTER not in hub.buttons.pressed():
            wait(10)
        while Button.CENTER in hub.buttons.pressed():
            wait(10)
    hub.light.on(Color.RED)
    wait(200)


def _print_metadata(name, trial_id, notes="", poses=0, extra=None):
    global _RUN_ID
    _RUN_ID += 1
    print("TEST_START", name)
    print("META,run_id,%d" % _RUN_ID)
    print("META,test,%s" % name)
    print("META,trial_id,%s" % trial_id)
    print("META,repeat,%d" % _REPEAT)
    print("META,notes,%s" % notes.replace(",", ";"))
    print("META,poses,%d" % poses)
    print("META,wheel_diameter_mm,%d" % WHEEL_DIAMETER_MM)
    print("META,axle_track_mm,%s" % str(AXLE_TRACK_MM))
    if extra:
        for key in sorted(extra):
            print("META,%s,%s" % (key, extra[key]))
    print("META,battery_mv,%d" % hub.battery.voltage())
    print("META,mem_free,%d" % gc.mem_free())
    print("DATA")


def _dump(buf, cols):
    record_size = cols * 4
    rows = len(buf) // record_size
    fmt = "<%df" % cols
    for i in range(rows):
        v = ustruct.unpack_from(fmt, buf, i * record_size)
        print(
            "%.2f,%.2f,%.2f,%.2f,%.1f,%.1f,%.1f,%.1f,"
            "%.5f,%.3f,%.3f,%.0f,%.0f,%.1f,%.1f"
            % (
                v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7],
                v[8], v[9], v[10], v[11], v[12], v[13], v[14],
            )
        )
    print("TEST_END", rows)


def _wall_back_until_stall(
    v_back_mm_s=DATUM_BACK_SPEED_MM_S,
    stall_duty_pct=DATUM_STALL_DUTY_PCT,
    omega_thresh_rad_s=STALL_OMEGA_RAD_S,
    yaw_thresh_deg_s=DATUM_YAW_RATE_DEG_S,
    settle_ms=DATUM_SETTLE_MS,
    timeout_ms=6000,
):
    """Back gently into a wall until wheel velocity and yaw rate settle at stall.

    Returns ``(stalled, s_l_m, s_r_m)`` where ``s_l_m, s_r_m`` are signed
    forward wheel displacements (m) from the start of the backing maneuver
    to full wall square.
    """
    r_m = (WHEEL_DIAMETER_MM / 2000.0)
    l0 = _motor_angle_deg(motorLeft)
    r0 = _motor_angle_deg(motorRight)
    prev_l = l0
    prev_r = r0

    watch = StopWatch()
    watch.reset()
    start = watch.time()
    prev_t = start
    stalled_ms = 0
    stalled = False

    while True:
        now = watch.time()
        elapsed = now - start
        if elapsed >= timeout_ms:
            break

        drivebase.drive(v_back_mm_s, 0)
        wait(SAMPLE_MS)
        now = watch.time()
        dt_s = max((now - prev_t) / 1000.0, 1e-3)

        cur_l = _motor_angle_deg(motorLeft)
        cur_r = _motor_angle_deg(motorRight)
        omega_l = abs((cur_l - prev_l) * DEG_TO_RAD / dt_s)
        omega_r = abs((cur_r - prev_r) * DEG_TO_RAD / dt_s)
        prev_l = cur_l
        prev_r = cur_r
        prev_t = now

        gyro = hub.imu.angular_velocity()
        yaw_rate_deg_s = abs(gyro[2])
        load_pct = max(abs(_motor_load_mnm(motorLeft)), abs(_motor_load_mnm(motorRight)), abs(v_back_mm_s))

        if (
            load_pct >= stall_duty_pct
            and omega_l <= omega_thresh_rad_s
            and omega_r <= omega_thresh_rad_s
            and yaw_rate_deg_s <= yaw_thresh_deg_s
        ):
            stalled_ms += int(dt_s * 1000.0)
            if stalled_ms >= settle_ms:
                stalled = True
                break
        else:
            stalled_ms = 0

    drivebase.drive(0, 0)
    wait(150)
    drivebase.stop()

    s_l_m = (_motor_angle_deg(motorLeft) - l0) * DEG_TO_RAD * r_m
    s_r_m = (_motor_angle_deg(motorRight) - r0) * DEG_TO_RAD * r_m
    return stalled, s_l_m, s_r_m


def datum_home(touch_west=False, timeout_ms=6000):
    """Step 1: Self-zeroing datum homing against the South (and optional West) wall."""
    stalled_south, s_l, s_r = _wall_back_until_stall(
        v_back_mm_s=DATUM_BACK_SPEED_MM_S,
        timeout_ms=timeout_ms,
    )
    stalled_west = False
    if touch_west:
        # Pull forward 50 mm, turn 90 deg CW (facing East, rear to West), back into West wall
        drivebase.reset(0, 0)
        drivebase.drive(80, 0)
        wait(int(WEST_PULL_FORWARD_MM * 1000 // 80))
        drivebase.drive(0, 60)
        wait(1500)
        stalled_west, _, _ = _wall_back_until_stall(
            v_back_mm_s=DATUM_BACK_SPEED_MM_S,
            timeout_ms=timeout_ms,
        )
        # Pull off West wall and turn 90 deg CCW back to North
        drivebase.drive(80, 0)
        wait(int(WEST_PULL_FORWARD_MM * 1000 // 80))
        drivebase.drive(0, -60)
        wait(1500)
        stalled_south, s_l, s_r = _wall_back_until_stall(
            v_back_mm_s=DATUM_BACK_SPEED_MM_S,
            timeout_ms=timeout_ms,
        )

    drivebase.reset(0, 0)
    print(
        "DATUM_HOMED,south=%d,west=%d,s_l_m=%.5f,s_r_m=%.5f"
        % (1 if stalled_south else 0, 1 if stalled_west else 0, s_l, s_r)
    )
    return {
        "stalled_south": stalled_south,
        "stalled_west": stalled_west,
        "s_l_m": s_l,
        "s_r_m": s_r,
    }


def contact_readout(direction="cw", s_y_nom_m=0.0, s_x_nom_m=0.05, timeout_ms=6000):
    """Step 3: Contact-based ground truth readout against South and West walls."""
    track_w_m = AXLE_TRACK_MM / 1000.0
    side_m = SQUARE_SIDE_MM / 1000.0

    # 1. Back slowly into South wall -> heading misalignment + longitudinal travel
    _, s_l_contact_m, s_r_contact_m = _wall_back_until_stall(
        v_back_mm_s=CONTACT_BACK_SPEED_MM_S,
        timeout_ms=timeout_ms,
    )
    s_y_m = 0.5 * (abs(s_l_contact_m) + abs(s_r_contact_m))

    # 2. Pull forward 50 mm, turn 90 deg CW, back into West wall -> lateral travel
    drivebase.drive(80, 0)
    wait(int(WEST_PULL_FORWARD_MM * 1000 // 80))
    drivebase.drive(0, 0)
    wait(150)
    drivebase.drive(0, 60)
    wait(1500)
    drivebase.drive(0, 0)
    wait(150)
    _, s_l_west_m, s_r_west_m = _wall_back_until_stall(
        v_back_mm_s=CONTACT_BACK_SPEED_MM_S,
        timeout_ms=timeout_ms,
    )
    s_x_m = 0.5 * (abs(s_l_west_m) + abs(s_r_west_m))

    raw_sin = (s_r_contact_m - s_l_contact_m) / max(track_w_m, 1e-6)
    if raw_sin > 1.0:
        raw_sin = 1.0
    elif raw_sin < -1.0:
        raw_sin = -1.0
    delta_theta_rad = math.asin(raw_sin)
    delta_theta_deg = math.degrees(delta_theta_rad)
    delta_y_m = s_y_m - s_y_nom_m
    delta_x_m = s_x_m - s_x_nom_m
    x_start_m = delta_y_m
    y_start_m = -delta_x_m

    print(
        "CONTACT_READOUT,%s,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.4f"
        % (
            direction,
            s_l_contact_m,
            s_r_contact_m,
            s_y_m,
            s_y_nom_m,
            s_x_m,
            s_x_nom_m,
            track_w_m,
            side_m,
        )
    )
    print("POSE,%.5f,%.5f,%.3f" % (x_start_m, y_start_m, delta_theta_deg))
    return {
        "direction": direction,
        "s_L_contact_m": s_l_contact_m,
        "s_R_contact_m": s_r_contact_m,
        "s_y_m": s_y_m,
        "s_y_nom_m": s_y_nom_m,
        "s_x_m": s_x_m,
        "s_x_nom_m": s_x_nom_m,
        "x_m": x_start_m,
        "y_m": y_start_m,
        "heading_deg": delta_theta_deg,
    }


def _run_micro_trial(
    name,
    trial_id,
    duration_ms,
    command_fn,
    instructions,
    notes="",
    target_distance_m=0.35,
    extra=None,
    auto_advance=False,
    after_fn=None,
):
    """Execute one micro-trial with 100 Hz telemetry and early-stall watchdog."""
    _wait_for_start(name, instructions, auto_advance=auto_advance)
    drivebase.reset(0, 0)
    r_m = WHEEL_DIAMETER_MM / 2000.0
    l0 = _motor_angle_deg(motorLeft)
    r0 = _motor_angle_deg(motorRight)
    prev_l = l0
    prev_r = r0

    buf = bytearray()
    watch = StopWatch()
    watch.reset()
    start = watch.time()
    next_control = start
    next_sample = start
    last_sample = start

    v_cmd = 0.0
    w_cmd = 0.0
    duty_l = 0.0
    duty_r = 0.0
    cum_dist_m = 0.0
    stalled_ticks = 0
    early_stall_abort = False

    while True:
        now = watch.time()
        t = now - start
        if t >= duration_ms:
            break

        if now >= next_control:
            v_cmd, w_cmd, duty_l, duty_r, is_open_loop = command_fn(t)
            if is_open_loop:
                _set_open_loop_duty(duty_l, duty_r)
            else:
                drivebase.drive(v_cmd, w_cmd)
            next_control += CONTROL_MS
            if next_control <= now:
                next_control = now + CONTROL_MS

        if now >= next_sample:
            dt_ms = max(now - last_sample, 1)
            dt_s = dt_ms / 1000.0
            cur_l = _motor_angle_deg(motorLeft)
            cur_r = _motor_angle_deg(motorRight)
            dl_rad = (cur_l - prev_l) * DEG_TO_RAD
            dr_rad = (cur_r - prev_r) * DEG_TO_RAD
            omega_l = abs(dl_rad / dt_s)
            omega_r = abs(dr_rad / dt_s)
            cum_dist_m += 0.5 * (abs(dl_rad) + abs(dr_rad)) * r_m
            prev_l = cur_l
            prev_r = cur_r

            gyro = hub.imu.angular_velocity()
            accel = hub.imu.acceleration()
            buf.extend(
                ustruct.pack(
                    "<15f",
                    t,
                    dt_ms,
                    v_cmd,
                    w_cmd,
                    duty_l,
                    duty_r,
                    cur_l,
                    cur_r,
                    gyro[2] * DEG_TO_RAD,
                    accel[0] / 1000.0,
                    accel[1] / 1000.0,
                    hub.battery.voltage(),
                    hub.battery.current(),
                    _motor_load_mnm(motorLeft),
                    _motor_load_mnm(motorRight),
                )
            )
            last_sample = now
            next_sample += SAMPLE_MS
            if next_sample <= now:
                next_sample = now + SAMPLE_MS

            # Early stall watchdog: duty >= 60%, |omega| <= 0.05 rad/s at < 85% target
            progress = cum_dist_m / max(target_distance_m, 1e-6)
            if (
                progress < 0.85
                and max(abs(duty_l), abs(duty_r)) >= EARLY_STALL_DUTY_PCT
                and min(omega_l, omega_r) <= STALL_OMEGA_RAD_S
            ):
                stalled_ticks += 1
                if stalled_ticks >= 15:
                    early_stall_abort = True
                    break
            else:
                stalled_ticks = 0

        slack = next_sample - watch.time()
        if slack > 0:
            wait(slack)

    drivebase.drive(0, 0)
    wait(200)
    drivebase.stop()

    meta_extra = dict(extra) if extra else {}
    meta_extra["target_distance_m"] = "%.4f" % target_distance_m
    if early_stall_abort:
        meta_extra["early_stall_abort"] = "1"

    _print_metadata(
        name,
        trial_id,
        notes=notes,
        poses=1 if after_fn is not None else 0,
        extra=meta_extra,
    )
    if after_fn is not None and not early_stall_abort:
        after_fn()
    print(CORNER_BOX_HEADER)
    _dump(buf, CORNER_BOX_COLS)


def run_t1_straight_step(auto_advance=False):
    """[T1: Straight Step] (5s): 100% duty forward/reverse 500 ms bursts."""
    segments = (
        (400, 0.0, 0.0, 0.0, 0.0),
        (500, 600.0, 0.0, 100.0, 100.0),
        (600, 0.0, 0.0, 0.0, 0.0),
        (500, -600.0, 0.0, -100.0, -100.0),
        (600, 0.0, 0.0, 0.0, 0.0),
        (500, 400.0, 0.0, 70.0, 70.0),
        (600, 0.0, 0.0, 0.0, 0.0),
        (500, -400.0, 0.0, -70.0, -70.0),
        (800, 0.0, 0.0, 0.0, 0.0),
    )

    def cmd(t_ms):
        elapsed = 0
        for dur, v_c, w_c, dl, dr in segments:
            if t_ms < elapsed + dur:
                return v_c, w_c, dl, dr, True
            elapsed += dur
        return 0.0, 0.0, 0.0, 0.0, False

    _run_micro_trial(
        "t1_straight_step",
        "T1",
        5000,
        cmd,
        "Clear 0.5 m space. Robot bursts forward and back in place.",
        notes="100% duty step forward/reverse bursts",
        target_distance_m=0.35,
        auto_advance=auto_advance,
    )


def run_t2_cw_spin(auto_advance=True):
    """[T2: CW Spin] (5s): In-place 360 deg CW spin."""
    segments = (
        (300, 0.0, 0.0, 0.0, 0.0),
        (2000, 0.0, 180.0, 75.0, -75.0),
        (700, 0.0, 0.0, 0.0, 0.0),
        (1200, 0.0, 90.0, 45.0, -45.0),
        (800, 0.0, 0.0, 0.0, 0.0),
    )

    def cmd(t_ms):
        elapsed = 0
        for dur, v_c, w_c, dl, dr in segments:
            if t_ms < elapsed + dur:
                return v_c, w_c, dl, dr, False
            elapsed += dur
        return 0.0, 0.0, 0.0, 0.0, False

    spin_arc_m = 2.0 * math.pi * (AXLE_TRACK_MM / 2000.0)
    _run_micro_trial(
        "t2_cw_spin",
        "T2",
        5000,
        cmd,
        "Robot spins 360 deg clockwise in place.",
        notes="in-place 360 deg CW spin",
        target_distance_m=spin_arc_m,
        auto_advance=auto_advance,
    )


def run_t3_ccw_spin(auto_advance=True):
    """[T3: CCW Spin] (5s): In-place 360 deg CCW spin."""
    segments = (
        (300, 0.0, 0.0, 0.0, 0.0),
        (2000, 0.0, -180.0, -75.0, 75.0),
        (700, 0.0, 0.0, 0.0, 0.0),
        (1200, 0.0, -90.0, -45.0, 45.0),
        (800, 0.0, 0.0, 0.0, 0.0),
    )

    def cmd(t_ms):
        elapsed = 0
        for dur, v_c, w_c, dl, dr in segments:
            if t_ms < elapsed + dur:
                return v_c, w_c, dl, dr, False
            elapsed += dur
        return 0.0, 0.0, 0.0, 0.0, False

    spin_arc_m = 2.0 * math.pi * (AXLE_TRACK_MM / 2000.0)
    _run_micro_trial(
        "t3_ccw_spin",
        "T3",
        5000,
        cmd,
        "Robot spins 360 deg counter-clockwise in place.",
        notes="in-place 360 deg CCW spin",
        target_distance_m=spin_arc_m,
        auto_advance=auto_advance,
    )


def _run_wall_square(direction, auto_advance=False):
    is_cw = direction == "cw"
    name = "t4_wall_square_cw" if is_cw else "t5_wall_square_ccw"
    tid = "T4" if is_cw else "T5"
    turn_rate = SQUARE_TURN_DEG_S if is_cw else -SQUARE_TURN_DEG_S
    leg_ms = SQUARE_SIDE_MM * 1000 // SQUARE_SPEED_MM_S
    turn_ms = 90 * 1000 // SQUARE_TURN_DEG_S

    segments = []
    for _ in range(4):
        segments.append((leg_ms, float(SQUARE_SPEED_MM_S), 0.0, 55.0, 55.0))
        segments.append((SQUARE_SETTLE_MS, 0.0, 0.0, 0.0, 0.0))
        turn_duty = 45.0 if is_cw else -45.0
        segments.append((turn_ms, 0.0, float(turn_rate), turn_duty, -turn_duty))
        segments.append((SQUARE_SETTLE_MS, 0.0, 0.0, 0.0, 0.0))

    total_ms = sum(s[0] for s in segments)

    def cmd(t_ms):
        elapsed = 0
        for dur, v_c, w_c, dl, dr in segments:
            if t_ms < elapsed + dur:
                return v_c, w_c, dl, dr, False
            elapsed += dur
        return 0.0, 0.0, 0.0, 0.0, False

    datum_home(touch_west=False)
    _run_micro_trial(
        name,
        tid,
        total_ms,
        cmd,
        "0.6 m x 0.6 m South-West table corner. Robot homes, runs 250 mm "
        + direction.upper()
        + " square, and touches walls for readout.",
        notes="250 mm corner-box square with wall-contact readout",
        target_distance_m=4.0 * (SQUARE_SIDE_MM / 1000.0),
        extra={
            "square_side_mm": SQUARE_SIDE_MM,
            "square_direction": direction,
        },
        auto_advance=auto_advance,
        after_fn=lambda: contact_readout(direction=direction, s_y_nom_m=0.0, s_x_nom_m=0.05),
    )


def run_t4_wall_square_cw(auto_advance=False):
    """[T4: Wall Square CW] (10s): 250 mm CW square + wall-contact readout."""
    _run_wall_square("cw", auto_advance=auto_advance)


def run_t5_wall_square_ccw(auto_advance=True):
    """[T5: Wall Square CCW] (10s): 250 mm CCW square + wall-contact readout."""
    _run_wall_square("ccw", auto_advance=auto_advance)


def run_corner_box_suite(tier=None):
    """Run Tier 1 (T1-T3) or Tier 2 (T1-T5) Corner-Box calibration."""
    active_tier = TIER if tier is None else int(tier)
    hub.system.set_stop_button((Button.BLUETOOTH,))
    hub.light.on(Color.BLUE)
    print("Corner-Box Zero-Tape SysId runner (Tier %d)" % active_tier)

    if _selected("T1", "t1_straight_step"):
        run_t1_straight_step(auto_advance=False)
    if _selected("T2", "t2_cw_spin"):
        run_t2_cw_spin(auto_advance=True)
    if _selected("T3", "t3_ccw_spin"):
        run_t3_ccw_spin(auto_advance=True)

    if active_tier >= 2:
        if _selected("T4", "t4_wall_square_cw"):
            run_t4_wall_square_cw(auto_advance=False)
        if _selected("T5", "t5_wall_square_ccw"):
            run_t5_wall_square_ccw(auto_advance=True)

    hub.light.on(Color.GREEN)
    print("Corner-Box SysId complete.")


if __name__ == "__main__" or __name__ == "sysid_corner_box":
    if hasattr(gc, "mem_free"):
        run_corner_box_suite()
