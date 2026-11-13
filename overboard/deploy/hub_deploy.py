"""
Push a program to a Pybricks hub and capture what it prints.

The Pybricks IDE (code.pybricks.com) is one client of the documented Pybricks
BLE/USB profile. This module uses the official client library for that
profile, so a hub can be driven from a script instead of a browser tab:

    pip install pybricksdev

    python hub_deploy.py pybricks_code/robot.py
    python hub_deploy.py pybricks_code/robot.py --conn usb --out session.csv

To see what the Bluetooth adapter can see, and which of the devices is a
Pybricks hub, use the IDE's device picker:

    python hub_deploy.py --list-hubs

The captured console output is written verbatim, so a session logged by
``pybricks_code/sysid_digital_twin.py`` can be read by ``sysid_fit.py``
without hand-editing.
"""

import argparse
import asyncio
import base64
import binascii
import csv
import hashlib
import json
import math
import os
import struct
import sys

HUB_HINT = "Install the hub tooling with: pip install pybricksdev"

from overboard.paths import HUB_MISSION_MODULE, HUB_RUNNER

# The decision-score contract: a trajectory may only drive the hub when its
# validation record approves it (score_version 1).
SCORE_VERSION = 1

# The hub needs a moment to push its last console lines out before the
# connection goes away.
_DRAIN_SECONDS = 0.3

# 50 Hz closed-loop execution telemetry schema (KI-064).
TELEMETRY_COLUMNS = (
    "t_ms",
    "v_L",
    "v_R",
    "duty_L",
    "duty_R",
    "yaw_rate_deg_s",
    "pose_x",
    "pose_y",
    "heading",
)
DEFAULT_TELEMETRY_FILENAME = "last_run.csv"
TELEMETRY_ROW_PREFIX = "TELEM,"
TELEMETRY_BIN_PREFIX = "TELEMETRY_BIN,"
TELEMETRY_B64_PREFIX = "TELEMETRY_B64,"
TELEMETRY_START_MARKER = "TELEMETRY_START"
TELEMETRY_END_MARKER = "TELEMETRY_END"
TELEMETRY_MAGIC = b"OBTL"
TELEMETRY_BIN_VERSION = 1
TELEMETRY_BIN_HEADER = struct.Struct("<4sHH")
TELEMETRY_BIN_RECORD = struct.Struct("<9f")

_TELEMETRY_ALIASES = {
    "t_ms": ("t_ms", "time_ms"),
    "v_L": ("v_L", "vl", "v_l", "v_left"),
    "v_R": ("v_R", "vr", "v_r", "v_right"),
    "duty_L": ("duty_L", "duty_l", "u_L", "u_l"),
    "duty_R": ("duty_R", "duty_r", "u_R", "u_r"),
    "yaw_rate_deg_s": ("yaw_rate_deg_s", "yaw_rate", "omega_deg_s", "gyro_z_deg_s"),
    "pose_x": ("pose_x", "x", "x_m"),
    "pose_y": ("pose_y", "y", "y_m"),
    "heading": ("heading", "theta", "heading_rad"),
}


class HubLinkError(RuntimeError):
    """The link to the hub dropped while the program was running.

    The output captured so far is still on disk, so a caller that can work
    with a partial session should catch this and carry on.
    """


class _LineFeed:
    """Turn the hub's output chunks into complete lines for ``on_line``."""

    def __init__(self, on_line):
        self._on_line = on_line
        self._pending = b""

    def __call__(self, chunk):
        self._pending += chunk
        while b"\n" in self._pending:
            line, self._pending = self._pending.split(b"\n", 1)
            self._on_line(line.decode("utf-8", "replace").rstrip("\r"))

    def flush(self):
        if self._pending:
            self._on_line(self._pending.decode("utf-8", "replace").rstrip("\r"))
            self._pending = b""


def _usb_hub():
    """Find a Pybricks hub on USB."""
    from usb.core import find as find_usb
    from pybricksdev.usb import (
        LEGO_USB_VID,
        MINDSTORMS_INVENTOR_USB_PID,
        SPIKE_ESSENTIAL_USB_PID,
        SPIKE_PRIME_USB_PID,
    )

    pids = (SPIKE_PRIME_USB_PID, SPIKE_ESSENTIAL_USB_PID, MINDSTORMS_INVENTOR_USB_PID)

    def is_pybricks(device):
        product = getattr(device, "product", None)
        return (
            device.idVendor == LEGO_USB_VID
            and device.idProduct in pids
            and product is not None
            and product.endswith("Pybricks")
        )

    device = find_usb(custom_match=is_pybricks)
    if device is None:
        raise RuntimeError(
            "No Pybricks hub found on USB. On Windows the hub needs a WinUSB "
            "driver (Zadig); over BLE no driver is needed."
        )
    return device


async def _connect(connection, name):
    """Return an unconnected pybricksdev hub for the requested transport."""
    from pybricksdev.connections.pybricks import PybricksHubBLE, PybricksHubUSB

    if connection == "usb":
        return PybricksHubUSB(_usb_hub())

    from overboard.deploy.hub_ble import find_hub

    # The hub is found by probing what is nearby, the way the Pybricks IDE
    # finds it. pybricksdev's own discovery only accepts an advertisement
    # that already carries the Pybricks service UUID and a local name, which
    # Windows does not usually report.
    device = await find_hub(name)
    return PybricksHubBLE(device)


async def _deploy_async(script_path, connection, name, wait, print_output,
                        stream_path, on_line):
    from pybricksdev.connections.pybricks import HubDisconnectError

    hub = await _connect(connection, name)
    try:
        await hub.connect()
    except Exception as exc:
        raise RuntimeError(
            f"The hub would not take the connection: {exc}\n"
            "Close Pybricks Code (code.pybricks.com) if it is open: it holds "
            "the hub's single Bluetooth connection, and only one central can "
            "be connected at a time. If the hub was just found, try again."
        ) from exc

    stream = None
    subscription = None
    feed = _LineFeed(on_line) if on_line is not None else None
    line_subscription = None
    if stream_path:
        stream = open(stream_path, "wb")
    try:
        if stream is not None:
            # Write the console output as it arrives, so a dropped link
            # costs the last test instead of the whole session.
            subscription = hub.stdout_observable.subscribe(stream.write)
        if feed is not None:
            line_subscription = hub.stdout_observable.subscribe(feed)

        # A running program blocks the download, so stop it first.
        try:
            await hub.stop_user_program()
        except Exception:
            pass  # nothing was running

        try:
            await hub.run(script_path, wait=wait, print_output=print_output)
        except HubDisconnectError as exc:
            raise HubLinkError(str(exc)) from exc
        await asyncio.sleep(_DRAIN_SECONDS)
        return [line.decode("utf-8", "replace") for line in hub.output]
    finally:
        if feed is not None:
            feed.flush()
        if line_subscription is not None:
            line_subscription.dispose()
        if subscription is not None:
            subscription.dispose()
        if stream is not None:
            stream.close()
        try:
            await hub.disconnect()
        except Exception:
            pass  # the hub is already gone


def deploy(script_path, connection="ble", name=None, wait=True, print_output=True,
           stream_path=None, on_line=None):
    """Push a script to the hub, run it, and return the lines it printed.

    connection: "ble" or "usb".
    name: Bluetooth name or address of the hub (BLE only).
    wait: keep the connection until the program stops.
    stream_path: write the console output there as it arrives, so a dropped
    link does not lose the session.
    on_line: called with each console line as it arrives, so a caller can
    follow the run live (the session wire format is untouched).
    """
    try:
        return asyncio.run(
            _deploy_async(script_path, connection, name, wait, print_output,
                          stream_path, on_line)
        )
    except ImportError as exc:
        raise RuntimeError(HUB_HINT) from exc


def trajectory_sha256(config, samples):
    """SHA-256 of the canonical JSON for {"config": ..., "samples": ...}.

    Both the writer and the pusher call this helper, so the hash recorded at
    export and the hash checked at push cannot drift apart.
    """
    payload = {"config": config, "samples": samples}
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def check_trajectory_approval(doc):
    """Return the trajectory's validation record, or raise ValueError.

    A hub run needs an ordinary validator pass or an explicitly accepted
    score (score_version 1), and the recorded hash must still match the
    trajectory in the file. An unvalidated, best-effort, stale or edited
    file is refused here - before anything is written to disk or connected.
    """
    validation = doc.get("validation") if isinstance(doc, dict) else None
    if not isinstance(validation, dict):
        raise ValueError(
            "the trajectory carries no validation record, so it is not "
            "approved for the hub")
    if not validation.get("hub_approved"):
        raise ValueError(
            "the trajectory is not approved for the hub: it needs an ordinary "
            "validator pass or an explicitly accepted score (--accept-score)")
    if validation.get("score_version") != SCORE_VERSION:
        raise ValueError(
            "the trajectory's approval uses unsupported score_version "
            f"{validation.get('score_version')!r}, expected {SCORE_VERSION}")
    if validation.get("propagation", "plant") not in ("plant", "tick"):
        raise ValueError(
            "the trajectory's approval uses unsupported propagation "
            f"{validation.get('propagation')!r}, expected 'plant' or 'tick'")
    traj = doc.get("trajectory") or {}
    expected = validation.get("trajectory_sha256")
    actual = trajectory_sha256(traj.get("config"), traj.get("samples"))
    if not expected or expected != actual:
        raise ValueError(
            "the trajectory does not match the hash its approval was issued "
            "for: the file was edited after it was approved")
    return validation


def push_trajectory(traj_file, connection="ble", name=None, log_path=None,
                    mission_module=None, runner=None, telemetry_path=None):
    """Write the packed mission and push it to the hub.

    The hub entry point is pybricks_code/hub_runner.py; it imports the
    trajectory from pybricks_code/hub_mission.py, so both files travel with
    the push. Returns the console lines the hub printed.

    The trajectory must carry an approval its own hash still matches
    (`check_trajectory_approval`), and that is checked before the mission is
    written, the robot config is synced, or a connection is opened.

    log_path, if given, receives the output as it arrives, so a dropped link
    costs the last test instead of the whole session.

    telemetry_path, if given, receives the parsed 50 Hz execution telemetry
    as a canonical CSV (last_run.csv) upon trajectory completion.
    """
    from overboard.deploy.export import write_compact_python_file

    with open(traj_file, "r", encoding="utf-8") as handle:
        doc = json.load(handle)
    check_trajectory_approval(doc)

    try:
        from overboard.models.robot_model import RobotConfig
        cfg_dict = doc.get("config") or doc.get("robot")
        if not cfg_dict:
            traj = doc.get("trajectory") or {}
            cfg_dict = traj.get("config")
        if cfg_dict:
            RobotConfig(cfg_dict).sync_pybricks_robot_config()
    except Exception:
        pass

    mission_module = mission_module or HUB_MISSION_MODULE
    runner = runner or HUB_RUNNER
    write_compact_python_file(traj_file, str(mission_module))
    if log_path:
        lines = deploy(str(runner), connection=connection, name=name,
                       stream_path=log_path)
    else:
        lines = deploy(str(runner), connection=connection, name=name)
    if telemetry_path is not None:
        capture_telemetry(lines, out_path=telemetry_path)
    return lines


def encode_telemetry_packet(rows):
    """Pack 50 Hz telemetry rows into a compact binary packet.

    Layout (little-endian):
      header: <4sHH (magic b"OBTL", version 1, count)
      record: <9f   (t_ms, v_L, v_R, duty_L, duty_R, yaw_rate_deg_s, pose_x, pose_y, heading)
    """
    count = len(rows)
    if count > 0xFFFF:
        raise ValueError("telemetry binary packet supports at most 65535 rows")
    buf = bytearray(TELEMETRY_BIN_HEADER.size + count * TELEMETRY_BIN_RECORD.size)
    TELEMETRY_BIN_HEADER.pack_into(buf, 0, TELEMETRY_MAGIC, TELEMETRY_BIN_VERSION, count)
    offset = TELEMETRY_BIN_HEADER.size
    for idx, row in enumerate(rows):
        vals = []
        for col in TELEMETRY_COLUMNS:
            val = float(row[col])
            if not math.isfinite(val):
                raise ValueError(f"telemetry row {idx} field {col!r} is not finite")
            vals.append(val)
        TELEMETRY_BIN_RECORD.pack_into(buf, offset, *vals)
        offset += TELEMETRY_BIN_RECORD.size
    return bytes(buf)


def decode_telemetry_packet(blob):
    """Unpack a binary telemetry packet (bytes, hex string, or base64 string).

    Returns a list of canonical telemetry row dicts with finite float values.
    """
    if isinstance(blob, str):
        text = blob.strip()
        for prefix in (TELEMETRY_BIN_PREFIX, TELEMETRY_B64_PREFIX):
            if text.startswith(prefix):
                text = text[len(prefix):].strip()
                break
        if not text:
            raise ValueError("empty telemetry packet")
        # Try hex first if even-length hex digits and starts with "4f42544c" ("OBTL"),
        # otherwise base64.
        lower = text.lower()
        if len(lower) >= 8 and lower.startswith("4f42544c") and len(lower) % 2 == 0:
            try:
                raw = binascii.unhexlify(text)
            except (binascii.Error, ValueError) as exc:
                raise ValueError("invalid hex telemetry packet") from exc
        else:
            try:
                raw = base64.b64decode(text, validate=True)
            except (binascii.Error, ValueError) as exc:
                raise ValueError("invalid base64 telemetry packet") from exc
    elif isinstance(blob, (bytes, bytearray, memoryview)):
        raw = bytes(blob)
    else:
        raise TypeError("telemetry packet must be bytes or encoded string")

    if len(raw) < TELEMETRY_BIN_HEADER.size:
        raise ValueError("telemetry packet is shorter than header")
    magic, version, count = TELEMETRY_BIN_HEADER.unpack_from(raw, 0)
    if magic != TELEMETRY_MAGIC:
        raise ValueError(f"invalid telemetry packet magic {magic!r}")
    if version != TELEMETRY_BIN_VERSION:
        raise ValueError(f"unsupported telemetry packet version {version}")
    expected_size = TELEMETRY_BIN_HEADER.size + count * TELEMETRY_BIN_RECORD.size
    if len(raw) != expected_size:
        raise ValueError(
            f"telemetry packet length {len(raw)} does not match header count {count}"
        )

    rows = []
    offset = TELEMETRY_BIN_HEADER.size
    for _ in range(count):
        vals = TELEMETRY_BIN_RECORD.unpack_from(raw, offset)
        offset += TELEMETRY_BIN_RECORD.size
        if all(math.isfinite(v) for v in vals):
            rows.append(dict(zip(TELEMETRY_COLUMNS, (float(v) for v in vals))))
    return rows


def _resolve_header_mapping(header_cells):
    """Map header column names to indices for TELEMETRY_COLUMNS if compatible."""
    cleaned = [cell.strip() for cell in header_cells]
    lower_to_idx = {name.lower(): idx for idx, name in enumerate(cleaned) if name}
    mapping = {}
    for canonical in TELEMETRY_COLUMNS:
        aliases = _TELEMETRY_ALIASES.get(canonical, (canonical,))
        found_idx = None
        for alias in aliases:
            if alias in cleaned:
                found_idx = cleaned.index(alias)
                break
            if alias.lower() in lower_to_idx:
                found_idx = lower_to_idx[alias.lower()]
                break
        if found_idx is not None:
            mapping[canonical] = found_idx
    # Require at least t_ms, v_L, v_R to recognize a header as a telemetry table
    if "t_ms" in mapping and "v_L" in mapping and "v_R" in mapping:
        has_heading_deg = (
            "heading" not in mapping and "heading_deg" in lower_to_idx
        )
        has_t_s = "t_ms" not in mapping and "t" in lower_to_idx
        return mapping, lower_to_idx, has_heading_deg, has_t_s
    return None, lower_to_idx, False, False


def _row_from_values(values, mapping=None, lower_to_idx=None, has_heading_deg=False):
    """Build a canonical telemetry row dict from numeric values, or None if invalid."""
    if not all(math.isfinite(v) for v in values):
        return None
    if mapping is None:
        if len(values) != len(TELEMETRY_COLUMNS):
            return None
        return dict(zip(TELEMETRY_COLUMNS, (float(v) for v in values)))

    required_max = max(mapping.values(), default=-1)
    if has_heading_deg and lower_to_idx and "heading_deg" in lower_to_idx:
        required_max = max(required_max, lower_to_idx["heading_deg"])
    if len(values) <= required_max:
        return None

    row = {}
    for col in TELEMETRY_COLUMNS:
        if col in mapping:
            row[col] = float(values[mapping[col]])
        elif col == "heading" and has_heading_deg and lower_to_idx:
            row[col] = math.radians(float(values[lower_to_idx["heading_deg"]]))
        else:
            row[col] = 0.0
    return row


def parse_telemetry_lines(lines):
    """Parse 50 Hz telemetry rows from hub console lines.

    Supports:
      - Binary packets on ``TELEMETRY_BIN,<hex_or_b64>`` or ``TELEMETRY_B64,<b64>``
      - Prefixed streaming lines ``TELEM,t_ms,v_L,v_R,duty_L,duty_R,yaw_rate_deg_s,pose_x,pose_y,heading``
      - Bracketed ``TELEMETRY_START`` ... ``TELEMETRY_END`` blocks
      - CSV tables with header ``t_ms,v_L,v_R,duty_L,duty_R,yaw_rate_deg_s,pose_x,pose_y,heading``

    Non-telemetry console output (``POSE,...``, ``EVENT,...``, status lines) and
    corrupted non-finite rows are ignored.
    """
    if isinstance(lines, (str, bytes)):
        if isinstance(lines, bytes):
            lines = lines.decode("utf-8", "replace")
        raw_lines = lines.splitlines()
    else:
        raw_lines = list(lines or ())

    rows = []
    in_block = False
    header_map = None
    lower_to_idx = None
    has_heading_deg = False

    for raw in raw_lines:
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8", "replace")
        line = raw.strip()
        if not line:
            continue

        if line.startswith(TELEMETRY_BIN_PREFIX) or line.startswith(TELEMETRY_B64_PREFIX):
            try:
                rows.extend(decode_telemetry_packet(line))
            except ValueError:
                continue
            continue

        if line.startswith(TELEMETRY_START_MARKER):
            in_block = True
            header_map = None
            lower_to_idx = None
            has_heading_deg = False
            continue

        if line.startswith(TELEMETRY_END_MARKER) or line.startswith("TEST_END"):
            in_block = False
            header_map = None
            lower_to_idx = None
            has_heading_deg = False
            continue

        if line.startswith(TELEMETRY_ROW_PREFIX):
            payload = line[len(TELEMETRY_ROW_PREFIX):].strip()
            parts = [p.strip() for p in payload.split(",")]
            try:
                values = [float(p) for p in parts]
            except ValueError:
                mapped, l_idx, h_deg, _ = _resolve_header_mapping(parts)
                if mapped is not None:
                    header_map = mapped
                    lower_to_idx = l_idx
                    has_heading_deg = h_deg
                continue
            row = _row_from_values(values)
            if row is not None:
                rows.append(row)
            continue

        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 3:
            mapped, l_idx, h_deg, _ = _resolve_header_mapping(parts)
            if mapped is not None:
                header_map = mapped
                lower_to_idx = l_idx
                has_heading_deg = h_deg
                continue

        if header_map is not None or in_block:
            try:
                values = [float(p) for p in parts]
            except ValueError:
                continue
            row = _row_from_values(
                values,
                mapping=header_map,
                lower_to_idx=lower_to_idx,
                has_heading_deg=has_heading_deg,
            )
            if row is not None:
                rows.append(row)

    return rows


def write_telemetry_csv(rows, path=DEFAULT_TELEMETRY_FILENAME):
    """Write 50 Hz telemetry rows to ``last_run.csv`` with canonical columns."""
    out_path = str(path)
    parent = os.path.dirname(os.path.abspath(out_path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(out_path, "w", encoding="utf-8", newline="\n") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(TELEMETRY_COLUMNS)
        for row in rows:
            writer.writerow([f"{float(row.get(col, 0.0)):.6g}" for col in TELEMETRY_COLUMNS])
    return out_path


def read_telemetry_csv(path=DEFAULT_TELEMETRY_FILENAME):
    """Read a telemetry CSV file (``last_run.csv``) into canonical row dicts."""
    with open(path, "r", encoding="utf-8-sig", newline="") as handle:
        text = handle.read()
    rows = parse_telemetry_lines(text)
    return rows


def capture_telemetry(lines, out_path=DEFAULT_TELEMETRY_FILENAME):
    """Parse 50 Hz telemetry from hub console output and write ``last_run.csv``.

    Returns the parsed list of telemetry row dicts.
    """
    rows = parse_telemetry_lines(lines)
    if out_path is not None:
        write_telemetry_csv(rows, out_path)
    return rows


def write_session(lines, path):
    """Write the hub console output verbatim.

    The sysid logger keeps its TEST_START / META / DATA structure in stdout,
    so the file can be read by sysid_fit.py as it is.
    """
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        for line in lines:
            handle.write(line + "\n")
    return path


def list_hubs(name=None):
    """Show the Bluetooth devices around, like the IDE's device picker.

    Returns the exit code: 0 when a hub answered, 1 when none did.
    """
    from overboard.deploy.hub_ble import describe_device, device_names, list_hubs as _list

    wanted = (name or "").strip().lower()

    async def run():
        print("Scanning for Bluetooth devices...")
        hubs = []
        async for device, advertisement, is_hub in _list():
            label = describe_device(device, advertisement)
            marks = []
            if is_hub:
                marks.append("Pybricks hub")
            names = [text.lower()
                     for text in device_names(device, advertisement)]
            if wanted and any(wanted in text for text in names):
                marks.append("named")
            suffix = "   <- " + ", ".join(marks) if marks else ""
            print(f"  {label}{suffix}")
            if is_hub:
                hubs.append(label)
        return hubs

    try:
        hubs = asyncio.run(run())
    except ImportError:
        print(f"error: {HUB_HINT}", file=sys.stderr)
        return 1
    except RuntimeError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    if not hubs:
        print("\nNo Pybricks hub answered. Turn it on, and close Pybricks "
              "Code: only one Bluetooth central can hold the hub's single "
              "connection.")
        return 1
    print(f"\nFound {len(hubs)} Pybricks hub(s).")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Push a program to a Pybricks hub and capture its output."
    )
    parser.add_argument("script", nargs="?",
                        help="Python script to push to the hub.")
    parser.add_argument("--trajectory",
                        help="Trajectory to push instead of a script: the "
                             "packed mission is written and hub_runner.py runs "
                             "it on the hub.")
    parser.add_argument("--conn", choices=("ble", "usb"), default="ble",
                        help="How to reach the hub (default: ble).")
    parser.add_argument("--name", default=None,
                        help="Bluetooth name or address of the hub.")
    parser.add_argument("--list-hubs", action="store_true",
                        help="List the Bluetooth devices around and say which "
                             "one is a Pybricks hub.")
    parser.add_argument("--out", default=None,
                        help="Write the hub console output to this file as it "
                             "arrives.")
    parser.add_argument("--telemetry-out", default=None,
                        help="Write parsed 50 Hz telemetry rows to this CSV "
                             "file (e.g. last_run.csv) on completion.")
    parser.add_argument("--no-wait", action="store_true",
                        help="Return as soon as the program starts, instead of "
                             "waiting for it to finish.")
    args = parser.parse_args(argv)

    if args.list_hubs:
        return list_hubs(args.name)

    if args.trajectory and args.script:
        parser.error("give a script or --trajectory, not both")
    if not args.trajectory and not args.script:
        parser.error("give a script to push, or --trajectory")

    try:
        if args.trajectory:
            if not os.path.exists(args.trajectory):
                print(f"error: trajectory '{args.trajectory}' not found",
                      file=sys.stderr)
                return 1
            lines = push_trajectory(args.trajectory, connection=args.conn,
                                    name=args.name, log_path=args.out,
                                    telemetry_path=args.telemetry_out)
        else:
            lines = deploy(args.script, connection=args.conn, name=args.name,
                           wait=not args.no_wait, stream_path=args.out)
            if args.telemetry_out:
                capture_telemetry(lines, out_path=args.telemetry_out)
    except (RuntimeError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    if args.out:
        print(f"Wrote {len(lines)} lines of hub output to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
