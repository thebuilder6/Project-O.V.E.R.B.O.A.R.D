"""
Pybricks MicroPython DriveBase Script Importer & Sandboxed Mock-Device Recorder.

Parses and executes standard FLL Pybricks ``DriveBase`` scripts inside a
restricted AST + mock-device sandbox without requiring physical hardware:
  - Extracts ``drivebase.straight(distance)``, ``drivebase.turn(angle)``,
    ``drivebase.curve(radius, angle)``, ``drivebase.arc(radius, angle)``,
    ``drivebase.settings(straight_speed, straight_acceleration, turn_rate, turn_acceleration)``,
    and ``drivebase.use_gyro(True/False)``.
  - Resolves procedural Python constructs: ``for``/``while`` loops, functions
    (sync and ``async def``), arithmetic expressions, variable assignments, and
    conditionals.
  - Falls back safely on dynamic sensor-wait loops (e.g. ``while sensor.reflection() > 20:``)
    and attachment motor actuations, marking them as ``action`` stroke boundaries.
  - Parses ``#Alignment:`` metadata comments into start-pose hints ``(x_0, y_0, theta_0)``
    and detects sequential speed-split deceleration sequences.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass, field
import inspect
import math
from pathlib import Path
import re
import types
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from overboard.models.pybricks_drivebase import (
    DEFAULT_DT_S,
    DEFAULT_SETTLE_TIME_S,
    DEFAULT_STRAIGHT_ACCEL_MM_S2,
    DEFAULT_STRAIGHT_SPEED_MM_S,
    DEFAULT_TURN_ACCEL_DEG_S2,
    DEFAULT_TURN_RATE_DEG_S,
    _unpack_accel_pair,
    synthesize_pybricks_trajectory,
)


# Standard FLL mat dimensions (metres), matching overboard/viz/fields.py
FLL_MAT_WIDTH_M: float = 2.004
FLL_MAT_HEIGHT_M: float = 1.143
DEFAULT_START_POSE: Tuple[float, float, float] = (0.20, 0.20, 0.0)

ALLOWED_IMPORT_ROOTS = frozenset(
    {
        "pybricks",
        "math",
        "umath",
        "ustruct",
        "struct",
        "micropython",
        "time",
        "utime",
        "urandom",
        "random",
        "gc",
        "robot_config",
    }
)

FORBIDDEN_BUILTINS = frozenset(
    {
        "eval",
        "exec",
        "compile",
        "open",
        "input",
        "__import__",
        "getattr",
        "setattr",
        "delattr",
        "globals",
        "locals",
        "vars",
        "dir",
        "breakpoint",
        "memoryview",
    }
)

SENSOR_WAIT_METHOD_NAMES = frozenset(
    {
        "reflection",
        "color",
        "hsv",
        "ambient",
        "distance",
        "presence",
        "force",
        "pressed",
        "buttons",
        "stalled",
        "done",
        "imu",
        "heading",
        "tilt",
        "angular_velocity",
        "acceleration",
        "ready",
    }
)

ACTION_COMMENT_KEYWORDS = (
    "push",
    "gentle",
    "slow",
    "align",
    "square",
    "wall",
    "mission",
    "drop",
    "latch",
    "flip",
    "collect",
    "intake",
    "deliver",
    "hook",
    "actuate",
    "lever",
    "stall",
)


class PybricksScriptError(ValueError):
    """Raised when a Pybricks script contains syntax or sandbox security violations."""


@dataclass
class DriveBaseSettings:
    """Snapshot of Pybricks DriveBase trajectory generator settings."""

    straight_speed_mm_s: float = DEFAULT_STRAIGHT_SPEED_MM_S
    straight_acceleration_mm_s2: Tuple[float, float] = (
        DEFAULT_STRAIGHT_ACCEL_MM_S2,
        DEFAULT_STRAIGHT_ACCEL_MM_S2,
    )
    turn_rate_deg_s: float = DEFAULT_TURN_RATE_DEG_S
    turn_acceleration_deg_s2: Tuple[float, float] = (
        DEFAULT_TURN_ACCEL_DEG_S2,
        DEFAULT_TURN_ACCEL_DEG_S2,
    )
    use_gyro: bool = False

    def copy(self) -> "DriveBaseSettings":
        return DriveBaseSettings(
            straight_speed_mm_s=float(self.straight_speed_mm_s),
            straight_acceleration_mm_s2=(
                float(self.straight_acceleration_mm_s2[0]),
                float(self.straight_acceleration_mm_s2[1]),
            ),
            turn_rate_deg_s=float(self.turn_rate_deg_s),
            turn_acceleration_deg_s2=(
                float(self.turn_acceleration_deg_s2[0]),
                float(self.turn_acceleration_deg_s2[1]),
            ),
            use_gyro=bool(self.use_gyro),
        )

    def tuple_mm_deg(self) -> Tuple[float, Any, float, Any]:
        """Return the 4-tuple ``drivebase.settings()`` returns in Pybricks."""
        sa = self.straight_acceleration_mm_s2
        ta = self.turn_acceleration_deg_s2
        sa_out: Any = sa[0] if abs(sa[0] - sa[1]) < 1e-9 else sa
        ta_out: Any = ta[0] if abs(ta[0] - ta[1]) < 1e-9 else ta
        return (
            float(self.straight_speed_mm_s),
            sa_out,
            float(self.turn_rate_deg_s),
            ta_out,
        )

    def as_dict(self) -> Dict[str, Any]:
        return {
            "straight_speed_mm_s": float(self.straight_speed_mm_s),
            "straight_acceleration_mm_s2": [
                float(self.straight_acceleration_mm_s2[0]),
                float(self.straight_acceleration_mm_s2[1]),
            ],
            "turn_rate_deg_s": float(self.turn_rate_deg_s),
            "turn_acceleration_deg_s2": [
                float(self.turn_acceleration_deg_s2[0]),
                float(self.turn_acceleration_deg_s2[1]),
            ],
            "use_gyro": bool(self.use_gyro),
        }


@dataclass
class RecordedCommand:
    """Single command recorded on the DriveBase command tape."""

    index: int
    command: str
    args: Dict[str, Any]
    then: str = "HOLD"
    wait: bool = True
    settings: Dict[str, Any] = field(default_factory=dict)
    lineno: Optional[int] = None
    comment: Optional[str] = None
    stroke_role: str = "transit"
    boundary_reason: Optional[str] = None
    is_speed_split: bool = False
    speed_split_group: Optional[int] = None

    def as_dict(self) -> Dict[str, Any]:
        return {
            "index": int(self.index),
            "command": str(self.command),
            "args": dict(self.args),
            "then": str(self.then),
            "wait": bool(self.wait),
            "settings": dict(self.settings),
            "lineno": self.lineno,
            "comment": self.comment,
            "stroke_role": str(self.stroke_role),
            "boundary_reason": self.boundary_reason,
            "is_speed_split": bool(self.is_speed_split),
            "speed_split_group": self.speed_split_group,
        }


@dataclass
class AlignmentMetadata:
    """Start-pose metadata extracted from ``#Alignment:`` script comments."""

    comments: List[Dict[str, Any]] = field(default_factory=list)
    start_pose: Tuple[float, float, float] = DEFAULT_START_POSE
    confidence: str = "default"
    clues: List[str] = field(default_factory=list)
    raw_text: str = ""

    def as_dict(self) -> Dict[str, Any]:
        return {
            "comments": list(self.comments),
            "start_pose": [
                float(self.start_pose[0]),
                float(self.start_pose[1]),
                float(self.start_pose[2]),
            ],
            "start_pose_deg": {
                "x_m": float(self.start_pose[0]),
                "y_m": float(self.start_pose[1]),
                "heading_rad": float(self.start_pose[2]),
                "heading_deg": float(math.degrees(self.start_pose[2])),
            },
            "confidence": str(self.confidence),
            "clues": list(self.clues),
            "raw_text": str(self.raw_text),
        }


@dataclass
class PybricksScriptImportResult:
    """Structured result of parsing and recording a Pybricks script."""

    commands: List[RecordedCommand]
    motion_commands: List[RecordedCommand]
    start_pose: Tuple[float, float, float]
    alignment: AlignmentMetadata
    wheel_diameter_mm: Optional[float] = None
    axle_track_mm: Optional[float] = None
    final_settings: DriveBaseSettings = field(default_factory=DriveBaseSettings)
    speed_split_sequences: List[Dict[str, Any]] = field(default_factory=list)
    action_boundaries: List[Dict[str, Any]] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

    def as_dict(self) -> Dict[str, Any]:
        return {
            "commands": [c.as_dict() for c in self.commands],
            "motion_commands": [c.as_dict() for c in self.motion_commands],
            "start_pose": [
                float(self.start_pose[0]),
                float(self.start_pose[1]),
                float(self.start_pose[2]),
            ],
            "alignment": self.alignment.as_dict(),
            "wheel_diameter_mm": self.wheel_diameter_mm,
            "axle_track_mm": self.axle_track_mm,
            "final_settings": self.final_settings.as_dict(),
            "speed_split_sequences": list(self.speed_split_sequences),
            "action_boundaries": list(self.action_boundaries),
            "warnings": list(self.warnings),
        }


_ALIGNMENT_RE = re.compile(
    r"^\s*#\s*(?:alignment|align|start[_\s-]*pose|start)\s*:\s*(.+)$",
    re.IGNORECASE,
)

_ORDINAL_WORDS = {
    "first": 1,
    "1st": 1,
    "second": 2,
    "2nd": 2,
    "third": 3,
    "3rd": 3,
    "fourth": 4,
    "4th": 4,
    "fifth": 5,
    "5th": 5,
    "sixth": 6,
    "6th": 6,
}


def parse_alignment_comments(
    source: str,
    default_pose: Tuple[float, float, float] = DEFAULT_START_POSE,
) -> AlignmentMetadata:
    """Extract ``#Alignment:`` metadata comments and map them to a start pose ``(x0, y0, theta0)``."""
    comments: List[Dict[str, Any]] = []
    for idx, line in enumerate(source.splitlines(), start=1):
        m = _ALIGNMENT_RE.match(line)
        if m:
            comments.append({"lineno": idx, "text": m.group(1).strip()})

    if not comments:
        return AlignmentMetadata(
            comments=[],
            start_pose=(float(default_pose[0]), float(default_pose[1]), float(default_pose[2])),
            confidence="default",
            clues=[],
            raw_text="",
        )

    combined = " ; ".join(c["text"] for c in comments)
    low = combined.lower()
    x0, y0, th0 = float(default_pose[0]), float(default_pose[1]), float(default_pose[2])
    clues: List[str] = []
    explicit_coords = False

    # 1. Check explicit numeric key=value coordinates if present
    mx = re.search(r"\bx(?:_m|_mm)?\s*=\s*(-?\d+(?:\.\d+)?)\s*(mm|cm|m)?", low)
    my = re.search(r"\by(?:_m|_mm)?\s*=\s*(-?\d+(?:\.\d+)?)\s*(mm|cm|m)?", low)
    mth = re.search(
        r"\b(?:heading|theta|angle)(?:_deg|_rad)?\s*=\s*(-?\d+(?:\.\d+)?)\s*(deg|rad)?",
        low,
    )

    def _to_m(val_str: str, unit: Optional[str], key_hint: str) -> float:
        val = float(val_str)
        if unit == "mm" or key_hint.endswith("_mm") or abs(val) > 10.0:
            return val / 1000.0
        if unit == "cm":
            return val / 100.0
        return val

    if mx:
        x0 = _to_m(mx.group(1), mx.group(2), mx.group(0))
        explicit_coords = True
        clues.append(f"x={x0:.3f}m")
    if my:
        y0 = _to_m(my.group(1), my.group(2), my.group(0))
        explicit_coords = True
        clues.append(f"y={y0:.3f}m")
    if mth:
        raw_ang = float(mth.group(1))
        unit = mth.group(2)
        if unit == "rad" or "rad" in mth.group(0):
            th0 = raw_ang
        else:
            th0 = math.radians(raw_ang)
        explicit_coords = True
        clues.append(f"heading={math.degrees(th0):.1f}deg")

    # 2. Natural-language FLL launch area & grid line heuristics
    if not explicit_coords:
        # Left (red / west) vs Right (blue / east) launch area
        if any(k in low for k in ("blue", "right launch", "right home", "right side", "east")):
            x0 = 1.65
            y0 = 0.18
            th0 = math.pi / 2.0
            clues.append("right_launch_area (blue)")
        elif any(k in low for k in ("red", "left launch", "left home", "left side", "west")):
            x0 = 0.25
            y0 = 0.18
            th0 = math.pi / 2.0
            clues.append("left_launch_area (red)")

        # Grid / thick line offset clues (e.g. "third thick line from the blue arc")
        for word, num in _ORDINAL_WORDS.items():
            if f"{word} thick line" in low or f"{word} line" in low:
                clues.append(f"line_offset={num}")
                if x0 > 1.0:
                    x0 = round(1.80 - num * 0.05, 3)
                else:
                    x0 = round(0.15 + num * 0.05, 3)
                break

        if "right corner" in low:
            clues.append("datum=right_corner")
        elif "left corner" in low:
            clues.append("datum=left_corner")

        if "south wall" in low or "bottom wall" in low or "back wall" in low:
            y0 = 0.10
            clues.append("wall=south")

        # Heading orientation keywords
        if "facing north" in low or "point north" in low or "up" in low:
            th0 = math.pi / 2.0
            clues.append("heading=north(90deg)")
        elif "facing west" in low or "point west" in low:
            th0 = math.pi
            clues.append("heading=west(180deg)")
        elif "facing east" in low or "point east" in low:
            th0 = 0.0
            clues.append("heading=east(0deg)")
        elif "facing south" in low or "point south" in low:
            th0 = -math.pi / 2.0
            clues.append("heading=south(-90deg)")

        deg_match = re.search(r"(-?\d+(?:\.\d+)?)\s*(?:deg|degrees|°)", low)
        if deg_match:
            th0 = math.radians(float(deg_match.group(1)))
            clues.append(f"heading={deg_match.group(1)}deg")

    confidence = "explicit" if explicit_coords else ("inferred" if clues else "comment_only")
    return AlignmentMetadata(
        comments=comments,
        start_pose=(float(x0), float(y0), float(th0)),
        confidence=confidence,
        clues=clues,
        raw_text=combined,
    )


def _node_contains_sensor_call(node: ast.AST) -> bool:
    """Return True if ``node`` contains an attribute/call matching a sensor/wait/stall query."""
    for child in ast.walk(node):
        if isinstance(child, ast.Attribute) and child.attr in SENSOR_WAIT_METHOD_NAMES:
            return True
        if isinstance(child, ast.Name) and child.id in SENSOR_WAIT_METHOD_NAMES:
            return True
    return False


class _SandboxAstValidatorAndTransformer(ast.NodeTransformer):
    """Validate AST safety and instrument ``while`` loops with a bounded loop/sensor guard."""

    def __init__(self) -> None:
        super().__init__()
        self._loop_counter = 0

    def visit_Import(self, node: ast.Import) -> ast.AST:
        for alias in node.names:
            root = alias.name.split(".")[0]
            if root not in ALLOWED_IMPORT_ROOTS:
                raise PybricksScriptError(
                    f"Line {node.lineno}: import of {alias.name!r} is not allowed in Pybricks sandbox"
                )
        return node

    def visit_ImportFrom(self, node: ast.ImportFrom) -> ast.AST:
        if node.module:
            root = node.module.split(".")[0]
            if root not in ALLOWED_IMPORT_ROOTS:
                raise PybricksScriptError(
                    f"Line {node.lineno}: import from {node.module!r} is not allowed in Pybricks sandbox"
                )
        return node

    def visit_Attribute(self, node: ast.Attribute) -> ast.AST:
        if node.attr.startswith("__") and node.attr.endswith("__"):
            raise PybricksScriptError(
                f"Line {node.lineno}: access to dunder attribute {node.attr!r} is forbidden"
            )
        return self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> ast.AST:
        if isinstance(node.func, ast.Name) and node.func.id in FORBIDDEN_BUILTINS:
            raise PybricksScriptError(
                f"Line {node.lineno}: call to builtin {node.func.id!r} is forbidden in sandbox"
            )
        return self.generic_visit(node)

    def visit_While(self, node: ast.While) -> ast.AST:
        self._loop_counter += 1
        loop_id = self._loop_counter
        lineno = getattr(node, "lineno", 0)
        is_sensor = _node_contains_sensor_call(node.test) or _node_contains_sensor_call(
            ast.Module(body=node.body, type_ignores=[])
        )
        # Visit children first
        self.generic_visit(node)
        guard_call = ast.Call(
            func=ast.Name(id="_sandbox_loop_guard", ctx=ast.Load()),
            args=[
                ast.Constant(value=loop_id),
                ast.Constant(value=lineno),
                ast.Constant(value=bool(is_sensor)),
            ],
            keywords=[],
        )
        new_test = ast.BoolOp(
            op=ast.And(),
            values=[guard_call, node.test],
        )
        ast.copy_location(guard_call, node)
        ast.copy_location(new_test, node)
        node.test = new_test
        return node


class _AwaitableNone:
    """Returned by mock Pybricks methods so both sync and ``await`` calls succeed."""

    def __init__(self, value: Any = None) -> None:
        self.value = value

    def __await__(self):
        if False:
            yield None
        return self.value

    def __bool__(self) -> bool:
        return bool(self.value) if self.value is not None else False


class _EnumToken(str):
    """String-compatible mock token for ``Port.A``, ``Stop.HOLD``, ``Direction.CLOCKWISE``, etc."""

    def __new__(cls, namespace: str, name: str):
        obj = super().__new__(cls, f"{namespace}.{name}")
        obj.short_name = name
        return obj


class _EnumNamespace:
    def __init__(self, namespace: str) -> None:
        self._ns = namespace

    def __getattr__(self, name: str) -> _EnumToken:
        return _EnumToken(self._ns, name)


def _normalize_then(then_arg: Any) -> str:
    if then_arg is None:
        return "HOLD"
    if hasattr(then_arg, "short_name"):
        return str(then_arg.short_name).upper()
    s = str(then_arg).upper()
    if "." in s:
        s = s.split(".")[-1]
    return s or "HOLD"


class _TapeRecorder:
    """Central recorder collecting DriveBase, Motor, and Sensor events in execution order."""

    def __init__(
        self,
        line_comments: Dict[int, str],
        initial_settings: DriveBaseSettings,
        max_loop_iterations: int = 200,
        max_sensor_wait_iterations: int = 1,
    ) -> None:
        self.line_comments = line_comments
        self.settings = initial_settings.copy()
        self.commands: List[RecordedCommand] = []
        self.wheel_diameter_mm: Optional[float] = None
        self.axle_track_mm: Optional[float] = None
        self.warnings: List[str] = []
        self.max_loop_iterations = int(max_loop_iterations)
        self.max_sensor_wait_iterations = int(max_sensor_wait_iterations)
        self._loop_counts: Dict[int, int] = {}
        self._pending_action_reason: Optional[str] = None
        self._last_lineno: Optional[int] = None

    def _caller_lineno(self) -> Optional[int]:
        frame = inspect.currentframe()
        try:
            cur = frame
            while cur is not None:
                if cur.f_code.co_filename == "<pybricks_script>":
                    self._last_lineno = cur.f_lineno
                    return cur.f_lineno
                cur = cur.f_back
        finally:
            del frame
        return self._last_lineno

    def _comment_for_line(self, lineno: Optional[int]) -> Optional[str]:
        if lineno is None:
            return None
        # Check current line or immediately preceding comment line
        return self.line_comments.get(lineno) or self.line_comments.get(lineno - 1)

    def loop_guard(self, loop_id: int, lineno: int, is_sensor_loop: bool) -> bool:
        count = self._loop_counts.get(loop_id, 0) + 1
        self._loop_counts[loop_id] = count
        if is_sensor_loop:
            if count == 1:
                self._pending_action_reason = "sensor_wait"
            if count > self.max_sensor_wait_iterations:
                self.record(
                    "sensor_wait",
                    {"loop_id": loop_id, "iterations": count - 1, "duration_ms": 60.0},
                    lineno=lineno,
                    stroke_role="action",
                    boundary_reason="sensor_wait",
                )
                self._pending_action_reason = "sensor_wait"
                return False
            return True

        if count > self.max_loop_iterations:
            self.warnings.append(
                f"Line {lineno}: while-loop exceeded {self.max_loop_iterations} iterations; terminated with fallback boundary"
            )
            self.record(
                "sensor_wait",
                {"loop_id": loop_id, "iterations": count - 1, "duration_ms": 60.0},
                lineno=lineno,
                stroke_role="action",
                boundary_reason="loop_limit_fallback",
            )
            self._pending_action_reason = "sensor_wait"
            return False
        return True

    def record(
        self,
        command: str,
        args: Dict[str, Any],
        then: str = "HOLD",
        wait: bool = True,
        lineno: Optional[int] = None,
        stroke_role: Optional[str] = None,
        boundary_reason: Optional[str] = None,
    ) -> RecordedCommand:
        if lineno is None:
            lineno = self._caller_lineno()
        comment = self._comment_for_line(lineno)

        role = stroke_role or "transit"
        reason = boundary_reason
        if self._pending_action_reason and command in ("straight", "turn", "curve", "arc"):
            role = "action"
            reason = reason or self._pending_action_reason
            self._pending_action_reason = None

        if comment and role == "transit":
            low_c = comment.lower()
            if any(k in low_c for k in ACTION_COMMENT_KEYWORDS):
                role = "action"
                reason = reason or "comment_hint"

        rec = RecordedCommand(
            index=len(self.commands),
            command=command,
            args=dict(args),
            then=then,
            wait=bool(wait),
            settings=self.settings.as_dict(),
            lineno=lineno,
            comment=comment,
            stroke_role=role,
            boundary_reason=reason,
        )
        self.commands.append(rec)
        return rec


class MockDriveBase:
    """Sandboxed mock of ``pybricks.robotics.DriveBase``."""

    def __init__(
        self,
        recorder: _TapeRecorder,
        left_motor: Any = None,
        right_motor: Any = None,
        wheel_diameter: float = 56.0,
        axle_track: float = 96.5,
    ) -> None:
        self._rec = recorder
        self.left_motor = left_motor
        self.right_motor = right_motor
        self.wheel_diameter = float(wheel_diameter)
        self.axle_track = float(axle_track)
        recorder.wheel_diameter_mm = self.wheel_diameter
        recorder.axle_track_mm = self.axle_track
        self._distance_mm = 0.0
        self._angle_deg = 0.0

    def straight(
        self,
        distance: float,
        then: Any = "HOLD",
        wait: bool = True,
    ) -> _AwaitableNone:
        d = float(distance)
        self._distance_mm += d
        self._rec.record(
            "straight",
            {"distance_mm": d},
            then=_normalize_then(then),
            wait=bool(wait),
        )
        return _AwaitableNone()

    def turn(
        self,
        angle: float,
        then: Any = "HOLD",
        wait: bool = True,
    ) -> _AwaitableNone:
        a = float(angle)
        self._angle_deg += a
        self._rec.record(
            "turn",
            {"angle_deg": a},
            then=_normalize_then(then),
            wait=bool(wait),
        )
        return _AwaitableNone()

    def curve(
        self,
        radius: float,
        angle: float,
        then: Any = "HOLD",
        wait: bool = True,
    ) -> _AwaitableNone:
        r = float(radius)
        a = float(angle)
        self._distance_mm += abs(r) * math.radians(a)
        self._angle_deg += math.copysign(a, r)
        self._rec.record(
            "curve",
            {"radius_mm": r, "angle_deg": a},
            then=_normalize_then(then),
            wait=bool(wait),
        )
        return _AwaitableNone()

    def arc(
        self,
        radius: float,
        angle: Optional[float] = None,
        *,
        distance: Optional[float] = None,
        then: Any = "HOLD",
        wait: bool = True,
    ) -> _AwaitableNone:
        r = float(radius)
        if angle is None and distance is not None:
            a = math.degrees(float(distance) / max(abs(r), 1e-6))
        else:
            a = float(angle or 0.0)
        self._distance_mm += abs(r) * math.radians(a)
        self._angle_deg += math.copysign(a, r)
        self._rec.record(
            "arc",
            {"radius_mm": r, "angle_deg": a},
            then=_normalize_then(then),
            wait=bool(wait),
        )
        return _AwaitableNone()

    def settings(
        self,
        straight_speed: Optional[float] = None,
        straight_acceleration: Optional[Any] = None,
        turn_rate: Optional[float] = None,
        turn_acceleration: Optional[Any] = None,
    ) -> Optional[Tuple[float, Any, float, Any]]:
        if (
            straight_speed is None
            and straight_acceleration is None
            and turn_rate is None
            and turn_acceleration is None
        ):
            return self._rec.settings.tuple_mm_deg()

        s = self._rec.settings
        if straight_speed is not None:
            s.straight_speed_mm_s = abs(float(straight_speed))
        if straight_acceleration is not None:
            s.straight_acceleration_mm_s2 = _unpack_accel_pair(
                straight_acceleration, DEFAULT_STRAIGHT_ACCEL_MM_S2
            )
        if turn_rate is not None:
            s.turn_rate_deg_s = abs(float(turn_rate))
        if turn_acceleration is not None:
            s.turn_acceleration_deg_s2 = _unpack_accel_pair(
                turn_acceleration, DEFAULT_TURN_ACCEL_DEG_S2
            )

        self._rec.record(
            "settings",
            {
                "straight_speed": float(s.straight_speed_mm_s),
                "straight_acceleration": list(s.straight_acceleration_mm_s2),
                "turn_rate": float(s.turn_rate_deg_s),
                "turn_acceleration": list(s.turn_acceleration_deg_s2),
            },
        )
        return None

    def use_gyro(self, use_gyro: Optional[bool] = None) -> Optional[bool]:
        if use_gyro is None:
            return bool(self._rec.settings.use_gyro)
        self._rec.settings.use_gyro = bool(use_gyro)
        self._rec.record("use_gyro", {"enabled": bool(use_gyro)})
        return None

    def drive(self, speed: float, turn_rate: float) -> None:
        # Recorded when used inside a bounded sensor loop; converted into a short step
        dt_step_s = 0.10
        dist_mm = float(speed) * dt_step_s
        ang_deg = float(turn_rate) * dt_step_s
        if abs(ang_deg) < 1e-6:
            self.straight(dist_mm, then="NONE")
        elif abs(dist_mm) < 1e-6:
            self.turn(ang_deg, then="NONE")
        else:
            radius_mm = dist_mm / max(math.radians(abs(ang_deg)), 1e-6)
            if turn_rate < 0:
                radius_mm = -radius_mm
            self.curve(radius_mm, ang_deg, then="NONE")

    def stop(self) -> None:
        self._rec.record("stop", {})

    def brake(self) -> None:
        self._rec.record("stop", {"mode": "BRAKE"})

    def reset(self, distance: float = 0.0, angle: float = 0.0) -> None:
        self._distance_mm = float(distance)
        self._angle_deg = float(angle)
        self._rec.record("reset", {"distance_mm": self._distance_mm, "angle_deg": self._angle_deg})

    def distance(self) -> float:
        return float(self._distance_mm)

    def angle(self) -> float:
        return float(self._angle_deg)

    def state(self) -> Tuple[float, float, float, float]:
        return (self._distance_mm, 0.0, self._angle_deg, 0.0)

    def stalled(self) -> bool:
        return False

    def done(self) -> bool:
        return True


class _MockMotor:
    """Mock attachment or drive ``Motor``."""

    def __init__(
        self,
        recorder: _TapeRecorder,
        port: Any = "Port.A",
        positive_direction: Any = "Direction.CLOCKWISE",
        gears: Any = None,
        reset_angle: bool = True,
    ) -> None:
        self._rec = recorder
        self.port = str(port)
        self.positive_direction = str(positive_direction)
        self.gears = gears
        self._angle = 0.0

    def angle(self) -> float:
        return self._angle

    def reset_angle(self, angle: float = 0.0) -> None:
        self._angle = float(angle)

    def run_angle(
        self,
        speed: float,
        rotation_angle: float,
        then: Any = "HOLD",
        wait: bool = True,
    ) -> _AwaitableNone:
        self._angle += float(rotation_angle)
        dur_ms = 1000.0 * abs(float(rotation_angle)) / max(abs(float(speed)), 10.0)
        self._rec._pending_action_reason = "attachment_actuation"
        self._rec.record(
            "motor_action",
            {
                "port": self.port,
                "method": "run_angle",
                "speed_deg_s": float(speed),
                "angle_deg": float(rotation_angle),
                "duration_ms": dur_ms,
            },
            then=_normalize_then(then),
            wait=bool(wait),
            stroke_role="action",
            boundary_reason="attachment_actuation",
        )
        return _AwaitableNone()

    def run_target(
        self,
        speed: float,
        target_angle: float,
        then: Any = "HOLD",
        wait: bool = True,
    ) -> _AwaitableNone:
        delta = float(target_angle) - self._angle
        return self.run_angle(speed, delta, then=then, wait=wait)

    def run_time(
        self,
        speed: float,
        time: float,
        then: Any = "HOLD",
        wait: bool = True,
    ) -> _AwaitableNone:
        self._rec._pending_action_reason = "attachment_actuation"
        self._rec.record(
            "motor_action",
            {
                "port": self.port,
                "method": "run_time",
                "speed_deg_s": float(speed),
                "duration_ms": float(time),
            },
            then=_normalize_then(then),
            wait=bool(wait),
            stroke_role="action",
            boundary_reason="attachment_actuation",
        )
        return _AwaitableNone()

    def run_until_stalled(
        self,
        speed: float,
        then: Any = "COAST",
        duty_limit: Optional[float] = None,
    ) -> _AwaitableNone:
        self._rec._pending_action_reason = "attachment_actuation"
        self._rec.record(
            "motor_action",
            {
                "port": self.port,
                "method": "run_until_stalled",
                "speed_deg_s": float(speed),
                "duty_limit": duty_limit,
                "duration_ms": 150.0,
            },
            then=_normalize_then(then),
            wait=True,
            stroke_role="action",
            boundary_reason="attachment_actuation",
        )
        return _AwaitableNone(0.0)

    def run(self, speed: float) -> None:
        pass

    def dc(self, duty: float) -> None:
        pass

    def stop(self) -> None:
        pass

    def brake(self) -> None:
        pass

    def hold(self) -> None:
        pass

    def stalled(self) -> bool:
        return False


class _MockSensor:
    """Mock for ``ColorSensor``, ``UltrasonicSensor``, and ``ForceSensor``."""

    def __init__(self, recorder: _TapeRecorder, port: Any = "Port.E") -> None:
        self._rec = recorder
        self.port = str(port)

    def reflection(self) -> int:
        self._rec._pending_action_reason = "sensor_wait"
        return 50

    def ambient(self) -> int:
        self._rec._pending_action_reason = "sensor_wait"
        return 10

    def color(self) -> _EnumToken:
        self._rec._pending_action_reason = "sensor_wait"
        return _EnumToken("Color", "WHITE")

    def hsv(self) -> Tuple[int, int, int]:
        self._rec._pending_action_reason = "sensor_wait"
        return (0, 0, 100)

    def distance(self) -> int:
        self._rec._pending_action_reason = "sensor_wait"
        return 200

    def force(self) -> float:
        self._rec._pending_action_reason = "sensor_wait"
        return 0.0

    def pressed(self, force: float = 3.0) -> bool:
        self._rec._pending_action_reason = "sensor_wait"
        return False


class _MockIMU:
    def heading(self) -> float:
        return 0.0

    def reset_heading(self, angle: float = 0.0) -> None:
        pass

    def tilt(self) -> Tuple[float, float]:
        return (0.0, 0.0)

    def ready(self) -> bool:
        return True


class _MockButtons:
    def pressed(self) -> set:
        return set()


class _MockHub:
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self.imu = _MockIMU()
        self.buttons = _MockButtons()
        self.light = types.SimpleNamespace(on=lambda *a, **k: None, off=lambda *a, **k: None)
        self.display = types.SimpleNamespace(
            number=lambda *a, **k: None,
            char=lambda *a, **k: None,
            icon=lambda *a, **k: None,
            off=lambda *a, **k: None,
        )
        self.speaker = types.SimpleNamespace(beep=lambda *a, **k: _AwaitableNone(), volume=lambda *a, **k: None)
        self.system = types.SimpleNamespace(set_stop_button=lambda *a, **k: None)


class _MockStopWatch:
    def __init__(self) -> None:
        self._t_ms = 0

    def time(self) -> int:
        self._t_ms += 20
        return self._t_ms

    def reset(self) -> None:
        self._t_ms = 0

    def pause(self) -> None:
        pass

    def resume(self) -> None:
        pass


def _drive_coroutine_sync(coro: Any) -> Any:
    """Drive a simple sandbox coroutine to completion synchronously."""
    if not inspect.iscoroutine(coro):
        return coro
    try:
        while True:
            coro.send(None)
    except StopIteration as stop:
        return stop.value


def _annotate_speed_splits_and_boundaries(
    commands: List[RecordedCommand],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Identify speed-split deceleration sequences and action stroke boundaries."""
    motion = [
        c for c in commands if c.command in ("straight", "turn", "curve", "arc")
    ]
    speed_split_sequences: List[Dict[str, Any]] = []
    group_id = 0

    i = 0
    while i < len(motion) - 1:
        c0 = motion[i]
        c1 = motion[i + 1]
        if c0.command == "straight" and c1.command == "straight":
            d0 = float(c0.args.get("distance_mm", 0.0))
            d1 = float(c1.args.get("distance_mm", 0.0))
            v0 = float(c0.settings.get("straight_speed_mm_s", DEFAULT_STRAIGHT_SPEED_MM_S))
            v1 = float(c1.settings.get("straight_speed_mm_s", DEFAULT_STRAIGHT_SPEED_MM_S))
            # Same non-zero travel direction and explicit speed step-down
            if d0 * d1 > 0.0 and v1 < v0 * 0.85:
                group_id += 1
                seq_indices = [c0.index, c1.index]
                total_d = d0 + d1
                c0.is_speed_split = True
                c0.speed_split_group = group_id
                c1.is_speed_split = True
                c1.speed_split_group = group_id
                c1.stroke_role = "action"
                if not c1.boundary_reason or c1.boundary_reason == "comment_hint":
                    c1.boundary_reason = "speed_split_push"

                # Extend if there are further decelerations in the same direction
                j = i + 2
                v_last = v1
                while j < len(motion) and motion[j].command == "straight":
                    dj = float(motion[j].args.get("distance_mm", 0.0))
                    vj = float(motion[j].settings.get("straight_speed_mm_s", DEFAULT_STRAIGHT_SPEED_MM_S))
                    if d0 * dj > 0.0 and vj <= v_last:
                        motion[j].is_speed_split = True
                        motion[j].speed_split_group = group_id
                        motion[j].stroke_role = "action"
                        if not motion[j].boundary_reason or motion[j].boundary_reason == "comment_hint":
                            motion[j].boundary_reason = "speed_split_push"
                        seq_indices.append(motion[j].index)
                        total_d += dj
                        v_last = vj
                        j += 1
                    else:
                        break

                speed_split_sequences.append(
                    {
                        "group_id": group_id,
                        "command_indices": seq_indices,
                        "initial_speed_mm_s": v0,
                        "final_speed_mm_s": v_last,
                        "direction": "forward" if d0 > 0 else "backward",
                        "total_distance_mm": total_d,
                    }
                )
                i = j
                continue
        i += 1

    # Also mark any very slow straight/curve move (<= 100 mm/s) as an action stroke
    for c in motion:
        if c.command in ("straight", "curve", "arc") and c.stroke_role == "transit":
            v = float(c.settings.get("straight_speed_mm_s", DEFAULT_STRAIGHT_SPEED_MM_S))
            if v <= 100.0:
                c.stroke_role = "action"
                c.boundary_reason = c.boundary_reason or "slow_approach"

    action_boundaries: List[Dict[str, Any]] = []
    for c in commands:
        if c.stroke_role == "action" or c.command in ("sensor_wait", "motor_action"):
            action_boundaries.append(
                {
                    "command_index": c.index,
                    "command": c.command,
                    "lineno": c.lineno,
                    "stroke_role": c.stroke_role,
                    "reason": c.boundary_reason or c.command,
                    "comment": c.comment,
                }
            )

    return speed_split_sequences, action_boundaries


def record_pybricks_script(
    source: str,
    start_pose: Optional[Tuple[float, float, float]] = None,
    default_settings: Optional[Dict[str, Any]] = None,
    max_loop_iterations: int = 200,
    max_sensor_wait_iterations: int = 1,
) -> PybricksScriptImportResult:
    """Parse and execute a Pybricks ``DriveBase`` script in the sandboxed recorder.

    Args:
        source: Python source text of the Pybricks script.
        start_pose: Optional explicit ``(x0_m, y0_m, theta0_rad)`` start pose override.
            When omitted, extracted from ``#Alignment:`` comments (falling back to
            ``DEFAULT_START_POSE``).
        default_settings: Optional initial ``DriveBaseSettings`` overrides.
        max_loop_iterations: Maximum iterations for standard ``while`` loops before
            triggering a fallback boundary.
        max_sensor_wait_iterations: Iterations executed for sensor-gated ``while``
            loops before recording a ``sensor_wait`` action boundary.

    Returns:
        :class:`PybricksScriptImportResult` containing the recorded command tape,
        motion commands, alignment metadata, speed-split sequences, and action boundaries.
    """
    if not isinstance(source, str):
        raise TypeError("source must be a Python script string")

    try:
        tree = ast.parse(source, filename="<pybricks_script>")
    except SyntaxError as exc:
        raise PybricksScriptError(f"Syntax error in Pybricks script: {exc}") from exc

    transformer = _SandboxAstValidatorAndTransformer()
    transformed_tree = transformer.visit(tree)
    ast.fix_missing_locations(transformed_tree)

    alignment = parse_alignment_comments(source)
    eff_start_pose = (
        (float(start_pose[0]), float(start_pose[1]), float(start_pose[2]))
        if start_pose is not None
        else alignment.start_pose
    )

    line_comments: Dict[int, str] = {}
    for idx, line in enumerate(source.splitlines(), start=1):
        if "#" in line:
            comment_part = line.split("#", 1)[1].strip()
            if comment_part:
                line_comments[idx] = comment_part

    init_settings = DriveBaseSettings()
    if default_settings:
        if "straight_speed" in default_settings or "straight_speed_mm_s" in default_settings:
            init_settings.straight_speed_mm_s = abs(
                float(default_settings.get("straight_speed_mm_s", default_settings.get("straight_speed")))
            )
        if "straight_acceleration" in default_settings or "straight_acceleration_mm_s2" in default_settings:
            init_settings.straight_acceleration_mm_s2 = _unpack_accel_pair(
                default_settings.get("straight_acceleration_mm_s2", default_settings.get("straight_acceleration")),
                DEFAULT_STRAIGHT_ACCEL_MM_S2,
            )
        if "turn_rate" in default_settings or "turn_rate_deg_s" in default_settings:
            init_settings.turn_rate_deg_s = abs(
                float(default_settings.get("turn_rate_deg_s", default_settings.get("turn_rate")))
            )
        if "turn_acceleration" in default_settings or "turn_acceleration_deg_s2" in default_settings:
            init_settings.turn_acceleration_deg_s2 = _unpack_accel_pair(
                default_settings.get("turn_acceleration_deg_s2", default_settings.get("turn_acceleration")),
                DEFAULT_TURN_ACCEL_DEG_S2,
            )

    recorder = _TapeRecorder(
        line_comments=line_comments,
        initial_settings=init_settings,
        max_loop_iterations=max_loop_iterations,
        max_sensor_wait_iterations=max_sensor_wait_iterations,
    )

    def _make_drivebase(
        left_motor: Any = None,
        right_motor: Any = None,
        wheel_diameter: float = 56.0,
        axle_track: float = 96.5,
    ) -> MockDriveBase:
        return MockDriveBase(
            recorder,
            left_motor=left_motor,
            right_motor=right_motor,
            wheel_diameter=wheel_diameter,
            axle_track=axle_track,
        )

    def _make_motor(
        port: Any = "Port.A",
        positive_direction: Any = "Direction.CLOCKWISE",
        gears: Any = None,
        reset_angle: bool = True,
    ) -> _MockMotor:
        return _MockMotor(
            recorder,
            port=port,
            positive_direction=positive_direction,
            gears=gears,
            reset_angle=reset_angle,
        )

    def _make_sensor(port: Any = "Port.E", *args: Any, **kwargs: Any) -> _MockSensor:
        return _MockSensor(recorder, port=port)

    def _mock_wait(duration_ms: float = 0.0) -> _AwaitableNone:
        d = float(duration_ms)
        if d > 0.0:
            recorder.record("wait", {"duration_ms": d})
        return _AwaitableNone()

    def _mock_multitask(*coroutines: Any, race: bool = False) -> _AwaitableNone:
        for c in coroutines:
            if inspect.iscoroutine(c):
                _drive_coroutine_sync(c)
        return _AwaitableNone()

    def _mock_run_task(coro: Any = None) -> Any:
        if coro is not None and inspect.iscoroutine(coro):
            return _drive_coroutine_sync(coro)
        return True

    # Build mock module hierarchy for pybricks.*
    parameters_mod = types.ModuleType("pybricks.parameters")
    parameters_mod.Port = _EnumNamespace("Port")
    parameters_mod.Direction = _EnumNamespace("Direction")
    parameters_mod.Stop = _EnumNamespace("Stop")
    parameters_mod.Color = _EnumNamespace("Color")
    parameters_mod.Side = _EnumNamespace("Side")
    parameters_mod.Axis = _EnumNamespace("Axis")
    parameters_mod.Button = _EnumNamespace("Button")
    parameters_mod.Icon = _EnumNamespace("Icon")

    hubs_mod = types.ModuleType("pybricks.hubs")
    hubs_mod.PrimeHub = _MockHub
    hubs_mod.InventorHub = _MockHub
    hubs_mod.TechnicHub = _MockHub
    hubs_mod.EssentialHub = _MockHub
    hubs_mod.EV3Brick = _MockHub

    pupdevices_mod = types.ModuleType("pybricks.pupdevices")
    pupdevices_mod.Motor = _make_motor
    pupdevices_mod.ColorSensor = _make_sensor
    pupdevices_mod.UltrasonicSensor = _make_sensor
    pupdevices_mod.ForceSensor = _make_sensor

    robotics_mod = types.ModuleType("pybricks.robotics")
    robotics_mod.DriveBase = _make_drivebase
    robotics_mod.Car = _make_drivebase

    tools_mod = types.ModuleType("pybricks.tools")
    tools_mod.wait = _mock_wait
    tools_mod.StopWatch = _MockStopWatch
    tools_mod.multitask = _mock_multitask
    tools_mod.run_task = _mock_run_task
    tools_mod.Matrix = lambda rows: rows
    tools_mod.vector = lambda *coords: tuple(coords)

    micropython_mod = types.ModuleType("micropython")
    micropython_mod.const = lambda x: x

    default_db = MockDriveBase(recorder)
    robot_config_mod = types.ModuleType("robot_config")
    robot_config_mod.drivebase = default_db
    robot_config_mod.hub = _MockHub()

    pybricks_root = types.ModuleType("pybricks")
    pybricks_root.parameters = parameters_mod
    pybricks_root.hubs = hubs_mod
    pybricks_root.pupdevices = pupdevices_mod
    pybricks_root.ev3devices = pupdevices_mod
    pybricks_root.robotics = robotics_mod
    pybricks_root.tools = tools_mod

    mock_modules: Dict[str, Any] = {
        "pybricks": pybricks_root,
        "pybricks.parameters": parameters_mod,
        "pybricks.hubs": hubs_mod,
        "pybricks.pupdevices": pupdevices_mod,
        "pybricks.ev3devices": pupdevices_mod,
        "pybricks.robotics": robotics_mod,
        "pybricks.tools": tools_mod,
        "math": math,
        "umath": math,
        "micropython": micropython_mod,
        "robot_config": robot_config_mod,
        "gc": types.SimpleNamespace(collect=lambda: None, threshold=lambda *a: None),
        "time": types.SimpleNamespace(sleep=lambda s: _mock_wait(float(s) * 1000.0), time=lambda: 0.0),
        "utime": types.SimpleNamespace(sleep_ms=lambda ms: _mock_wait(float(ms)), ticks_ms=lambda: 0),
    }

    def _safe_import(
        name: str,
        globals_dict: Any = None,
        locals_dict: Any = None,
        fromlist: Sequence[str] = (),
        level: int = 0,
    ) -> Any:
        root = name.split(".")[0]
        if root not in ALLOWED_IMPORT_ROOTS:
            raise PybricksScriptError(f"Import of {name!r} is not allowed in Pybricks sandbox")
        if name in mock_modules:
            mod = mock_modules[name]
            if fromlist:
                return mod
            return mock_modules.get(root, mod)
        return mock_modules.get(root, types.SimpleNamespace())

    safe_builtins = {
        "__import__": _safe_import,
        "abs": abs,
        "all": all,
        "any": any,
        "bool": bool,
        "chr": chr,
        "dict": dict,
        "divmod": divmod,
        "enumerate": enumerate,
        "filter": filter,
        "float": float,
        "int": int,
        "isinstance": isinstance,
        "len": len,
        "list": list,
        "map": map,
        "max": max,
        "min": min,
        "next": next,
        "ord": ord,
        "pow": pow,
        "print": lambda *a, **k: None,
        "range": range,
        "repr": repr,
        "reversed": reversed,
        "round": round,
        "set": set,
        "slice": slice,
        "sorted": sorted,
        "str": str,
        "sum": sum,
        "tuple": tuple,
        "zip": zip,
        "True": True,
        "False": False,
        "None": None,
        "Exception": Exception,
        "ValueError": ValueError,
        "RuntimeError": RuntimeError,
        "StopIteration": StopIteration,
    }

    sandbox_globals: Dict[str, Any] = {
        "__builtins__": safe_builtins,
        "__name__": "__main__",
        "_sandbox_loop_guard": recorder.loop_guard,
        # Pre-seed common snippet globals so bare snippets without boilerplate work
        "drivebase": default_db,
        "drive_base": default_db,
        "robot": default_db,
        "db": default_db,
        "hub": _MockHub(),
        "DriveBase": _make_drivebase,
        "Motor": _make_motor,
        "ColorSensor": _make_sensor,
        "UltrasonicSensor": _make_sensor,
        "ForceSensor": _make_sensor,
        "PrimeHub": _MockHub,
        "Port": parameters_mod.Port,
        "Direction": parameters_mod.Direction,
        "Stop": parameters_mod.Stop,
        "Color": parameters_mod.Color,
        "Side": parameters_mod.Side,
        "Axis": parameters_mod.Axis,
        "Button": parameters_mod.Button,
        "wait": _mock_wait,
        "StopWatch": _MockStopWatch,
        "multitask": _mock_multitask,
        "run_task": _mock_run_task,
        "math": math,
    }

    code_obj = compile(transformed_tree, filename="<pybricks_script>", mode="exec")
    exec(code_obj, sandbox_globals)  # noqa: S102 - AST-validated and restricted builtins

    # If the script only defined main() or run() without invoking it at top-level, call it
    has_motion = any(
        c.command in ("straight", "turn", "curve", "arc") for c in recorder.commands
    )
    if not has_motion:
        for fn_name in ("main", "run", "mission"):
            cand = sandbox_globals.get(fn_name)
            if callable(cand):
                try:
                    sig = inspect.signature(cand)
                    req = [
                        p
                        for p in sig.parameters.values()
                        if p.default is inspect.Parameter.empty
                        and p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
                    ]
                    if len(req) == 0:
                        res = cand()
                        if inspect.iscoroutine(res):
                            _drive_coroutine_sync(res)
                        break
                except Exception as exc:
                    recorder.warnings.append(f"Auto-invocation of {fn_name}() failed: {exc}")

    speed_splits, action_bounds = _annotate_speed_splits_and_boundaries(recorder.commands)
    motion_commands = [
        c
        for c in recorder.commands
        if c.command in ("straight", "turn", "curve", "arc", "wait", "sensor_wait", "motor_action")
    ]

    return PybricksScriptImportResult(
        commands=recorder.commands,
        motion_commands=motion_commands,
        start_pose=eff_start_pose,
        alignment=alignment,
        wheel_diameter_mm=recorder.wheel_diameter_mm,
        axle_track_mm=recorder.axle_track_mm,
        final_settings=recorder.settings.copy(),
        speed_split_sequences=speed_splits,
        action_boundaries=action_bounds,
        warnings=recorder.warnings,
    )


def import_pybricks_script(
    source_or_path: Union[str, Path],
    robot_config: Optional[Any] = None,
    start_pose: Optional[Tuple[float, float, float]] = None,
    dt: float = DEFAULT_DT_S,
    settle_time_s: float = DEFAULT_SETTLE_TIME_S,
) -> Dict[str, Any]:
    """One-call pipeline: parse a Pybricks script (string or file path) and synthesize its 50 Hz trajectory."""
    if isinstance(source_or_path, Path) or (
        isinstance(source_or_path, str)
        and "\n" not in source_or_path
        and len(source_or_path) < 260
        and source_or_path.strip().endswith(".py")
        and Path(source_or_path).is_file()
    ):
        source = Path(source_or_path).read_text(encoding="utf-8")
    else:
        source = str(source_or_path)

    recorded = record_pybricks_script(source, start_pose=start_pose)
    synthesized = synthesize_pybricks_trajectory(
        recorded,
        robot_config=robot_config,
        start_pose=recorded.start_pose,
        dt=dt,
        settle_time_s=settle_time_s,
    )
    return {
        "import_result": recorded,
        "commands": [c.as_dict() for c in recorded.commands],
        "motion_commands": [c.as_dict() for c in recorded.motion_commands],
        "alignment": recorded.alignment.as_dict(),
        "speed_split_sequences": recorded.speed_split_sequences,
        "action_boundaries": recorded.action_boundaries,
        "samples": synthesized["samples"],
        "waypoints": synthesized["waypoints"],
        "segments": synthesized["segments"],
        "waste_metrics": synthesized["waste_metrics"],
        "start_pose": synthesized["start_pose"],
        "robot_config": synthesized["robot_config"],
    }
