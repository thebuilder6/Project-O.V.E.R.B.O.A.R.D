"""
Local browser studio for OVERBOARD.

The studio serves a small web app that lets someone draw a mission, solve it
and download the result. It has no extra dependencies: the HTTP server is
stdlib, and every solve runs the command line in a subprocess so the export
gate, the validation rules and the file formats stay in one place.

    python -m overboard.main --gui
"""

import asyncio
import csv
import hashlib
import json
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import urllib.request
import webbrowser
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from overboard.paths import (
    REPO_ROOT,
    STATE_ROOT,
    VIZ_DIR,
    EXAMPLES_DIR,
    MISSIONS_DIR,
    CALIBRATION_DIR,
    MATS_DIR,
    COLLECTOR_SCRIPT,
    PYBRICKS_DIR,
)
from overboard.core.progress import PROGRESS_MARKER, parse_progress_line

MAX_BODY_BYTES = 2_000_000
# The field guide is under a megabyte; anything larger is not it.
MAX_MAT_DOCUMENT_BYTES = 32_000_000
# How far the picture's shape may differ from the mat's before the studio
# says so: one percent is about 20 mm of a 2 m mat.
MAT_ASPECT_TOLERANCE = 0.01
LOG_LINES = 800
# How many finished jobs the studio keeps. Every job owns a temporary
# folder with its trajectory, its controller and its stats, and nothing
# removed either, so a season of solves filled the temp folder and left
# every old trajectory downloadable by guessing an id (KI-037).
MAX_JOBS = 20
# The machine-readable validation summary the CLI prints for a validated
# run. The server reads it back, so the rule "only a validated trajectory
# goes to the robot" is enforced here and not only in the browser.
VALIDATION_MARKER = "##OVERBOARD-VALIDATION## "
# The file the CLI writes with every solved candidate, so the studio can draw
# the comparison next to each other (--candidates-out).
CANDIDATES_FILE = "candidates.json"
# Unicode letters and digits are kept in a file name. Stripping them
# turned every non-ASCII mission name into the same file name, so one
# mission overwrote another without a word (KI-039).
SLUG_RE = re.compile(r"[^\w-]+", re.UNICODE)

# In the desktop build sys.executable is the app itself, so "-m overboard.main"
# would only relaunch the studio. The entry point reads these flags instead.
_FROZEN = getattr(sys, "frozen", False)


def child_command(kind, *args):
    """The command that runs one of our other entry points in a child process.

    ``kind`` is ``"cli"`` (the solver) or ``"hub"`` (hub_deploy).
    """
    if _FROZEN:
        return [sys.executable, f"--run-{kind}"] + [str(a) for a in args]
    module = "overboard.main" if kind == "cli" else "overboard.deploy.hub_deploy"
    return [sys.executable, "-u", "-m", module] + [str(a) for a in args]


# The host-side push client. Can be a command list or patched with a Path/str in tests.
HUB_DEPLOY = child_command("hub")


def _deploy_command(*args):
    """Build the command to execute hub_deploy, supporting both patched HUB_DEPLOY and default -m overboard.deploy.hub_deploy."""
    if isinstance(HUB_DEPLOY, (list, tuple)):
        return list(HUB_DEPLOY) + [str(a) for a in args]
    if HUB_DEPLOY is None:
        return child_command("hub", *args)
    return [sys.executable, "-u", str(HUB_DEPLOY)] + [str(a) for a in args]

# Files the studio is allowed to serve from viz/.
STATIC_FILES = {
    "/studio.css": ("studio.css", "text/css; charset=utf-8"),
    "/studio.js": ("studio.js", "application/javascript; charset=utf-8"),
    "/report.js": ("report.js", "application/javascript; charset=utf-8"),
    "/sysid.css": ("sysid.css", "text/css; charset=utf-8"),
    "/sysid.js": ("sysid.js", "application/javascript; charset=utf-8"),
    # The manual: the app has to explain itself without the repository.
    "/help.html": ("help.html", "text/html; charset=utf-8"),
}


def slugify(name, fallback="mission"):
    """A safe file name from a user-supplied mission name.

    Unicode letters and digits are kept. The old rule stripped everything
    outside ``[a-z0-9_-]``, so "任务" and "テスト" both became "mission"
    and the second save overwrote the first one (KI-039).
    """
    slug = SLUG_RE.sub("-", str(name or "").strip().lower()).strip("-_")
    slug = slug[:60]
    return slug or fallback


def _validation_verdict(job):
    """The validator's verdict for a solve, read back from its own output.

    ``main.py`` prints one machine-readable line per validated run. The
    line carries every candidate and says which one was selected, so the
    server can check the selected candidate's own verdict instead of
    trusting the browser.

    Returns True when the run was validated and the selected candidate
    passed, False when it was validated and did not pass, and None when
    the run carried no verdict at all - which is what an unvalidated run
    looks like.
    """
    for line in reversed(list(job.lines)):
        text = line.strip()
        if not text.startswith(VALIDATION_MARKER):
            continue
        try:
            report = json.loads(text[len(VALIDATION_MARKER):])
        except ValueError:
            return None
        candidates = report.get("candidates") or []
        if not candidates:
            return None
        try:
            index = int(report.get("selected") or 1)
        except (TypeError, ValueError):
            return None
        if not 1 <= index <= len(candidates):
            return None
        return bool(candidates[index - 1].get("ok"))
    return None


def _process_group_kwargs():
    """Put the child in its own process group, so it can be killed whole.

    The candidates are solved in worker processes, and killing only the
    parent left those workers running: they kept solving at full speed
    after the studio said "Cancelled" (KI-037).
    """
    if os.name == "nt":
        return {"creationflags": getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)}
    return {"start_new_session": True}


def _terminate_tree(proc):
    """Stop a solve and everything it started."""
    if proc is None:
        return
    try:
        if os.name == "nt":
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                           check=False)
        else:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
    except (OSError, AttributeError, ValueError):
        pass
    try:
        proc.terminate()
    except OSError:
        pass


class BusyError(RuntimeError):
    """The studio is already running a job, so this one cannot start."""


def _register_job(server, job):
    """Register a job, or refuse it when one is already running.

    The job's temporary folder is removed when the studio is busy: the job
    never runs, so nothing will ever read it.
    """
    try:
        server.add_job(job)
    except BusyError:
        shutil.rmtree(str(job.output_dir), ignore_errors=True)
        raise


def _read_json(path):
    try:
        with open(path, "r", encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, ValueError):
        return None


def _is_robot_config(data):
    if not isinstance(data, dict):
        return False
    if "robot" in data or "config" in data:
        return True
    return "mass" in data and "wheel_radius" in data and "track_width" in data


# The mission file is a legacy waypoint list or an object carrying the
# timing metadata the score is built against. The CLI accepts both; the
# studio must round-trip the object without dropping the scoring block.
_SCORING_KEYS = ("target_time_s", "max_time_s", "jerk_target_m_s3", "jerk_max_m_s3")
_MISSION_EXTRA_KEYS = ("obstacles", "allow_contact_obstacles", "interaction_forces")


def mission_parts(document):
    """Return ``(waypoints, scoring)`` for a legacy list or object mission."""
    if isinstance(document, list):
        return document, {}
    if isinstance(document, dict) and isinstance(document.get("waypoints"), list):
        scoring = document.get("scoring")
        return document["waypoints"], dict(scoring) if isinstance(scoring, dict) else {}
    return None, {}


def mission_extras(document):
    """Return extra Wave 2 mission metadata (obstacles, waivers, interaction_forces)."""
    if not isinstance(document, dict):
        return {}
    return {
        key: document[key]
        for key in _MISSION_EXTRA_KEYS
        if key in document and document[key] is not None
    }


def mission_document(waypoints, scoring, extras=None):
    """Write a legacy list unless scoring or Wave 2 metadata makes the object form right."""
    clean = {key: scoring[key] for key in _SCORING_KEYS if key in scoring}
    extra_clean = {
        key: extras[key]
        for key in _MISSION_EXTRA_KEYS
        if isinstance(extras, dict) and key in extras and extras[key] is not None
    }
    if not clean and not extra_clean:
        return list(waypoints)
    doc = {"waypoints": list(waypoints)}
    if clean:
        doc["scoring"] = clean
    doc.update(extra_clean)
    return doc


def _finite_number(value, label):
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{label} must be a number.")
    if not math.isfinite(number):
        raise ValueError(f"{label} must be a finite number.")
    return number


def resolve_scoring(scoring, options, validate):
    """Merge mission timing metadata with explicit solve-option overrides.

    The solve controls win over the mission document. A validated run needs
    a target and a maximum duration; ``--accept-score`` only means anything
    with validation on, because acceptance is about a failed validation.
    """
    merged = {}
    source_keys = {"target_time_s": "target_time", "max_time_s": "max_time",
                   "jerk_target_m_s3": "jerk_target", "jerk_max_m_s3": "jerk_max"}
    for source, key in source_keys.items():
        if isinstance(scoring, dict) and scoring.get(source) is not None:
            merged[key] = scoring[source]
    for key in ("target_time", "max_time", "jerk_target", "jerk_max",
                "scoring_profile", "accept_score"):
        if options.get(key) is not None and options.get(key) != "":
            merged[key] = options[key]

    for key, label in (("target_time", "Target time"),
                       ("max_time", "Maximum time"),
                       ("jerk_target", "Jerk target"),
                       ("jerk_max", "Jerk maximum"),
                       ("accept_score", "Accept score")):
        if key in merged:
            merged[key] = _finite_number(merged[key], label)

    if "target_time" in merged and "max_time" in merged \
            and not 0.0 < merged["target_time"] < merged["max_time"]:
        raise ValueError("The target time must be above zero and below the maximum time.")
    if "jerk_target" in merged and "jerk_max" in merged \
            and not merged["jerk_target"] < merged["jerk_max"]:
        raise ValueError("The jerk target must be below the jerk maximum.")
    if "accept_score" in merged and not 1.0 <= merged["accept_score"] <= 100.0:
        raise ValueError("The accept score must be between 1 and 100.")
    if "accept_score" in merged and not validate:
        raise ValueError("The accept score needs validation on.")

    profile = str(merged.get("scoring_profile") or "").lower()
    if profile and profile not in ("precision", "balanced", "speed"):
        raise ValueError("The scoring profile must be precision, balanced or speed.")
    if validate:
        if "target_time" not in merged or "max_time" not in merged:
            raise ValueError("A validated run needs a target time and a maximum time.")
        # The studio exposes both jerk fields, so a validated run always has
        # a pair; the defaults are the documented 10/20 m/s^3 discipline.
        merged.setdefault("jerk_target", 10.0)
        merged.setdefault("jerk_max", 20.0)
        if not merged["jerk_target"] < merged["jerk_max"]:
            raise ValueError("The jerk target must be below the jerk maximum.")
        merged.setdefault("scoring_profile", "balanced")

    return {key: merged[key] for key in
            ("target_time", "max_time", "jerk_target", "jerk_max",
             "scoring_profile", "accept_score") if key in merged}


def collect_examples():
    """Return the example robot configs and the saved missions."""
    configs = []
    missions = []

    def add_mission(path, source):
        data = _read_json(path)
        if data is None:
            return
        waypoints, scoring = mission_parts(data)
        if waypoints is None:
            return
        entry = {"name": path.stem, "source": source, "data": waypoints}
        if scoring:
            entry["scoring"] = scoring
        missions.append(entry)

    for path in sorted(EXAMPLES_DIR.glob("*.json")):
        data = _read_json(path)
        if data is None:
            continue
        if _is_robot_config(data):
            configs.append({"name": path.stem, "source": "example", "data": data})
        else:
            add_mission(path, "example")

    if MISSIONS_DIR.is_dir():
        for path in sorted(MISSIONS_DIR.glob("*.json")):
            add_mission(path, "saved")

    return {"configs": configs, "missions": missions}


def summarize_trajectory(path):
    """Pull the numbers a user cares about out of a written trajectory."""
    data = _read_json(path)
    if not data:
        return None
    samples = data.get("trajectory", {}).get("samples", [])
    if not samples:
        return None

    # The samples carry wheel velocities in m/s (robot_model.get_dynamics).
    peak_wheel = max(max(abs(s.get("vl", 0.0)), abs(s.get("vr", 0.0))) for s in samples)
    path_length = sum(math.hypot(samples[i + 1]["x"] - samples[i]["x"],
                                 samples[i + 1]["y"] - samples[i]["y"])
                      for i in range(len(samples) - 1))
    envelope = 0.0
    for sample in samples:
        env = sample.get("reachability_envelope")
        if not env:
            continue
        radius = math.hypot((env["x_max"] - env["x_min"]) / 2.0,
                             (env["y_max"] - env["y_min"]) / 2.0)
        envelope = max(envelope, radius)

    return {
        "duration_s": float(samples[-1]["t"]),
        "path_length_m": path_length,
        "peak_wheel_speed_m_s": peak_wheel,
        "max_envelope_m": envelope,
        "samples": len(samples),
        "has_envelope": envelope > 0.0,
    }


class Job:
    """One solve or push running in the background."""

    def __init__(self, job_id, name, output_dir, kind="solve"):
        self.id = job_id
        self.name = name
        self.output_dir = output_dir
        self.kind = kind
        self.status = "running"
        self.exit_code = None
        self.lines = deque(maxlen=LOG_LINES)
        self.proc = None
        self.started = time.time()
        self.finished = None
        self.error = ""
        self.result = {}
        self.candidates_mtime = None
        self.cancel_requested = False
        self.condition = threading.Condition()
        self.progress = None
        self.progress_history = []

    def log(self, text):
        parsed = parse_progress_line(text)
        if parsed is not None:
            parsed["job_id"] = self.id
            with self.condition:
                self.progress = parsed
                self.progress_history.append(parsed)
                self.condition.notify_all()
            return
        self.lines.append(text)

    def notify_done(self):
        with self.condition:
            self.condition.notify_all()

    def _refresh_candidates(self):
        """Show the compared paths while the run is still going.

        A validated run writes each candidate, paths included, as soon as it
        is solved - the reachability check of that candidate and the rescue
        round can take minutes, and an empty field for that long reads as a
        hang. The file is small and replaced atomically, so a poll may read
        it; the mtime guard keeps it off the filesystem when nothing changed.
        On Windows this read is what makes the writer's rename fail, so the
        CLI retries the swap (main._swap_in).
        """
        if self.status != "running":
            return
        path = Path(self.output_dir) / CANDIDATES_FILE
        try:
            modified = path.stat().st_mtime_ns
        except OSError:
            return
        if modified == self.candidates_mtime:
            return
        document = _read_json(path)
        if not isinstance(document, dict):
            return
        self.candidates_mtime = modified
        self.result["candidates"] = document.get("candidates") or []

    def snapshot(self):
        self._refresh_candidates()
        with self.condition:
            progress = dict(self.progress) if isinstance(self.progress, dict) else self.progress
        return {
            "id": self.id,
            "name": self.name,
            "kind": self.kind,
            "status": self.status,
            "exit_code": self.exit_code,
            "started": self.started,
            "finished": self.finished,
            "wall_s": (self.finished - self.started) if self.finished else None,
            "error": self.error,
            "log": list(self.lines),
            "result": self.result,
            "progress": progress,
        }


class StudioServer(ThreadingHTTPServer):
    """HTTP server that owns the solve jobs."""

    daemon_threads = True
    # A busy port must fail loudly, never be taken from another program.
    allow_reuse_address = False

    def __init__(self, address, handler_class, presets, initial):
        super().__init__(address, handler_class)
        self.presets = presets or {}
        self.initial = initial or {}
        self.jobs = {}
        self.lock = threading.Lock()
        self.counter = 0

    def next_job_id(self):
        with self.lock:
            self.counter += 1
            return f"job{self.counter}"

    def add_job(self, job):
        """Register a job, or refuse it when one is already running.

        The check and the registration are one step under the lock. The
        studio runs one job at a time, so the check the handlers do first
        is only a fast path: two requests that arrive together would both
        pass it, and two solves would run at once.
        """
        with self.lock:
            for other in self.jobs.values():
                if other.status == "running":
                    raise BusyError("A solve is already running. Cancel it first.")
            self.jobs[job.id] = job
            self._evict_old_jobs()
            return job

    def _evict_old_jobs(self):
        """Keep the newest finished jobs and throw the rest away.

        Every job owns a temporary folder with its trajectory, its
        controller and its stats. Nothing removed either, so a season of
        solves filled the temp folder and left every old trajectory
        downloadable by guessing an id (KI-037). The running job is never
        evicted: it is the one the studio is working on.
        """
        finished = [job for job in self.jobs.values() if job.status != "running"]
        finished.sort(key=lambda job: job.started)
        for old in finished[:max(0, len(finished) - MAX_JOBS)]:
            self.jobs.pop(old.id, None)
            shutil.rmtree(str(old.output_dir), ignore_errors=True)

    def get_job(self, job_id):
        with self.lock:
            return self.jobs.get(job_id)

    def active_job(self):
        with self.lock:
            for job in self.jobs.values():
                if job.status == "running":
                    return job
            return None


def clamp_candidates(value):
    """How many of the planner's three frontier candidates to solve.

    The 3-Pillar engine produces exactly three (sprint, sweeper,
    exploratory), so a count outside 1..3 is not a choice the solver can
    honour. It is clamped rather than refused: the field is a number box,
    and a number box that refuses to solve is worse than one that clamps.
    """
    try:
        count = int(value)
    except (TypeError, ValueError):
        return 2
    return min(3, max(1, count))


def build_command(job_dir, config_path, waypoints_path, output_path, options):
    """The command line for one solve."""
    command = child_command("cli", "-c", config_path,
                            "-w", waypoints_path,
                            "-o", output_path)

    # The mesh is the planner's unless the operator switched the automatic
    # one off. Without -n the 3-Pillar engine sizes the invariant 50 ms mesh
    # from the path (UnifiedPathEngine.compute_invariant_mesh_samples),
    # which is the discretization the solver is built around.
    if not bool(options.get("auto_mesh", True)):
        samples = int(options.get("samples", 10))
        command += ["-n", str(samples)]

    accuracy = float(options.get("accuracy_weight", 0.0))
    if accuracy:
        command += ["-a", str(accuracy)]

    # A soft wheel-force weight prices the force utilisation instead of only
    # bounding it; zero is the default and the flag then says nothing.
    force_weight = float(options.get("force_weight", 0.0) or 0.0)
    if force_weight > 0.0:
        command += ["--force-weight", str(force_weight)]

    candidates = clamp_candidates(options.get("candidates", 2))
    if candidates != 2:
        command += ["--candidates", str(candidates)]

    # The propagation model the envelope gate uses. It is only passed when
    # the studio chose one: the command line's default is the plant, and a
    # run that says nothing about it must stay the run it was before.
    propagation = str(options.get("propagation") or "").lower()
    if propagation in ("plant", "tick", "pybricks_1d"):
        command += ["--propagation", propagation]

    # The operator's pick from a comparison, exported instead of the fastest
    # passing candidate. The CLI refuses it when that candidate failed.
    pick = options.get("pick_candidate")
    if pick:
        command += ["--pick-candidate", str(int(pick))]

    if options.get("fast_polish"):
        command.append("--fast-polish")

    if options.get("avoid_obstacles"):
        command.append("--avoid-obstacles")

    # The iteration history is always requested: the studio's convergence
    # plot and its candidate explainer both read it, and without it the
    # browser shows nothing about how the solve converged.
    command += ["--iteration-history", str(job_dir / "iterations.json")]

    # Every solved candidate, paths included: the studio draws the three
    # frontier paths next to each other so the operator can compare them.
    command += ["--candidates-out", str(job_dir / CANDIDATES_FILE)]

    sysid_fit = options.get("sysid_fit")
    if sysid_fit:
        command += ["--sysid-fit", str(sysid_fit)]

    if options.get("validate"):
        command.append("--validate")
        # Score and acceptance only exist against a validated run: the score
        # is a decision score over validator numbers, never a probability.
        for key, flag in (("target_time", "--target-time"),
                          ("max_time", "--max-time"),
                          ("jerk_target", "--jerk-target"),
                          ("jerk_max", "--jerk-max")):
            if options.get(key) is not None:
                command += [flag, f"{float(options[key]):g}"]
        profile = str(options.get("scoring_profile") or "").lower()
        if profile in ("precision", "balanced", "speed"):
            command += ["--scoring-profile", profile]
        if options.get("accept_score") is not None:
            command += ["--accept-score", str(int(float(options["accept_score"])))]
        # The accuracy limit the gate applies, in metres (the page shows cm).
        # Passing it only with --validate keeps the flag from meaning nothing.
        if options.get("envelope_limit") is not None:
            command += ["--envelope-limit", f"{float(options['envelope_limit']):g}"]
        # The tube widens with distance, so a long path fails an absolute
        # limit for being long (KI-054). A slope prices the distance instead.
        if options.get("envelope_limit_per_metre") is not None:
            command += ["--envelope-limit-per-metre",
                        f"{float(options['envelope_limit_per_metre']):g}"]
        # The per-sample accuracy limit and the physical clearance gate from
        # a field season (--field-clearance). Only with --validate: without a
        # gate there is no limit.
        season = str(options.get("field_clearance") or "").strip()
        if season:
            command += ["--field-clearance", season]
        # The studio draws the best path a failed validation produced, marked
        # as failed, instead of an empty field. Push and approval still read
        # the validator's verdict, so this only affects what is displayed.
        if options.get("best_effort"):
            command.append("--best-effort")

    export_format = options.get("export_format", "none")
    if export_format and export_format != "none":
        command += ["--export-format", str(export_format)]
        controller_dt = float(options.get("controller_dt", 0.02))
        command += ["--controller-dt", str(controller_dt)]

    return command


def start_job(server, payload):
    """Validate a solve request, then run it in the background."""
    name = slugify(payload.get("name"))
    config = payload.get("config")
    mission = payload.get("mission")
    waypoints, mission_scoring = mission_parts(mission) if mission is not None else (payload.get("waypoints"), payload.get("scoring") or {})
    mission_extra = mission_extras(mission) if mission is not None else mission_extras(payload)
    options = dict(payload.get("options") or {})
    # A fitted plant is only used by the validator, so it forces validation on -
    # before the scoring resolves, so a forced run needs the timing budget too.
    if options.get("sysid_fit"):
        options["validate"] = True
    options.update(resolve_scoring(mission_scoring, options, bool(options.get("validate"))))

    if not isinstance(config, dict):
        raise ValueError("A robot configuration is required.")
    if not isinstance(waypoints, list) or len(waypoints) < 2:
        raise ValueError("A mission needs at least two waypoints.")
    for index, point in enumerate(waypoints):
        if not isinstance(point, dict) or "x" not in point or "y" not in point:
            raise ValueError(f"Waypoint {index} needs an x and a y value.")
        try:
            float(point["x"])
            float(point["y"])
        except (TypeError, ValueError):
            raise ValueError(f"Waypoint {index} has a non-numeric position.")

    # The number is only a choice when the automatic mesh is off; with the
    # mesh on, the planner sizes the samples from the path and the field is
    # not read at all.
    if not bool(options.get("auto_mesh", True)):
        samples = int(options.get("samples", 10))
        if not 2 <= samples <= 200:
            raise ValueError("Samples per segment must be between 2 and 200.")
    # The planner has three frontier candidates, so the count is clamped to
    # them instead of being refused (the box is a number, not a menu).
    options["candidates"] = clamp_candidates(options.get("candidates", 2))
    if float(options.get("accuracy_weight", 0.0)) < 0:
        raise ValueError("The accuracy weight cannot be negative.")
    if float(options.get("force_weight", 0.0) or 0.0) < 0:
        raise ValueError("The force weight cannot be negative.")
    if options.get("envelope_limit") is not None:
        try:
            limit = float(options["envelope_limit"])
        except (TypeError, ValueError):
            raise ValueError("The accuracy limit must be a number.")
        if not 0.001 <= limit <= 0.05:
            raise ValueError("The accuracy limit must be between 0.1 and 5 cm.")
        options["envelope_limit"] = limit
    if options.get("envelope_limit_per_metre") is not None:
        try:
            per_metre = float(options["envelope_limit_per_metre"])
        except (TypeError, ValueError):
            raise ValueError("The allowance per metre must be a number.")
        if not 0.0 <= per_metre <= 0.05:
            raise ValueError("The allowance per metre must be between 0 and 5 cm/m.")
        options["envelope_limit_per_metre"] = per_metre
    if str(options.get("propagation") or "plant").lower() not in ("plant", "tick", "pybricks_1d"):
        raise ValueError("The propagation must be plant, tick, or pybricks_1d.")
    if options.get("pick_candidate") not in (None, ""):
        try:
            pick = int(options["pick_candidate"])
        except (TypeError, ValueError):
            raise ValueError("The picked candidate must be a whole number.")
        if pick < 1:
            raise ValueError("The picked candidate must be 1 or more.")
        options["pick_candidate"] = pick
    if options.get("validate") and options.get("export_format") == "none":
        pass

    job_dir = Path(tempfile.mkdtemp(prefix="overboard_studio_"))
    config_path = job_dir / "config.json"
    waypoints_path = job_dir / "waypoints.json"
    output_path = job_dir / f"{name}.traj"
    with open(config_path, "w", encoding="utf-8") as handle:
        json.dump(config, handle, indent=1)
    with open(waypoints_path, "w", encoding="utf-8") as handle:
        json.dump(mission_document(waypoints, mission_scoring, extras=mission_extra),
                  handle, indent=1)

    command = build_command(job_dir, config_path, waypoints_path, output_path, options)
    job = Job(server.next_job_id(), name, job_dir)
    job.result = {"trajectory": {}, "limits": {}, "iterations": [],
                  "collisions": [], "candidates": []}
    _register_job(server, job)

    def run():
        try:
            child_env = dict(os.environ)
            child_env["OVERBOARD_JOB_ID"] = job.id
            proc = subprocess.Popen(
                command, cwd=str(STATE_ROOT), stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                text=True, encoding="utf-8", errors="replace",
                env=child_env,
                **_process_group_kwargs())
            job.proc = proc
            if job.cancel_requested:
                # The cancel arrived before the process was up.
                _terminate_tree(proc)
            for line in proc.stdout:
                job.log(line.rstrip("\n"))
            proc.stdout.close()
            job.exit_code = proc.wait()
        except Exception as exc:  # noqa: BLE001 - report it in the UI
            job.error = str(exc)
            job.log(f"Studio error: {exc}")
            job.exit_code = -1
        finally:
            job.finished = time.time()
            # The plots need the limits and, when asked for, the way the
            # trajectory converged. Fill them in before the status flips, so a
            # poll that sees the job finished also sees the result.
            #
            # The status is set first, and the post-processing is guarded:
            # a failure here must not leave the job "running", or the studio
            # would refuse every later job and the operator could not even
            # cancel it.
            # Populate trajectory, limits, collisions, and iterations before
            # flipping the status, so a poll that sees the job finished also
            # sees the full result (KI-046.1). The post-processing is in a
            # try...finally block: a failure here must not leave the job
            # "running", or the studio would refuse every later job.
            try:
                samples = []
                try:
                    traj = artifact_path(job, "traj")
                    if traj and traj.is_file():
                        document = _read_json(traj) or {}
                        job.result["trajectory"] = document.get("trajectory") or {}
                        samples = (document.get("trajectory") or {}).get("samples", [])
                except Exception as exc:  # noqa: BLE001 - a plot is not worth a failure
                    job.log(f"Studio could not read the trajectory: {exc}")
                    samples = []
                try:
                    job.result["limits"] = trajectory_limits(config_path, samples)
                except Exception:  # noqa: BLE001 - a plot is not worth a failure
                    job.result["limits"] = {}
                try:
                    job.result["collisions"] = field_collisions(
                        samples, config, options.get("field"))
                except Exception:  # noqa: BLE001 - a mark is not worth a failure
                    job.result["collisions"] = []
                history = job_dir / "iterations.json"
                if history.is_file():
                    job.result["iterations"] = _read_json(history) or []
                comparison = job_dir / CANDIDATES_FILE
                if comparison.is_file():
                    document = _read_json(comparison) or {}
                    job.result["candidates"] = document.get("candidates") or []
            finally:
                if job.status == "running":
                    if job.cancel_requested:
                        job.status = "cancelled"
                    else:
                        job.status = "ok" if job.exit_code == 0 else "failed"
                if job.status == "failed" and not job.error:
                    job.error = job.lines[-1] if job.lines else "The solve failed."
                job.notify_done()

    thread = threading.Thread(target=run, daemon=True, name=f"Solve{job.id}")
    thread.start()
    return job


def _interval(summary, name):
    """The 95% interval of one parameter, or None."""
    stats = summary.get(f"{name}_between_runs") or {}
    ci95 = stats.get("ci95")
    if isinstance(ci95, list) and len(ci95) == 2:
        return [float(ci95[0]), float(ci95[1])]
    return None


def summarize_fit(fit):
    """The numbers of a fitted model, the way the fitter prints them.

    Row-for-row with ``fit_session``: every calibrated section lands here
    with its 95% interval, so a before/after table can compare a prior fit
    (or the nominal robot config) against a new one without re-reading the
    raw artifacts. The raw artifacts (session/sheet/poses CSVs) stay the
    forward-compatible record: UMBmark-style square analysis, coast-down
    drag and contingent slip have no estimators yet and are read off those
    files, not this summary.
    """
    actuator = fit.get("actuator", {}) or {}
    straight = actuator.get("straight", {}) or {}
    turn = actuator.get("turn", {}) or {}
    sensors = fit.get("sensors", {}) or {}
    odometry = fit.get("odometry", {}) or {}
    slip = fit.get("slip", {}) or {}
    mass = fit.get("mass", {}) or {}
    inertia = fit.get("inertia", {}) or {}
    drift = fit.get("drift", {}) or {}
    stall = fit.get("stall_torque", {}) or {}
    drive = fit.get("drivetrain", {}) or {}
    backlash = fit.get("backlash", {}) or {}
    validation = fit.get("validation", {}) or {}

    def value(source, key):
        item = source.get(key)
        return float(item) if isinstance(item, (int, float)) else None

    return {
        "calibrated": bool(straight.get("calibrated") or turn.get("calibrated")),
        "wheel_radius_m": value(fit, "wheel_radius_m"),
        "bad_rows": int(fit.get("bad_rows", 0) or 0),
        "missing_rows": int(fit.get("missing_rows", 0) or 0),
        "straight": {
            "calibrated": bool(straight.get("calibrated")),
            "gain": value(straight, "gain"),
            "gain_ci95": _interval(straight, "gain"),
            "tau_s": value(straight, "tau_s"),
            "delay_s": value(straight, "delay_s"),
            "n_runs": straight.get("n_runs"),
        },
        "turn": {
            "calibrated": bool(turn.get("calibrated")),
            "gain": value(turn, "gain"),
            "gain_ci95": _interval(turn, "gain"),
            "tau_s": value(turn, "tau_s"),
            "delay_s": value(turn, "delay_s"),
            "n_runs": turn.get("n_runs"),
        },
        "gyro_z_bias_deg_s": value(sensors, "gyro_z_bias_deg_s"),
        "odometry": {
            "calibrated": bool(odometry.get("calibrated")),
            "distance_scale": value(odometry, "distance_scale"),
            "distance_scale_ci95": _interval(odometry, "distance_scale"),
            "distance_scale_source": odometry.get("distance_scale_source"),
            "distance_scale_tape": value(odometry, "distance_scale_tape"),
            "distance_scale_homing": value(odometry, "distance_scale_homing"),
            "distance_scale_disagreement": value(
                odometry, "distance_scale_disagreement"),
            "heading_scale": value(odometry, "heading_scale"),
            "heading_scale_ci95": _interval(odometry, "heading_scale"),
        },
        "slip": {
            "calibrated": bool(slip.get("calibrated")),
            "brake_ratio_median": value(slip, "brake_ratio_median"),
            "brake_ratio_min": value(slip, "brake_ratio_min"),
            "brake_ratio_max": value(slip, "brake_ratio_max"),
        },
        "drift": {
            "calibrated": bool(drift.get("calibrated")),
            "drift_deg_per_m": value(drift, "drift_deg_per_m"),
            "drift_deg_per_m_ci95": _interval(drift, "drift_deg_per_m"),
            "drift_deg_per_m_tape": value(drift, "drift_deg_per_m_tape"),
            "drift_disagreement_deg_per_m": value(
                drift, "drift_disagreement_deg_per_m"),
            "n_sources": drift.get("n_sources"),
        },
        "stall": {
            "calibrated": bool(stall.get("calibrated")),
            "t_max_nm": value(stall, "t_max_nm"),
            "t_max_nm_ci95": _interval(stall, "t_max_nm"),
            "n_sources": stall.get("n_sources"),
        },
        "top_speed": {
            "calibrated": bool(drive.get("calibrated")),
            "no_load_speed_rad_s": value(drive, "no_load_speed_rad_s"),
            "no_load_speed_rad_s_ci95": _interval(
                drive, "no_load_speed_rad_s"),
            "n_sources": drive.get("n_sources"),
        },
        "backlash": {
            "calibrated": bool(backlash.get("calibrated")),
            "reverse_delay_s": value(backlash, "reverse_delay_s"),
            "low_speed_gain": value(backlash, "low_speed_gain"),
        },
        "mass": {
            "calibrated": bool(mass.get("calibrated")),
            "mass_kg": value(mass, "mass_kg"),
            "mass_kg_ci95": _interval(mass, "mass_kg"),
            "n_sources": mass.get("n_sources"),
            "source": mass.get("source"),
            "derived_mass_kg": value(mass, "derived_mass_kg"),
            "derived_vs_weighed": value(mass, "derived_vs_weighed"),
        },
        "inertia": {
            "calibrated": bool(inertia.get("calibrated")),
            "inertia_kg_m2": value(inertia, "inertia_kg_m2"),
            "inertia_kg_m2_ci95": _interval(inertia, "inertia_kg_m2"),
            "n_sources": inertia.get("n_sources"),
            "tau_mech_s": value(inertia, "tau_mech_s"),
            "source": inertia.get("source"),
        },
        "validation": {
            "chirp_straight_nrmse": value(validation, "chirp_straight_nrmse"),
            "chirp_turn_nrmse": value(validation, "chirp_turn_nrmse"),
        },
    }


def load_fit(path):
    """Read a fitted model and summarise it."""
    fit = _read_json(path)
    if not isinstance(fit, dict):
        raise ValueError(f"'{path}' is not a fitted model.")
    if "actuator" not in fit:
        raise ValueError(f"'{path}' has no actuator model. "
                         "It does not look like a sysid_fit.json.")
    summary = summarize_fit(fit)
    summary["source"] = str(path)
    return summary


def field_payload():
    """The fields the studio can draw on, by season.

    The footprints are measured off FIRST's public field wireframe and live
    in ``fields/``. The mat's picture is not ours to ship, so the operator
    brings their own image; the geometry is only the coordinates on it.
    """
    from overboard.viz.fields import load_all_fields

    models = load_all_fields()
    return {
        "seasons": [
            {"id": model.season, "label": model.label}
            for model in models.values()
        ],
        "fields": {
            model.season: model.as_dict() for model in models.values()
        },
    }


def _read_bounded(response, limit):
    """Read a response, up to ``limit`` bytes. None if it is longer."""
    chunks = []
    total = 0
    while True:
        chunk = response.read(65536)
        if not chunk:
            break
        total += len(chunk)
        if total > limit:
            return None
        chunks.append(chunk)
    return b"".join(chunks)


def download_field_mat(season, timeout=120):
    """Compose a season's mat picture from FIRST's own documents.

    FIRST's mat artwork is copyrighted, so it is not in this tree and this
    never puts it in one. The picture is *composed* on this machine from the
    document FIRST publishes: the field guide's wireframe page is rendered,
    cropped to the mat and scaled to the mat's physical size, so the picture
    maps exactly onto the mat. This is the same idea as the reference
    simulator's ``tools/mat-import``.

    The composed picture and the document it came from are kept in
    ``mats/``, which is not tracked.

    Returns:
        A dict with the picture's URL in this server, its size and the
        credit line.
    """
    from overboard.viz.fields import load_field

    field = load_field(season)
    if field is None:
        raise ValueError(f"There is no field for the season {season!r}.")
    source = field.mat_source or {}
    url = source.get("url")
    if not url:
        raise ValueError(f"The field {season!r} has no mat document to read.")

    MATS_DIR.mkdir(parents=True, exist_ok=True)
    # The picture is cached under the document's name, so two fields that
    # share a mat share the picture too.
    mat_mm = str(source.get("mat_mm", "2004x1143"))
    stem = hashlib.sha1(f"{url}|{mat_mm}".encode("utf-8")).hexdigest()[:12]
    target = MATS_DIR / f"mat-{stem}.png"
    document = MATS_DIR / f"mat-{stem}-source.pdf"
    if not target.is_file():
        if not document.is_file():
            request = urllib.request.Request(
                url, headers={"User-Agent": "overboard-studio"})
            try:
                with urllib.request.urlopen(request, timeout=timeout) as response:
                    # Read it in chunks and stop at the limit: the document
                    # is under a megabyte, and a server that sends more
                    # than that is not the one the field file names.
                    data = _read_bounded(response, MAX_MAT_DOCUMENT_BYTES)
            except ValueError:
                raise
            except Exception as exc:  # noqa: BLE001 - reported to the browser
                raise ValueError(
                    f"Could not fetch FIRST's field guide: {exc}") from exc
            if data is None:
                raise ValueError("The field guide is larger than expected.")
            if not data.startswith(b"%PDF"):
                raise ValueError("What came back is not a PDF.")
            with open(document, "wb") as handle:
                handle.write(data)
        try:
            from overboard.viz.mat_import import compose_mat
            composed = compose_mat(
                str(document), str(target),
                mat_mm=mat_mm,
                page=int(source.get("page", 2) or 2))
        except RuntimeError as exc:
            raise ValueError(str(exc)) from exc
        # The picture is stretched to the mat's size, so a crop that is not
        # the mat's shape puts its features up to a tenth of the mat away
        # from where they belong. The composition is still kept - the
        # operator can see it - but the studio is told.
        if composed.get("aspect_error", 0.0) > MAT_ASPECT_TOLERANCE:
            raise ValueError(
                "The mat's picture does not have the mat's shape "
                f"({composed['source_aspect']:.4f} against "
                f"{composed['mat_aspect']:.4f}); the picture would be "
                "stretched. Check the field's mat size or the page.")

    return {
        "url": f"/mats/{target.name}",
        "width_m": field.mat_width_m,
        "height_m": field.mat_height_m,
        "credit": source.get("credit", ""),
        "source_url": url,
    }


def field_collisions(samples, config, season):
    """Where the planned path runs into a mission model.

    The robot is its heading-aware body box - the rectangle of its width
    and bumper lengths at each sample's own pose - the same body the
    field-clearance gate measures, so a mark on the overlay and a verdict
    from the gate cannot disagree. Nothing is changed and nothing is
    blocked: the collisions are only marked, so a human can decide what
    to do about them.
    """
    if not season or not samples:
        return []
    from overboard.viz.fields import Body, load_field
    from overboard.models.robot_model import RobotConfig

    field = load_field(season)
    if field is None:
        return []
    body = Body.from_config(RobotConfig(config or {}))
    return [item.as_dict() for item in field.body_collisions(samples, body)]


def list_fits():
    """The measured models the studio knows about."""
    models = []
    if not CALIBRATION_DIR.is_dir():
        return models
    for path in sorted(CALIBRATION_DIR.glob("*.sysid_fit.json")):
        try:
            summary = load_fit(path)
        except ValueError:
            continue
        summary["name"] = path.stem.replace(".sysid_fit", "")
        summary["path"] = str(path)
        models.append(summary)
    return models


def store_fit(name, fit):
    """Keep a fitted model with the robot, and summarise it."""
    if not isinstance(fit, dict) or "actuator" not in fit:
        raise ValueError("That file has no actuator model. "
                         "It does not look like a sysid_fit.json.")
    CALIBRATION_DIR.mkdir(exist_ok=True)
    path = CALIBRATION_DIR / f"{slugify(name, 'robot')}.sysid_fit.json"
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(fit, handle, indent=2)
        handle.write("\n")
    summary = summarize_fit(fit)
    summary["source"] = str(path)
    summary["name"] = path.stem.replace(".sysid_fit", "")
    summary["path"] = str(path)
    return summary


def calibration_paths(name):
    """Where the files of one calibration live."""
    stem = str(CALIBRATION_DIR / slugify(name, "robot"))
    return {
        "session": Path(stem + ".session.csv"),
        "sheet": Path(stem + ".sheet.csv"),
        "poses": Path(stem + ".poses.csv"),
        "fit": Path(stem + ".sysid_fit.json"),
    }


# Tests that chain without the operator: the robot stays put or is
# already placed. The firmware reads the same set from AUTO_ADVANCE; a
# test that drifts out of step fails the inventory test, not the run.
SELECTABLE_TESTS = [
    {"id": "static", "repeats": 1, "deps": [], "tape": False, "auto": False,
     "setup": "Robot still and level. Do not touch it."},
    {"id": "straight_steps_fwd", "repeats": 3, "deps": [], "tape": False, "auto": True,
     "setup": "2+ m clear runway, facing along it.",
     "bench_setup": "Longest bench diagonal, facing along it."},
    {"id": "straight_steps_rev", "repeats": 3, "deps": [], "tape": False, "auto": True,
     "setup": "2+ m clear runway, facing along it.",
     "bench_setup": "Longest bench diagonal, facing along it."},
    {"id": "turn_steps_cw", "repeats": 3, "deps": [], "tape": False, "auto": True,
     "setup": "Open space; spins in place, keep clear."},
    {"id": "turn_steps_ccw", "repeats": 3, "deps": [], "tape": False, "auto": True,
     "setup": "Open space; spins in place, keep clear."},
    {"id": "curvature_cw", "repeats": 1, "deps": [], "tape": False, "auto": True,
     "setup": "Large open area."},
    {"id": "curvature_ccw", "repeats": 1, "deps": [], "tape": False, "auto": True,
     "setup": "Large open area."},
    {"id": "reversal_backlash", "repeats": 1, "deps": [], "tape": False, "auto": True,
     "setup": "2 m clear runway.",
     "bench_setup": "Centred, with room to spare."},
    {"id": "chirp_straight", "repeats": 1, "deps": [], "tape": False, "auto": True,
     "setup": "2 m clear runway.",
     "bench_setup": "Start in the middle of the bench."},
    {"id": "chirp_turn", "repeats": 1, "deps": [], "tape": False, "auto": True,
     "setup": "Open space."},
    {"id": "odometry_straight", "repeats": 3, "deps": [], "tape": True, "auto": False,
     "setup": "Start mark on a 2 m runway; measure the end pose.",
     "bench_setup": "Start mark on the bench diagonal; measure the end pose (~500 mm)."},
    {"id": "odometry_turn_cw", "repeats": 3, "deps": [], "tape": True, "auto": False,
     "setup": "Start mark in open space; measure the end pose."},
    {"id": "multi_stop", "repeats": 3, "deps": [], "tape": True, "auto": False,
     "setup": "Runway with marks at 500/1000/1500 mm; measure 3 stops.",
     "bench_setup": "Bench diagonal with marks at 200/350/500 mm; measure 3 stops."},
    {"id": "brake_from_300", "repeats": 3, "deps": [], "tape": True, "auto": False,
     "setup": "Start mark on a 2 m runway; measure the end pose.",
     "bench_setup": "Start mark on the bench diagonal; measure the end pose."},
    {"id": "brake_from_600", "repeats": 3, "deps": [], "tape": True, "auto": False,
     "setup": "Start mark on a 2 m runway; measure the end pose.",
     "bench_setup": "Start mark on the bench diagonal; measure the end pose."},
    {"id": "square_cw", "repeats": 3, "deps": [], "tape": True, "auto": False,
     "setup": "Clear 400 mm square; measure the end pose."},
    {"id": "square_ccw", "repeats": 3, "deps": [], "tape": True, "auto": False,
     "setup": "Clear 400 mm square; measure the end pose."},
    {"id": "wall_homing", "repeats": 3, "deps": [], "tape": False, "auto": False,
     "setup": "Centre on the start mark, square to the wall ~1 m ahead.",
     "bench_setup": "Centre on the start mark, square to the bench backstop."},
    {"id": "wall_stall", "repeats": 3, "deps": ["wall_homing"], "tape": False, "auto": True,
     "setup": "Already against the wall (runs after its homing)."},
    {"id": "top_speed", "repeats": 3, "deps": [], "tape": False, "auto": False,
     "setup": "LIFT the robot; wheels spin free, off the mat."},
    {"id": "replay_complex_mission", "repeats": 1, "deps": [], "tape": False, "auto": False,
     "setup": "Place at the trajectory start pose, clear the path."},
]

SELECTABLE_TEST_IDS = [entry["id"] for entry in SELECTABLE_TESTS]

# Express is the no-tape tier: every watch-only calibration test, minus the
# replay (compare-only, never fitted). Anchor is Express plus one tape check
# (odometry_straight): the wall stays the primary scale, the tape checks it.
# Lab is the full suite on top of it.
# shortcut: Express cannot see lateral drift/slip; Anchor sees the distance
# scale but not slip; promote to Lab when a mission needs them, upgrade to a
# camera anchor when tape must go entirely.
EXPRESS_TEST_IDS = [entry["id"] for entry in SELECTABLE_TESTS
                    if not entry["tape"]
                    and entry["id"] != "replay_complex_mission"]
ANCHOR_TEST_IDS = [entry["id"] for entry in SELECTABLE_TESTS
                   if entry["id"] in set(EXPRESS_TEST_IDS)
                   or entry["id"] == "odometry_straight"]
TAPE_TEST_IDS = [entry["id"] for entry in SELECTABLE_TESTS if entry["tape"]]
ANCHOR_TAPE_TESTS = frozenset({"odometry_straight"})


# Bench mode skips the curvature arcs on the hub: the host fit never reads
# them. Kept here so the test list can say so; the firmware is the enforcer.
BENCH_SKIPPED = frozenset({"curvature_cw", "curvature_ccw"})


def _test_entry(test_id):
    """The table row for one test id, or an empty one."""
    for entry in SELECTABLE_TESTS:
        if entry["id"] == test_id:
            return entry
    return {}

# The studio's per-collect test selection, pushed next to the collector and
# bundled with it. Generated per request and deleted for a full suite, so a
# manual push never inherits a stale subset.
SELECTION_SCRIPT = PYBRICKS_DIR / "sysid_selection.py"


def write_selection(tests, auto_start=False, bench=False):
    """Write the tests one collect runs, or delete the file for a full suite.

    ``auto_start`` tells a one-test push from the page to skip its first
    button wait: the click is the trigger. It is only ever true for a
    setup-free test; a setup test always waits, and a manual push without
    this file runs everything behind the button as before. ``bench`` runs
    the suite in short bench runs; the file is kept then even for a full
    suite, because the collector must see the flag.
    """
    if not tests and not bench:
        try:
            SELECTION_SCRIPT.unlink()
        except OSError:
            pass
        return None
    SELECTION_SCRIPT.parent.mkdir(parents=True, exist_ok=True)
    with open(SELECTION_SCRIPT, "w", encoding="utf-8") as handle:
        handle.write('"""Generated by the studio collect request: the tests to run.\n'
                     'Delete this file (or collect without a selection) to run\n'
                     'the full suite.\n'
                     '"""\n'
                     f"SELECTED = {tests!r}\n"
                     f"AUTO_START = {bool(auto_start)!r}\n"
                     f"BENCH = {bool(bench)!r}\n")
    return str(SELECTION_SCRIPT)


def _max_run_id(path):
    """The highest META run id in a session file, or 0."""
    best = 0
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as handle:
            for line in handle:
                if not line.startswith("META,run_id,"):
                    continue
                try:
                    best = max(best, int(line.split(",")[2]))
                except (IndexError, ValueError):
                    continue
    except OSError:
        pass
    return best


def append_session(calibration_session, incoming_session):
    """Append new TEST blocks to the robot's session, offsetting run ids.

    A redo reuses the hub's per-boot run ids, so appending the raw blocks
    would merge two different runs under one id and corrupt the poses. Only
    the META,run_id lines are rewritten ( by the highest id already on
    file); every DATA row and every other META line is kept byte for byte.
    The fit reads the latest block for each test and repeat, so a redo
    supersedes the attempt it replaces.
    """
    offset = _max_run_id(calibration_session)
    with open(incoming_session, "r", encoding="utf-8", errors="replace") as handle:
        text = handle.read()
    out = []
    for line in text.splitlines():
        if line.startswith("META,run_id,"):
            try:
                out.append("META,run_id,%d" % (int(line.split(",")[2]) + offset))
                continue
            except (IndexError, ValueError):
                pass
        out.append(line)
    with open(calibration_session, "a", encoding="utf-8") as handle:
        handle.write("# appended run_id offset %d: a redo supersedes the "
                     "attempt it replaces\n" % offset)
        handle.write("\n".join(out))
        if out:
            handle.write("\n")
    return offset


def _session_runs(path):
    """The runs in a captured session."""
    from overboard.sysid.fit import parse_session
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as handle:
            text = handle.read()
    except OSError:
        return []
    return parse_session(text)


def _sheet_rows(runs):
    """One row per measurement the session needs."""
    from overboard.sysid.fit import session_tests
    rows = []
    for (name, repeat), (run_id, poses) in sorted(session_tests(runs).items()):
        for stop in range(poses):
            rows.append({"test": name, "repeat": repeat, "stop": stop})
    return rows


def collect_progress(session_path):
    """Where the collection is: the test running, and what still needs measuring."""
    runs = _session_runs(session_path)
    rows = _sheet_rows(runs)
    current = None
    if runs:
        last = runs[-1]
        current = {
            "test": last["name"],
            "repeat": last["meta"].get("repeat"),
            "run_id": last["meta"].get("run_id"),
        }
    return {
        "current": current,
        "tests_done": len(runs),
        "rows": rows,
        "needed": len(rows),
    }


def prompts_from_log(lines):
    """Prompt cards for the SysId page, derived from the hub console log.

    Each TEST_START opens a card carrying the READY title and SETUP text
    that preceded it. A "Measure ... press CENTER" line marks it measuring,
    TEST_END marks it done. The page pairs each card with the sheet rows
    for that test, so the entry boxes sit next to the prompt that asked
    for them. Pure function of the log lines, so the contract is pinned
    without a hub.
    """
    cards = []
    title = ""
    setup = ""
    for raw in lines:
        line = raw.strip() if isinstance(raw, str) else ""
        if line.startswith("READY FOR:"):
            title = line[len("READY FOR:"):].strip()
            continue
        if line.startswith("SETUP:"):
            chunk = line[len("SETUP:"):].strip()
            setup = (setup + " " + chunk).strip() if setup else chunk
            continue
        if line.startswith("TEST_START"):
            cards.append({
                "id": line[len("TEST_START"):].strip(),
                "title": title,
                "setup": setup,
                "state": "running",
            })
            title = ""
            setup = ""
            continue
        if line.startswith("Measure ") and "press CENTER" in line and cards:
            cards[-1]["state"] = "measuring"
            continue
        if line.startswith("TEST_END") and cards:
            cards[-1]["state"] = "done"
    return cards


def session_meta(name):
    """One entry per captured test run: its identity and its voltages.

    The hub prints ``META,battery_mv`` per test and the per-row ``batt_mv``
    column, so the voltage the Q11/KI-065 derate will need is already in the
    session file; this only surfaces it. A run the link cut short is flagged
    here (``missing_rows`` / ``ended``), never silently cut: the file keeps
    every row that arrived.
    """
    paths = calibration_paths(name)
    if not paths["session"].is_file():
        return [], {"truncated": False, "bad_rows": 0, "missing_rows": 0}
    runs = _session_runs(paths["session"])
    meta = []
    for run in runs:
        columns = run.get("columns") or {}
        batteries = []
        if "batt_mv" in columns:
            try:
                import numpy as _np
                values = run["data"][:, columns["batt_mv"]]
                values = values[_np.isfinite(values)]
                if len(values):
                    batteries = [float(_np.min(values)),
                                 float(_np.median(values)),
                                 float(_np.max(values))]
            except (IndexError, ValueError):
                batteries = []
        meta.append({
            "test": run.get("name"),
            "repeat": run["meta"].get("repeat"),
            "run_id": run["meta"].get("run_id"),
            "battery_mv": run["meta"].get("battery_mv"),
            "battery_mv_min_med_max": batteries,
            "wheel_diameter_mm": run["meta"].get("wheel_diameter_mm"),
            "axle_track_mm": run["meta"].get("axle_track_mm"),
            "poses": run["meta"].get("poses"),
            "rows": int(run["data"].shape[0]) if run.get("data") is not None else 0,
            "missing_rows": int(run.get("missing_rows", 0) or 0),
            "bad_rows": int(run.get("bad_rows", 0) or 0),
            "ended": bool(run.get("ended", False)),
        })
    flags = {
        "truncated": any((not entry["ended"]) or entry["missing_rows"] > 0
                         for entry in meta),
        "bad_rows": sum(entry["bad_rows"] for entry in meta),
        "missing_rows": sum(entry["missing_rows"] for entry in meta),
    }
    return meta, flags


def read_sheet_rows(sheet_path, rows):
    """The measurement sheet with whatever the operator has filled in.

    The rows are read as text, so a measurement the operator typed is shown
    back even when one of its numbers is blank. The fitter reads the sheet
    with its own reader, which skips a row that is not complete.
    """
    filled = {}
    if sheet_path and sheet_path.is_file():
        try:
            with open(sheet_path, "r", encoding="utf-8", newline="") as handle:
                for raw in csv.DictReader(handle):
                    name = (raw.get("test") or "").strip()
                    if not name:
                        continue
                    key = (name, (raw.get("repeat") or "0").strip(),
                           (raw.get("stop") or "0").strip())
                    filled[key] = raw
        except OSError:
            filled = {}
    out = []
    for row in rows:
        key = (row["test"], str(row["repeat"]), str(row["stop"]))
        value = filled.get(key, {})
        out.append({
            "test": row["test"],
            "repeat": row["repeat"],
            "stop": row["stop"],
            "x_mm": (value.get("x_mm") or "").strip(),
            "y_mm": (value.get("y_mm") or "").strip(),
            "turn_right_deg": (value.get("turn_right_deg") or "").strip(),
        })
    return out


def read_weigh_in_rows(sheet_path):
    """The weigh-in rows of the sheet, with whatever is filled in.

    The mass is the bench measurement the fitter needs to land the mass and
    the inertia, so the studio shows the three rows next to the pose rows.
    """
    from overboard.sysid.sheet_form import WEIGH_IN_TEST, weigh_in_rows
    filled = {}
    if sheet_path and sheet_path.is_file():
        try:
            with open(sheet_path, "r", encoding="utf-8", newline="") as handle:
                for raw in csv.DictReader(handle):
                    if (raw.get("test") or "").strip() != WEIGH_IN_TEST:
                        continue
                    key = ((raw.get("repeat") or "0").strip(),
                           (raw.get("stop") or "0").strip())
                    filled[key] = (raw.get("mass_kg") or "").strip()
        except OSError:
            filled = {}
    out = []
    for row in weigh_in_rows():
        key = (str(row["repeat"]), str(row["stop"]))
        out.append({
            "test": row["test"],
            "repeat": row["repeat"],
            "stop": row["stop"],
            "mass_kg": filled.get(key, ""),
        })
    return out


def _sheet_key(row):
    """The identity of one measurement row: the test, the repeat, the stop."""
    return (str(row.get("test", "") or "").strip(),
            str(row.get("repeat", "0") or "0").strip(),
            str(row.get("stop", "0") or "0").strip())


# The three numbers the fitter needs for a row. A row without all three is
# skipped whole, so a partly filled row is still missing.
MEASUREMENT_FIELDS = ("x_mm", "y_mm", "turn_right_deg")


def save_sheet(sheet_path, rows):
    """Write the operator's measurements, in the fitter's sheet format.

    The browser's rows are merged with the ones already on disk. A row the
    browser sends empty keeps what the file holds, and a row the browser
    does not send at all is kept. A tab that was open before the last
    collection must not wipe what another tab - or the operator's own last
    save - put there.
    """
    from overboard.sysid.fit import SHEET_FIELDS
    sheet_path.parent.mkdir(parents=True, exist_ok=True)
    merged = {}
    if sheet_path.is_file():
        try:
            with open(sheet_path, "r", encoding="utf-8", newline="") as handle:
                for raw in csv.DictReader(handle):
                    if not (raw.get("test") or "").strip():
                        continue
                    merged[_sheet_key(raw)] = {
                        field: str(raw.get(field, "") or "").strip()
                        for field in SHEET_FIELDS
                    }
        except OSError:
            merged = {}
    for row in rows:
        key = _sheet_key(row)
        values = {field: str(row.get(field, "") or "").strip()
                  for field in SHEET_FIELDS}
        # Only the measurement cells count: the row's name is never blank.
        # A weigh-in row is measured by its mass, a pose row by its numbers.
        measured = any(values.get(field, "")
                       for field in MEASUREMENT_FIELDS + ("mass_kg",))
        if not measured and key in merged:
            # The browser knows nothing about this row: keep what is on disk.
            continue
        merged[key] = values
    with open(sheet_path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=SHEET_FIELDS)
        writer.writeheader()
        for key in merged:
            writer.writerow({field: merged[key].get(field, "")
                             for field in SHEET_FIELDS})
    return sheet_path


def count_missing(rows):
    """How many of the measurements the fitter still needs are missing.

    The fitter needs all three numbers of a row: a row with one blank cell
    is skipped whole, so a partly filled row is still missing.
    """
    missing = 0
    for row in rows:
        complete = True
        for field in MEASUREMENT_FIELDS:
            value = str(row.get(field, "") or "").strip()
            if value == "":
                complete = False
                break
            try:
                float(value)
            except (TypeError, ValueError):
                complete = False
                break
        if not complete:
            missing += 1
    return missing


def _positive_or_none(value, label):
    """An optional positive number from the browser, or None when blank.

    Raises ValueError with plain words - no internal paths - so the studio
    can show the message to the operator as it is.
    """
    if value is None or str(value).strip() == "":
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{label} must be a number.")
    if not (number > 0.0) or number == float("inf"):
        raise ValueError(f"{label} must be a positive number.")
    return number


def fit_from_sheet(name, gearing=None, wall_distance_m=None):
    """Fit the model from the collected session and the filled sheet.

    Forwards everything the fitter takes: the wheel radius and the track
    width from the session's own metadata, the weigh-in rows from the
    sheet (the mass), the gearing and the wall distance the operator gave.
    A studio fit lands mass and inertia the way the command line's does.
    """
    from overboard.sysid.fit import (fit_session, read_weigh_in,
                                     sheet_to_poses, write_poses_csv)

    paths = calibration_paths(name)
    if not paths["session"].is_file():
        raise ValueError("There is no collected session for this robot yet.")

    runs = _session_runs(paths["session"])
    if not runs:
        raise ValueError("The session has no test blocks in it.")

    from overboard.sysid.fit import read_sheet
    needed = _sheet_rows(runs)
    if not paths["sheet"].is_file():
        # Express needs no tape, so there is no sheet to read yet. A Lab
        # session without one is still missing its measurements.
        if needed:
            raise ValueError("There is no measurement sheet yet.")
        rows, weigh_in, pose_rows, problems = [], [], [], []
    else:
        rows = read_sheet(str(paths["sheet"]))
        pose_rows, problems = sheet_to_poses(rows, runs)
        weigh_in = read_weigh_in(str(paths["sheet"]))

    # The robot's own wheel diameter and track width, measured by the robot:
    # the hub prints them in the session's metadata, so no drivebase profile
    # file is needed. The fit refines the track width from the turn steps.
    wheel_radius = None
    track_width = None
    for run in runs:
        diameter = run["meta"].get("wheel_diameter_mm")
        if diameter and wheel_radius is None:
            try:
                wheel_radius = float(diameter) / 2000.0
            except (TypeError, ValueError):
                wheel_radius = None
        axle = run["meta"].get("axle_track_mm")
        if axle and track_width is None:
            try:
                track_width = float(axle) / 1000.0
            except (TypeError, ValueError):
                track_width = None

    poses = {}
    for row in pose_rows:
        run_id = str(row.get("run_id") or "").strip()
        if not run_id:
            continue
        poses.setdefault(run_id, []).append({
            "stop": int(float(row.get("stop") or 0)),
            "x_m": float(row.get("x_m") or 0.0),
            "y_m": float(row.get("y_m") or 0.0),
            "heading_deg": float(row.get("heading_deg") or 0.0),
        })
    for entries in poses.values():
        entries.sort(key=lambda entry: entry["stop"])

    if wheel_radius is None:
        raise ValueError("The session does not say the wheel diameter, so the "
                         "fit has no wheel radius to work with.")

    gearing_value = float(gearing) if gearing else 1.0
    result = fit_session(runs, poses=poses, wheel_radius_m=wheel_radius,
                         track_width_m=track_width, gearing=gearing_value,
                         wall_distance_m=wall_distance_m, weigh_in=weigh_in)
    result["drivebase"] = {
        "name": name,
        "wheel_radius_m": wheel_radius,
        "track_width_m": track_width,
        "gearing": gearing_value,
        "wall_distance_m": wall_distance_m,
        "source": str(paths["session"]),
    }
    # D3: a fit only ever reads the calibration folder. A pushed trajectory
    # session (missions/*.session.csv) is compare-only and never fitted.
    meta, flags = session_meta(name)
    result["battery"] = {
        "per_run_mv": [
            {"test": entry["test"], "repeat": entry["repeat"],
             "run_id": entry["run_id"], "battery_mv": entry["battery_mv"],
             "battery_mv_min_med_max": entry["battery_mv_min_med_max"]}
            for entry in meta
        ],
        "truncated": flags["truncated"],
        "bad_rows": flags["bad_rows"],
        "missing_rows": flags["missing_rows"],
    }
    write_poses_csv(pose_rows, str(paths["poses"]))

    paths["fit"].parent.mkdir(parents=True, exist_ok=True)
    with open(paths["fit"], "w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)
        handle.write("\n")

    summary = summarize_fit(result)
    summary["name"] = slugify(name, "robot")
    summary["path"] = str(paths["fit"])
    # Wall-first: a collected homing run without its distance is unused.
    names = {run.get("name") for run in runs}
    if "wall_homing" in names and not wall_distance_m:
        problems = list(problems) + [
            "wall_homing collected but no wall distance given, "
            "so its scale stays unused; add it and fit again"]
    odometry = result.get("odometry", {}) or {}
    if odometry.get("distance_scale_disagreement") is not None:
        try:
            gap = abs(float(odometry["distance_scale_disagreement"]))
        except (TypeError, ValueError):
            gap = 0.0
        if gap > 0.005:
            problems = list(problems) + [
                f"wall and tape disagree by {gap:.4f}; "
                "check the start mark or the tape"]
    drift = result.get("drift", {}) or {}
    if drift.get("drift_disagreement_deg_per_m") is not None:
        try:
            dgap = abs(float(drift["drift_disagreement_deg_per_m"]))
        except (TypeError, ValueError):
            dgap = 0.0
        if dgap > 1.0:
            problems = list(problems) + [
                f"drift estimates disagree by {dgap:.2f} deg/m; "
                "do not trust the drift term"]
    straight = (result.get("actuator", {}) or {}).get("straight", {}) or {}
    ci = straight.get("gain_ci95")
    if ci and len(ci) == 2:
        try:
            width = abs(float(ci[1]) - float(ci[0]))
        except (TypeError, ValueError):
            width = 0.0
        # 1% gain is ~10 mm over 1 m; the tracking gate is 5 mm.
        if width > 0.005:
            problems = list(problems) + [
                f"gain band is {width * 100:.1f}% "
                f"({width * 1000:.0f} mm per metre); "
                "expect the tracking gate to fail on long paths"]
    tape_scales = bool(odometry.get("distance_scale_tape"))
    # Tier is what the session asked for: no tape rows is Express, only the
    # anchor test is Anchor, anything more is Lab. The result alone cannot
    # tell Anchor from Lab (both carry a tape scale), so read the runs.
    posed = set()
    for run in runs:
        try:
            if int(run["meta"].get("poses", 0) or 0) > 0:
                posed.add((run["meta"].get("test") or run.get("name") or "").strip())
        except (TypeError, ValueError):
            continue
    posed.discard("")
    if not posed:
        tier = "express"
    elif posed <= set(ANCHOR_TAPE_TESTS):
        tier = "anchor"
    else:
        tier = "lab"
    summary["tier"] = tier
    summary["problems"] = problems
    return summary


def start_collect(server, payload):
    """Push the calibration suite to the hub and capture the session.

    ``tests`` is an optional subset of SELECTABLE_TEST_IDS, in any order:
    the collector runs the picked ones in suite order (dependencies first).
    A subset appends to the robot's session with offset run ids, so a redo
    supersedes the attempt it replaces; a full suite (or no selection)
    starts the session over.
    """
    name = slugify(payload.get("name") or "robot", "robot")
    connection = str(payload.get("connection") or "ble")
    if connection not in ("ble", "usb"):
        raise ValueError("The connection must be ble or usb.")
    hub_name = payload.get("hub_name") or None
    tests = payload.get("tests")
    if tests is not None:
        if not isinstance(tests, list) or not tests:
            raise ValueError("Pick at least one test to collect.")
        unknown = [test for test in tests if test not in SELECTABLE_TEST_IDS]
        if unknown:
            raise ValueError("Unknown test%s: %s." % (
                "s" if len(unknown) != 1 else "", ", ".join(map(str, unknown))))
        tests = [str(test) for test in tests]
    append = bool(tests and set(tests) < set(SELECTABLE_TEST_IDS))
    auto_start = (len(tests or []) == 1
                  and bool(tests) and _test_entry(tests[0]).get("auto", False))
    bench = bool(payload.get("bench", False))
    try:
        write_selection(tests, auto_start=auto_start, bench=bench)
    except OSError as exc:
        raise ValueError(f"Could not write the test selection: {exc}")

    job_dir = Path(tempfile.mkdtemp(prefix="overboard_collect_"))
    try:
        from overboard.models.robot_model import RobotConfig
        cfg_dict = payload.get("config") or payload.get("robot")
        if not cfg_dict and payload.get("profile"):
            # The page sends the profile name; the file on this machine is
            # the source of truth, not a copy of it in the request.
            candidate = (EXAMPLES_DIR / f"{slugify(payload.get('profile'), 'robot')}.json")
            cfg_dict = _read_json(candidate)
        if cfg_dict:
            RobotConfig(cfg_dict).sync_pybricks_robot_config()
    except Exception:
        pass
    session_path = job_dir / "session.csv"
    command = _deploy_command(str(COLLECTOR_SCRIPT),
                              "--conn", connection, "--out", str(session_path))
    if hub_name:
        command += ["--name", str(hub_name)]

    job = Job(server.next_job_id(), f"collect {name}", job_dir, kind="collect")
    job.result = {"name": name, "connection": connection,
                  "session_path": str(session_path), "progress": None}
    _register_job(server, job)

    def run():
        try:
            child_env = dict(os.environ)
            child_env["OVERBOARD_JOB_ID"] = job.id
            proc = subprocess.Popen(
                command, cwd=str(STATE_ROOT), stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                text=True, encoding="utf-8", errors="replace",
                env=child_env,
                **_process_group_kwargs())
            job.proc = proc
            if job.cancel_requested:
                _terminate_tree(proc)
            for line in proc.stdout:
                job.log(line.rstrip("\n"))
            proc.stdout.close()
            job.exit_code = proc.wait()
        except Exception as exc:  # noqa: BLE001 - report it in the UI
            job.error = str(exc)
            job.log(f"Studio error: {exc}")
            job.exit_code = -1
        finally:
            job.finished = time.time()
            # Populate session_path before flipping status, so a poll that sees
            # the job finished also sees the result (KI-046.1).
            try:
                if session_path.is_file():
                    try:
                        paths = calibration_paths(name)
                        paths["session"].parent.mkdir(parents=True, exist_ok=True)
                        if append and paths["session"].is_file():
                            offset = append_session(paths["session"],
                                                    session_path)
                            job.log(f"Appended {len(tests or [])} selected "
                                    f"tests (run_id offset {offset}); a redo "
                                    f"supersedes the attempt it replaces.")
                        else:
                            shutil.copyfile(str(session_path),
                                            str(paths["session"]))
                        job.result["session_path"] = str(paths["session"])
                        if job.exit_code != 0:
                            job.log("The link dropped; the session that arrived "
                                    "was kept.")
                    except OSError as exc:
                        job.log(f"Could not save the session: {exc}")
            finally:
                if job.status == "running":
                    if job.cancel_requested:
                        job.status = "cancelled"
                    else:
                        job.status = "ok" if job.exit_code == 0 else "failed"
                if job.status == "failed" and not job.error:
                    job.error = job.lines[-1] if job.lines else "The collection failed."
                job.notify_done()

    thread = threading.Thread(target=run, daemon=True, name=f"Collect{job.id}")
    thread.start()
    return job


def trajectory_limits(config_path, samples):
    """The limits the studio draws the trajectory against.

    The force limit is the same worst-case curve the validator uses, so a
    plot that touches the limit means the validator would too.
    """
    from overboard.models.robot_model import RobotConfig
    config = _read_json(config_path) or {}
    try:
        robot = RobotConfig(config)
    except Exception:
        return {}
    speed_limit = robot.v_max_rad_s * robot.wheel_radius * robot.speed_headroom
    force_limit = [robot.get_max_force_at_velocity_robust(s.get("vl", 0.0))
                   for s in samples]
    return {
        "speed_limit_m_s": speed_limit,
        "force_limit_n": force_limit,
    }


def _git(args, cwd):
    """Run git in a directory. Returns (ok, output)."""
    try:
        proc = subprocess.run(["git", "-C", str(cwd)] + list(args),
                              capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError) as exc:
        return False, str(exc)
    return proc.returncode == 0, (proc.stdout or "") + (proc.stderr or "")


# The commits are made with a fixed identity, so the studio does not need a
# git configuration on the machine it runs on.
_GIT_IDENTITY = ["-c", "user.name=OVERBOARD Studio",
                 "-c", "user.email=studio@localhost",
                 "-c", "commit.gpgsign=false"]


def ensure_mission_repo():
    """Make the missions folder its own git repository, so every save is a commit.

    The folder usually sits inside the project's own repository, so the check
    is for a repository *of this folder* and not for one that merely contains
    it: the missions have their own history, and the project does not get
    commits the operator did not ask for.
    """
    MISSIONS_DIR.mkdir(exist_ok=True)
    ok, top = _git(["rev-parse", "--show-toplevel"], MISSIONS_DIR)
    if ok:
        try:
            if Path(top.strip()).resolve() == MISSIONS_DIR.resolve():
                return True
        except OSError:
            pass
    ok, _ = _git(["init", "-q"], MISSIONS_DIR)
    if not ok:
        return False
    _git(["add", "-A"], MISSIONS_DIR)
    _git(_GIT_IDENTITY + ["commit", "-q", "-m", "Missions folder"], MISSIONS_DIR)
    return True


def commit_mission(name, message):
    """Commit a saved mission. Returns (commit id, error text).

    Git is tried twice: a locked index or a busy machine is transient, and a
    lost commit is a lost history. The mission file is saved either way, so
    a failure is reported on the console and in the response, not raised.
    """
    commit, error = "", ""
    for attempt in range(2):
        commit, error = _commit_mission_once(name, message)
        if commit:
            return commit, ""
        if attempt == 0:
            time.sleep(0.3)
    print(f"Studio could not commit the mission '{name}': {error.strip()}")
    return None, error.strip()


def _commit_mission_once(name, message):
    """One attempt at the commit. Returns (commit id, error text)."""
    if not ensure_mission_repo():
        return None, "the missions folder is not a git repository"
    ok, output = _git(["add", "--", f"{name}.json"], MISSIONS_DIR)
    if not ok:
        return None, output
    ok, output = _git(_GIT_IDENTITY + ["commit", "-q", "-m", message], MISSIONS_DIR)
    if not ok:
        # Nothing changed, or git is unhappy: the file is still saved.
        return None, output
    ok, head = _git(["rev-parse", "HEAD"], MISSIONS_DIR)
    if not ok:
        return None, head
    return head.strip(), ""


def mission_history(name):
    """The commits that touched a mission, newest first."""
    if not (MISSIONS_DIR / f"{name}.json").is_file():
        return []
    ok, output = _git(
        ["log", "--format=%H%x1f%s%x1f%cI", "--", f"{name}.json"], MISSIONS_DIR)
    if not ok:
        return []
    entries = []
    for line in output.splitlines():
        parts = line.split("\x1f")
        if len(parts) == 3:
            entries.append({"sha": parts[0], "message": parts[1], "when": parts[2]})
    return entries


def restore_mission(name, sha):
    """Put a mission back to an earlier version. Returns the waypoints."""
    # The path is relative to the repository's root, which is the missions
    # folder itself.
    ok, content = _git(["show", f"{sha}:./{name}.json"], MISSIONS_DIR)
    if not ok:
        raise ValueError("That version cannot be read.")
    path = MISSIONS_DIR / f"{name}.json"
    # Parse before writing: a blob that is not a mission must not reach the
    # disk, or the mission silently disappears from the list (KI-039).
    data = json.loads(content)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(content)
    return data


def read_robot_files():
    """What the robot's own files say: its event actions and its geometry.

    pybricks_code/ is firmware: it imports pybricks.* and cannot be imported
    on the host, so the few values the studio needs are read as text.
    """
    events = []
    geometry = {}

    try:
        runner = (PYBRICKS_DIR / "hub_runner.py").read_text(
            encoding="utf-8", errors="replace")
    except OSError:
        runner = ""
    block = re.search(r"MISSION_EVENTS\s*=\s*\{(.*?)\n\s*\}", runner, re.S)
    if block:
        events = re.findall(r"[\"']([^\"']+)[\"']\s*:", block.group(1))

    try:
        config = (PYBRICKS_DIR / "robot_config.py").read_text(
            encoding="utf-8", errors="replace")
    except OSError:
        config = ""
    for name, value in re.findall(
            r"^\s*(WHEEL_DIAMETER_MM|AXLE_TRACK_MM)\s*=\s*([0-9.]+)",
            config, re.M):
        geometry[name] = float(value)

    return {"events": events, "geometry": geometry}


def artifact_path(job, kind):
    """Map an artifact kind to a file inside the job directory."""
    names = {
        "traj": f"{job.name}.traj",
        "controller": f"{job.name}_controller.json",
        "python": f"{job.name}.py",
        "stats": f"{job.name}_stats.json",
        "session": "session.csv",
        "report": f"{job.name}_report.html",
    }
    if kind not in names:
        return None
    return job.output_dir / names[kind]


def read_session_poses(path):
    """The measured poses and event names in a captured hub session."""
    from overboard.sysid.fit import poses_from_hub_session

    try:
        with open(path, "r", encoding="utf-8", errors="replace") as handle:
            lines = handle.read().splitlines()
    except OSError:
        return [], []
    rows, events = poses_from_hub_session(lines)
    poses = [{"x_m": row["x_m"], "y_m": row["y_m"],
              "heading_deg": row["heading_deg"]} for row in rows]
    return poses, events


def compare_with_plan(traj_path, session_path):
    """The plan against what the robot did, as sysid_compare reports it.

    The hub's pose is in the robot's own frame - the origin is where the robot
    physically sat when it started, which is the plan's first waypoint. The
    plan is in the field frame, so the measured pose is rotated by the plan's
    first heading and moved by its first position before the two are compared.
    """
    from overboard.sysid.compare import compare
    from overboard.sysid.fit import write_poses_csv

    poses, _ = read_session_poses(session_path)
    if not poses:
        return None

    document = _read_json(traj_path) or {}
    samples = document.get("trajectory", {}).get("samples", [])
    if not samples:
        return None
    first = samples[0]
    x0 = float(first.get("x", 0.0))
    y0 = float(first.get("y", 0.0))
    heading0 = float(first.get("heading", 0.0) or 0.0)
    cos = math.cos(heading0)
    sin = math.sin(heading0)

    rows = []
    for index, pose in enumerate(poses):
        xm = float(pose["x_m"])
        ym = float(pose["y_m"])
        rows.append({
            "run_id": "hub",
            "stop": index,
            "x_m": x0 + xm * cos - ym * sin,
            "y_m": y0 + xm * sin + ym * cos,
            "heading_deg": float(pose["heading_deg"]) + math.degrees(heading0),
        })

    with tempfile.TemporaryDirectory() as tmp:
        poses_csv = os.path.join(tmp, "poses.csv")
        write_poses_csv(rows, poses_csv)
        try:
            return compare(str(traj_path), poses_csv)
        except (OSError, ValueError) as exc:
            return {"error": str(exc)}


def _error_headline(lines):
    """The one line that says what went wrong.

    A tool that fails prints "error: ..." first and the detail after it, so
    the first such line is the headline and the last line is the detail.
    The operator reads the headline.
    """
    for line in lines:
        if line.startswith("error:"):
            return line[len("error:"):].strip()
    for line in reversed(lines):
        if line.strip():
            return line
    return "The push failed."


_HUB_SCAN_LOCK = threading.Lock()


def scan_hubs():
    """The Pybricks hubs Bluetooth can see, for the Run tab's picker.

    The scan asks every visible device whether it speaks the Pybricks
    protocol, so it takes about a minute; the page says it is scanning
    while it waits. One scan at a time: two scans share the adapter and
    each gets half of the answers.
    """
    if not _HUB_SCAN_LOCK.acquire(blocking=False):
        raise BusyError("A hub scan is already running.")
    try:
        from overboard.deploy import hub_ble

        async def collect():
            hubs = []
            seen = 0
            async for device, advertisement, is_hub in hub_ble.list_hubs():
                seen += 1
                if not is_hub:
                    continue
                names = hub_ble.device_names(device, advertisement)
                hubs.append({
                    # What --name matches on: the advertised name, or the
                    # address when Windows does not report one.
                    "name": names[0] if names else getattr(device, "address", ""),
                    "label": hub_ble.describe_device(device, advertisement),
                })
            return {"hubs": hubs, "seen": seen}

        return asyncio.run(collect())
    finally:
        _HUB_SCAN_LOCK.release()


def start_push(server, payload):
    """Push an already-solved trajectory to the hub."""
    source = server.get_job(str(payload.get("job_id") or ""))
    if source is None:
        raise ValueError("Unknown job.")
    traj = artifact_path(source, "traj")
    if traj is None or not traj.is_file():
        # The export gate did not pass, so there is nothing safe to push.
        raise ValueError("That solve produced no trajectory to push.")

    # Only an approved trajectory goes to the robot. The browser checked
    # this too, but the browser is not the gate: the approval on the exported
    # file is - the same rule the CLI push enforces (hub_approved with
    # score_version 1 and a hash that still matches the file), so a direct
    # POST cannot push an unvalidated, best-effort, stale or edited plan on
    # the mat (KI-036). The validator's verdict is what the UI shows.
    from overboard.deploy.hub_deploy import check_trajectory_approval
    data = _read_json(traj) or {}
    try:
        check_trajectory_approval(data)
    except ValueError as exc:
        message = str(exc)
        raise ValueError(message[:1].upper() + message[1:]) from exc

    connection = str(payload.get("connection") or "ble")
    if connection not in ("ble", "usb"):
        raise ValueError("The connection must be ble or usb.")
    hub_name = payload.get("hub_name") or None

    job_dir = Path(tempfile.mkdtemp(prefix="overboard_push_"))
    try:
        from overboard.models.robot_model import RobotConfig
        data = _read_json(traj) or {}
        cfg_dict = data.get("config") or data.get("robot")
        if cfg_dict:
            RobotConfig(cfg_dict).sync_pybricks_robot_config()
    except Exception:
        pass
    session_path = job_dir / "session.csv"
    command = _deploy_command("--trajectory", str(traj), "--conn", connection,
                              "--out", str(session_path))
    if hub_name:
        command += ["--name", str(hub_name)]

    job = Job(server.next_job_id(), source.name, job_dir, kind="push")
    job.result = {"connection": connection, "hub_name": hub_name or "",
                  "poses": [], "events": [], "report": None}
    _register_job(server, job)

    def run():
        try:
            child_env = dict(os.environ)
            child_env["OVERBOARD_JOB_ID"] = job.id
            proc = subprocess.Popen(
                command, cwd=str(STATE_ROOT), stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                text=True, encoding="utf-8", errors="replace",
                env=child_env,
                **_process_group_kwargs())
            job.proc = proc
            if job.cancel_requested:
                _terminate_tree(proc)
            for line in proc.stdout:
                job.log(line.rstrip("\n"))
            proc.stdout.close()
            job.exit_code = proc.wait()
        except Exception as exc:  # noqa: BLE001 - report it in the UI
            job.error = str(exc)
            job.log(f"Studio error: {exc}")
            job.exit_code = -1
        finally:
            job.finished = time.time()
            # The measured pose and comparison are populated before status flips,
            # so a poll that sees the job finished also sees the result (KI-046.1).
            # Wrapped in try...finally so a post-processing failure cannot leave
            # the job "running" and block the studio.
            try:
                if session_path.is_file():
                    try:
                        poses, events = read_session_poses(session_path)
                        job.result["poses"] = poses
                        job.result["events"] = events
                        job.result["report"] = compare_with_plan(traj, session_path)
                    except Exception as exc:  # noqa: BLE001 - a comparison is not worth a failure
                        job.log(f"Could not compare the run with the plan: {exc}")
                    try:
                        from overboard.sysid.disturbance_observer import ingest_telemetry
                        raw_telem = ingest_telemetry(session_path)
                        job.result["telemetry"] = {
                            k: (v.tolist() if hasattr(v, "tolist") else v)
                            for k, v in raw_telem.items()
                        }
                    except Exception as exc:  # noqa: BLE001 - telemetry is best-effort diagnostics
                        job.log(f"Could not read telemetry: {exc}")
                    # The session belongs next to the mission it came from.
                    try:
                        MISSIONS_DIR.mkdir(exist_ok=True)
                        target = MISSIONS_DIR / f"{source.name}.session.csv"
                        if target.exists():
                            # Keep the earlier measurement instead of
                            # replacing it. Compare still reads the newest.
                            stamp = time.strftime(
                                "%Y%m%d-%H%M%S",
                                time.localtime(target.stat().st_mtime))
                            archive = target.with_name(
                                f"{source.name}.{stamp}.session.csv")
                            suffix = 2
                            while archive.exists():
                                archive = target.with_name(
                                    f"{source.name}.{stamp}-{suffix}.session.csv")
                                suffix += 1
                            target.replace(archive)
                        temporary = target.with_name(target.name + ".tmp")
                        shutil.copyfile(str(session_path), str(temporary))
                        os.replace(temporary, target)
                        job.result["session_path"] = str(target)
                    except OSError as exc:
                        job.log(f"Could not save the session next to the mission: {exc}")
            finally:
                if job.status == "running":
                    if job.cancel_requested:
                        job.status = "cancelled"
                    else:
                        job.status = "ok" if job.exit_code == 0 else "failed"
                if job.status == "failed" and not job.error:
                    job.error = _error_headline(job.lines)
                job.notify_done()

    thread = threading.Thread(target=run, daemon=True, name=f"Push{job.id}")
    thread.start()
    return job


class StudioHandler(BaseHTTPRequestHandler):
    """Routes for the studio UI."""

    server_version = "OVERBOARD"
    protocol_version = "HTTP/1.1"

    # --- plumbing -------------------------------------------------------
    def log_message(self, fmt, *args):
        pass  # keep the console readable

    def handle_one_request(self):
        try:
            super().handle_one_request()
        except (ConnectionResetError, BrokenPipeError):
            # The browser closed the connection (a reload, a cancelled fetch).
            # That is normal, not a server error.
            self.close_connection = True

    def _host_allowed(self):
        host = (self.headers.get("Host") or "").split(":")[0]
        return host in ("127.0.0.1", "localhost", "::1", "")

    def _origin_allowed(self):
        origin = self.headers.get("Origin")
        if not origin:
            return True
        parsed = urlparse(origin)
        if parsed.hostname not in ("127.0.0.1", "localhost", "::1"):
            return False
        # The port has to be the studio's own. Any other web app on this
        # machine sends a localhost Origin, so a hostname check alone let a
        # page the operator happened to have open drive the studio - and
        # through it the robot (KI-036).
        try:
            port = parsed.port
        except ValueError:
            return False
        if port is None:
            return False
        return port == self.server.server_address[1]

    def _send(self, code, body, content_type="application/json; charset=utf-8",
              extra_headers=None):
        if isinstance(body, str):
            body = body.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for key, value in (extra_headers or {}).items():
            self.send_header(key, value)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _json_safe(self, value):
        """Convert NumPy/array scalars and non-finite floats into strict JSON."""
        if value is None or isinstance(value, (bool, str, int)):
            return value
        if isinstance(value, float):
            return value if math.isfinite(value) else None
        if hasattr(value, "tolist") and not isinstance(value, (bytes, bytearray)):
            return self._json_safe(value.tolist())
        if hasattr(value, "item") and not isinstance(value, (dict, list, tuple)):
            return self._json_safe(value.item())
        if isinstance(value, dict):
            return {str(k): self._json_safe(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [self._json_safe(item) for item in value]
        return value

    def _json(self, code, payload):
        self._send(code, json.dumps(self._json_safe(payload), allow_nan=False))

    def _error(self, code, message):
        self._json(code, {"error": message})

    def _read_body(self):
        length = int(self.headers.get("Content-Length") or 0)
        if length > MAX_BODY_BYTES:
            raise ValueError("The request is too large.")
        if not length:
            return {}
        raw = self.rfile.read(length)
        return json.loads(raw.decode("utf-8"))

    # --- routing --------------------------------------------------------
    def do_GET(self):
        if not self._host_allowed():
            return self._error(403, "Only local requests are allowed.")
        path = urlparse(self.path).path
        try:
            if path in ("/", "/studio.html"):
                return self._serve_static("studio.html", "text/html; charset=utf-8")
            if path in ("/sysid", "/sysid.html"):
                return self._serve_static("sysid.html", "text/html; charset=utf-8")
            if path in STATIC_FILES:
                filename, content_type = STATIC_FILES[path]
                return self._serve_static(filename, content_type)
            if path == "/api/health":
                return self._json(200, self._health())
            if path == "/api/initial":
                return self._json(200, self.server.initial)
            if path == "/api/examples":
                return self._json(200, collect_examples())
            if path == "/api/robot":
                return self._json(200, read_robot_files())
            if path == "/api/robot/models":
                return self._json(200, {"models": list_fits()})
            if path == "/api/missions/history":
                return self._mission_history()
            if path == "/api/fields":
                return self._json(200, field_payload())
            if path.startswith("/mats/"):
                return self._serve_mat(path)
            if path == "/api/calibration/sheet":
                return self._sheet()
            if path == "/api/calibration/tests":
                return self._tests()
            if path == "/api/jobs/current":
                job = self.server.active_job()
                if job is None:
                    return self._json(200, {"job": None})
                return self._json(200, {"job": job.snapshot()})
            if path.startswith("/api/jobs/"):
                return self._job_route(path)
            return self._error(404, "Not found.")
        except Exception as exc:  # noqa: BLE001 - never take the server down
            traceback.print_exc()
            return self._error(500, str(exc))

    def do_POST(self):
        if not self._host_allowed() or not self._origin_allowed():
            return self._error(403, "Only local requests are allowed.")
        path = urlparse(self.path).path
        try:
            if path == "/api/solve":
                return self._solve()
            if path == "/api/push":
                return self._push()
            if path == "/api/hubs":
                return self._hubs()
            if path == "/api/robot/model/load":
                return self._load_model()
            if path == "/api/robot/model/store":
                return self._store_model()
            if path == "/api/calibration/collect":
                return self._collect()
            if path == "/api/calibration/sheet":
                return self._save_sheet()
            if path == "/api/calibration/fit":
                return self._fit()
            if path == "/api/sysid/corner-box":
                return self._corner_box()
            if path == "/api/telemetry/observe":
                return self._telemetry_observe()
            if path == "/api/telemetry/bake":
                return self._telemetry_bake()
            if path == "/api/pybricks/import":
                return self._pybricks_import()
            if path == "/api/field/mat":
                return self._field_mat()
            if path == "/api/missions":
                return self._save_mission()
            if path == "/api/missions/restore":
                return self._restore_mission()
            if path.startswith("/api/jobs/") and path.endswith("/report"):
                job = self.server.get_job(path.split("/")[3])
                if job is None:
                    return self._error(404, "Unknown job.")
                return self._write_report(job)
            if path.startswith("/api/jobs/") and path.endswith("/cancel"):
                job_id = path.split("/")[3]
                return self._cancel_job(job_id)
            return self._error(404, "Not found.")
        except ValueError as exc:
            return self._error(400, str(exc))
        except Exception as exc:  # noqa: BLE001
            traceback.print_exc()
            return self._error(500, str(exc))

    # --- handlers -------------------------------------------------------
    def _serve_static(self, filename, content_type):
        path = VIZ_DIR / filename
        if not path.is_file():
            return self._error(404, "Not found.")
        with open(path, "rb") as handle:
            body = handle.read()
        self._send(200, body, content_type=content_type)

    def _serve_mat(self, path):
        """A mat picture the operator fetched."""
        name = os.path.basename(path)
        if not name.endswith(".png"):
            return self._error(404, "Not found.")
        target = MATS_DIR / name
        if not target.is_file():
            return self._error(404, "That mat has not been fetched yet.")
        with open(target, "rb") as handle:
            return self._send(200, handle.read(), content_type="image/png")

    def _field_mat(self):
        """Fetch a season's mat picture and hand the browser its URL."""
        payload = self._read_body()
        season = str(payload.get("season") or "").strip()
        if not season:
            return self._error(400, "A season is needed.")
        try:
            return self._json(200, download_field_mat(season))
        except ValueError as exc:
            return self._error(400, str(exc))

    def _health(self):
        from overboard.diagnostics import check_environment, summarize
        checks = check_environment(ports=())
        ok, warn, error = summarize(checks)
        packages = {c["name"]: c["status"] for c in checks
                    if c["name"] in ("jax", "immrax", "casadi", "numpy")}
        return {
            "packages": packages,
            "counts": {"ok": ok, "warn": warn, "error": error},
            "has_validation": packages.get("jax") == "ok" and packages.get("immrax") == "ok",
            "presets": self.server.presets,
        }

    def _job_route(self, path):
        parts = path.strip("/").split("/")
        job = self.server.get_job(parts[2]) if len(parts) >= 3 else None
        if job is None:
            return self._error(404, "Unknown job.")
        if len(parts) == 3:
            payload = job.snapshot()
            if job.kind == "collect":
                # The session grows as the hub prints, so the checklist is
                # recomputed on every poll. The prompt cards come from the
                # console log the same way, so the page mirrors the hub.
                payload["progress"] = collect_progress(
                    job.result.get("session_path", ""))
                payload["prompts"] = prompts_from_log(list(job.lines))
            summary = None
            if job.status == "ok":
                summary = summarize_trajectory(artifact_path(job, "traj"))
            payload["summary"] = summary
            payload["artifacts"] = self._artifacts(job)
            return self._json(200, payload)
        if len(parts) == 4 and parts[3] == "progress":
            return self._job_progress(job)
        if len(parts) == 4 and parts[3] == "trajectory":
            path_to_traj = artifact_path(job, "traj")
            if not path_to_traj or not path_to_traj.is_file():
                return self._error(404, "No trajectory was written.")
            with open(path_to_traj, "rb") as handle:
                return self._send(200, handle.read(),
                                  content_type="application/json; charset=utf-8")
        if len(parts) == 4 and parts[3] == "report":
            return self._serve_report(job)
        if len(parts) == 5 and parts[3] == "artifact":
            return self._download(job, parts[4])
        return self._error(404, "Not found.")

    def _job_progress(self, job):
        """Return or stream structured 5-stage progress for a job (KI-060).

        When the caller sends ``Accept: text/event-stream`` (or ``?stream=1``),
        streams Server-Sent Events (``data: {...}\\n\\n``) as ``##OVERBOARD-PROGRESS##``
        lines arrive from the subprocess, closing with ``event: done`` when the
        job leaves ``running``. Otherwise returns the latest progress and history
        as a JSON snapshot.
        """
        accept = (self.headers.get("Accept") or "").lower()
        query = parse_qs(urlparse(self.path).query)
        want_sse = (
            "text/event-stream" in accept
            or query.get("stream", ["0"])[0] in ("1", "true", "yes")
        )
        if not want_sse:
            with job.condition:
                progress = dict(job.progress) if isinstance(job.progress, dict) else None
                history = [dict(item) for item in job.progress_history]
            return self._json(200, {
                "job_id": job.id,
                "status": job.status,
                "progress": progress,
                "history": history,
            })

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache, no-store")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True
        if self.command == "HEAD":
            return

        sent_index = 0
        try:
            while True:
                with job.condition:
                    batch = [dict(item) for item in job.progress_history[sent_index:]]
                    sent_index += len(batch)
                    status = job.status
                    if not batch and status == "running":
                        job.condition.wait(timeout=0.5)
                        batch = [dict(item) for item in job.progress_history[sent_index:]]
                        sent_index += len(batch)
                        status = job.status
                    latest = dict(job.progress) if isinstance(job.progress, dict) else None
                for event in batch:
                    chunk = f"data: {json.dumps(event)}\n\n"
                    self.wfile.write(chunk.encode("utf-8"))
                if batch:
                    self.wfile.flush()
                if status != "running":
                    done_payload = {
                        "job_id": job.id,
                        "status": status,
                        "done": True,
                        "progress": latest,
                    }
                    self.wfile.write(
                        f"event: done\ndata: {json.dumps(done_payload)}\n\n".encode("utf-8")
                    )
                    self.wfile.flush()
                    break
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass

    def _artifacts(self, job):
        kinds = ("session",) if job.kind == "push" else (
            "traj", "controller", "python", "stats", "report")
        found = []
        for kind in kinds:
            path = artifact_path(job, kind)
            if path and path.is_file():
                found.append({"kind": kind, "name": path.name,
                              "size": path.stat().st_size})
        return found

    def _serve_report(self, job):
        """The mission report, as a page the operator can print."""
        path = artifact_path(job, "report")
        if not path or not path.is_file():
            return self._error(404, "No report was written.")
        with open(path, "rb") as handle:
            body = handle.read()
        return self._send(200, body, content_type="text/html; charset=utf-8")

    def _write_report(self, job):
        """Write the report the browser built, next to the trajectory."""
        payload = self._read_body()
        html = payload.get("html")
        if not isinstance(html, str) or not html.strip():
            raise ValueError("The report is empty.")
        path = artifact_path(job, "report")
        if not path:
            return self._error(404, "No report can be written for this job.")
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(html)
        return self._json(200, {"name": path.name, "path": str(path),
                                "url": f"/api/jobs/{job.id}/report"})

    def _download(self, job, kind):
        path = artifact_path(job, kind)
        if not path or not path.is_file():
            return self._error(404, "That file was not written.")
        with open(path, "rb") as handle:
            body = handle.read()
        content_type = "application/json; charset=utf-8"
        if kind == "python":
            content_type = "text/x-python; charset=utf-8"
        return self._send(200, body, content_type=content_type, extra_headers={
            "Content-Disposition": f'attachment; filename="{path.name}"',
        })

    def _solve(self):
        # Read the body before the busy check: whatever stays in the socket
        # becomes the next request on this keep-alive connection (see _hubs).
        payload = self._read_body()
        if self.server.active_job() is not None:
            return self._error(409, "A solve is already running. Cancel it first.")
        try:
            job = start_job(self.server, payload)
        except BusyError as exc:
            return self._error(409, str(exc))
        return self._json(202, job.snapshot())

    def _push(self):
        # Read the body before the busy check: whatever stays in the socket
        # becomes the next request on this keep-alive connection (see _hubs).
        payload = self._read_body()
        if self.server.active_job() is not None:
            return self._error(409, "Something is already running. Cancel it first.")
        try:
            job = start_push(self.server, payload)
        except BusyError as exc:
            return self._error(409, str(exc))
        return self._json(202, job.snapshot())

    def _hubs(self):
        """The hubs Bluetooth can see, for the Run tab's device picker."""
        # The request carries no fields, but the body still has to be read:
        # whatever stays in the socket becomes the next request on this
        # keep-alive connection, and the server answers that garbage with
        # a 501 instead of the answer (the scan button then "breaks" the
        # next click).
        self._read_body()
        if self.server.active_job() is not None:
            # A push holds the hub's single connection, and a scan shares
            # the adapter, so one job at a time covers both.
            return self._error(409, "Something is already running. Cancel it first.")
        try:
            return self._json(200, scan_hubs())
        except BusyError as exc:
            return self._error(409, str(exc))
        except ImportError:
            return self._error(400, "Bluetooth scanning needs pybricksdev: "
                                    "pip install -r requirements-optional.txt")

    def _load_model(self):
        """Take a fitted model from somewhere and keep it with the robot."""
        payload = self._read_body()
        path = payload.get("path")
        if not path:
            return self._error(400, "Give the path of a sysid_fit.json.")
        source = Path(path)
        if not source.is_absolute():
            source = REPO_ROOT / source
        try:
            source = source.resolve()
        except OSError:
            return self._error(400, "That path cannot be read.")
        # Only the project, the writable folder and the calibration folder hold
        # models. Without this, any page on this machine could ask the studio to
        # read an arbitrary file and copy it into the calibration folder
        # (KI-036).
        roots = (REPO_ROOT.resolve(), STATE_ROOT.resolve(),
                 CALIBRATION_DIR.resolve())
        if not any(source == root or root in source.parents for root in roots):
            return self._error(400, "That path is outside the project folder.")
        try:
            fit = _read_json(source)
        except OSError as exc:
            return self._error(400, f"Could not read '{source}': {exc}")
        if not isinstance(fit, dict) or "actuator" not in fit:
            return self._error(400, f"'{source}' has no actuator model. "
                                  "It does not look like a sysid_fit.json.")
        name = payload.get("name") or source.stem.replace(".sysid_fit", "")
        summary = store_fit(name, fit)
        return self._json(200, summary)

    def _store_model(self):
        """Store a fitted model the browser uploaded."""
        payload = self._read_body()
        fit = payload.get("fit")
        name = payload.get("name") or "robot"
        if not isinstance(fit, dict):
            return self._error(400, "That file has no actuator model. "
                                  "It does not look like a sysid_fit.json.")
        summary = store_fit(name, fit)
        return self._json(200, summary)

    def _collect(self):
        """Push the calibration suite to the hub and capture the session."""
        # Read the body before the busy check: whatever stays in the socket
        # becomes the next request on this keep-alive connection, and the
        # server answers that garbage with an HTML 400 (see _hubs).
        payload = self._read_body()
        if self.server.active_job() is not None:
            return self._error(409, "Something is already running. Cancel it first.")
        try:
            job = start_collect(self.server, payload)
        except BusyError as exc:
            return self._error(409, str(exc))
        return self._json(202, job.snapshot())

    def _tests(self):
        """The collectable tests, in suite order, with what each one does."""
        from overboard.sysid.sheet_form import guide_for
        query = urlparse(self.path).query
        bench = parse_qs(query).get("bench", ["0"])[0] == "1"
        tests = []
        for entry in SELECTABLE_TESTS:
            guide = guide_for(entry["id"], bench)
            setup = entry["setup"]
            if bench:
                setup = entry.get("bench_setup", setup)
            tests.append({
                "id": entry["id"],
                "repeats": entry["repeats"],
                "deps": list(entry["deps"]),
                "tape": entry["tape"],
                "auto": entry["auto"],
                "setup": setup,
                "does": guide.get("does", ""),
                "bench_skip": entry["id"] in BENCH_SKIPPED,
            })
        return self._json(200, {"tests": tests, "express": list(EXPRESS_TEST_IDS),
                                "anchor": list(ANCHOR_TEST_IDS),
                                "tape": list(TAPE_TEST_IDS)})

    def _sheet(self):
        """The measurement rows the session needs, and what is filled in."""
        query = urlparse(self.path).query
        params = parse_qs(query)
        name = (params.get("name") or ["robot"])[0]
        paths = calibration_paths(name)
        session = paths["session"]
        if not session.is_file():
            # No session yet is not an error. The studio asks for the sheet
            # every time it loads, and a 404 there is noise in the console
            # and in the operator's face. The empty sheet says the same
            # thing: there is nothing to fill in yet.
            return self._json(200, {"rows": [], "missing": 0, "total": 0,
                                    "name": name, "session": False,
                                    "tier": "none",
                                    "meta": [], "bad_rows": 0,
                                    "missing_rows": 0, "truncated": False,
                                    "geometry_warning": ""})
        rows = _sheet_rows(_session_runs(session))
        filled = read_sheet_rows(paths["sheet"], rows)
        missing = count_missing(filled)
        meta, flags = session_meta(name)
        # Express needs no tape; Anchor needs only odometry_straight; Lab
        # needs the rest. The tier is what the session asks for, not what
        # is filled in yet.
        tape_tests = {row["test"] for row in filled}
        if not filled:
            tier = "express"
        elif tape_tests <= set(ANCHOR_TAPE_TESTS):
            tier = "anchor"
        else:
            tier = "lab"
        geometry_warning = ""
        try:
            robot = read_robot_files().get("geometry", {}) or {}
            for entry in meta:
                try:
                    session_wheel = float(entry.get("wheel_diameter_mm") or 0)
                    robot_wheel = float(robot.get("WHEEL_DIAMETER_MM") or 0)
                except (TypeError, ValueError):
                    continue
                if session_wheel and robot_wheel and abs(
                        session_wheel - robot_wheel) > 0.5:
                    geometry_warning = (
                        f"Session says {session_wheel:g} mm wheel, "
                        f"robot_config.py says {robot_wheel:g} mm. "
                        "One of them is stale; the fit uses the session.")
                    break
        except Exception:
            geometry_warning = ""
        return self._json(200, {"rows": filled, "missing": missing,
                                "total": len(filled), "name": name,
                                "session": True, "tier": tier,
                                "weigh_in": read_weigh_in_rows(paths["sheet"]),
                                "meta": meta,
                                "bad_rows": flags["bad_rows"],
                                "missing_rows": flags["missing_rows"],
                                "truncated": flags["truncated"],
                                "geometry_warning": geometry_warning})

    def _fit(self):
        """Fit the model from the session and the filled sheet."""
        payload = self._read_body()
        name = payload.get("name") or "robot"
        try:
            gearing = _positive_or_none(payload.get("gearing"), "gearing")
            wall = _positive_or_none(payload.get("wall_distance_m"),
                                     "the wall distance")
            summary = fit_from_sheet(name, gearing=gearing,
                                     wall_distance_m=wall)
        except ValueError as exc:
            return self._error(400, str(exc))
        return self._json(200, summary)

    def _corner_box(self):
        """Audit and optionally fit Corner-Box T1-T5 SysId micro-trials."""
        import numpy as np
        from overboard.sysid.corner_box import (
            CornerBoxSession,
            TRIAL_SPECS,
            audit_corner_box_session,
            fit_corner_box,
            normalize_trial_id,
        )

        payload = self._read_body()
        raw_name = payload.get("name") or payload.get("robot_name")
        action = str(payload.get("action") or "").strip().lower()
        name = slugify(raw_name or "robot", "robot")
        raw_runs = payload.get("runs")
        if raw_runs is None and raw_name:
            paths = calibration_paths(name)
            if paths["session"].is_file():
                raw_runs = _session_runs(paths["session"])
        if raw_runs is None and action in ("run_tier", "retry", "fit"):
            paths = calibration_paths(name)
            raw_runs = _session_runs(paths["session"]) if paths["session"].is_file() else []
        if raw_runs is None:
            raise ValueError("Corner-Box runs are required.")
        if not isinstance(raw_runs, list):
            raise ValueError("runs must be a list.")

        runs = []
        for idx, run in enumerate(raw_runs):
            if not isinstance(run, dict):
                raise ValueError(f"Run {idx} must be an object.")
            item = dict(run)
            if "data" in item and not isinstance(item["data"], np.ndarray):
                item["data"] = np.asarray(item["data"], dtype=float)
            runs.append(item)

        wheel_radius_m = _positive_or_none(payload.get("wheel_radius_m"), "wheel_radius_m") or 0.028
        track_width_m = _positive_or_none(payload.get("track_width_m"), "track_width_m")
        gearing = _positive_or_none(payload.get("gearing"), "gearing") or 1.0
        sigma = _positive_or_none(payload.get("sigma"), "sigma") or 3.0
        gyro_threshold = _positive_or_none(
            payload.get("gyro_threshold_deg_s2"), "gyro_threshold_deg_s2"
        ) or 1200.0

        trial_id_norm = normalize_trial_id(str(payload.get("trial_id") or "")) if payload.get("trial_id") else None
        if action == "retry" and trial_id_norm and not payload.get("runs"):
            runs = [
                r for r in runs
                if normalize_trial_id(str(r.get("meta", {}).get("test") or r.get("name") or "")) != trial_id_norm
            ]

        audit = audit_corner_box_session(
            runs,
            wheel_radius_m=wheel_radius_m,
            track_width_m=track_width_m,
            sigma=sigma,
            gyro_threshold_deg_s2=gyro_threshold,
        )

        cb_session = CornerBoxSession(wheel_radius_m=wheel_radius_m, track_width_m=track_width_m)
        for run in runs:
            tid = normalize_trial_id(str(run.get("meta", {}).get("test") or run.get("name") or ""))
            if tid is not None:
                cb_session.record_run(run)
        if action == "retry" and trial_id_norm and not payload.get("runs"):
            cb_session.retry_trial(trial_id_norm)
        trials_dict = cb_session.to_dict()["trials"]
        for spec in TRIAL_SPECS:
            if spec.trial_id in trials_dict:
                trials_dict[spec.trial_id]["label"] = spec.label
                trials_dict[spec.trial_id]["name"] = spec.name
                trials_dict[spec.trial_id]["tier"] = spec.tier

        fit_result = None
        fit_note = None
        model_summary = None
        want_fit = bool(payload.get("fit", True)) or action == "fit"
        require_fit = bool(payload.get("require_fit", False)) or action == "fit"
        fit_runs = list(audit["ok_runs"]) + list(audit["non_corner_box_runs"])
        if want_fit and fit_runs:
            try:
                fit_result = fit_corner_box(
                    fit_runs,
                    wheel_radius_m=wheel_radius_m,
                    track_width_m=track_width_m,
                    gearing=gearing,
                    weigh_in=payload.get("weigh_in"),
                    poses=payload.get("poses"),
                )
                model_summary = summarize_fit(fit_result)
            except (ValueError, RuntimeError) as exc:
                if require_fit:
                    raise ValueError(str(exc)) from exc
                fit_note = str(exc)
        elif action == "fit" and not fit_runs:
            raise ValueError("No accepted Corner-Box session runs found yet. Run T1-T3 or T1-T5 first.")

        tier_status = audit["tier_status"]
        tier_num = int(tier_status.get("tier", 0) or 0)
        if not runs and action in ("run_tier", "retry"):
            message = (
                f"No Corner-Box session recorded yet for '{name}'. "
                "Collect T1-T3 (Tier 1) or T1-T5 (Tier 2) on the hub, or pass trial runs."
            )
        elif audit["flagged_trials"]:
            message = (
                f"Corner-Box Tier {tier_num}: {len(audit['ok_runs'])} ok, "
                f"{len(audit['flagged_trials'])} flagged."
            )
        else:
            message = f"{tier_status.get('tier_name', 'Corner-Box')}: {len(audit['ok_runs'])} ok."

        return self._json(200, {
            "audits": audit["audits"],
            "flagged_trials": audit["flagged_trials"],
            "ok_count": len(audit["ok_runs"]),
            "tier_status": tier_status,
            "tier": tier_num,
            "trials": trials_dict,
            "trial": trials_dict.get(trial_id_norm) if trial_id_norm else None,
            "fit": fit_result,
            "model": model_summary,
            "fit_note": fit_note,
            "message": message,
        })

    def _telemetry_observe(self):
        """Run the Disturbance Observer (DOB) on 50 Hz hub telemetry."""
        import numpy as np
        from overboard.sysid.disturbance_observer import (
            DEFAULT_CUTOFF_HZ,
            DEFAULT_FORCE_THRESHOLD_N,
            DisturbanceObserver,
            compare_plan_vs_reality,
        )

        payload = self._read_body()
        telemetry = (
            payload.get("telemetry")
            if payload.get("telemetry") is not None
            else payload.get("session_csv", payload.get("lines", payload.get("rows")))
        )
        if telemetry is None and payload.get("job_id"):
            job = self.server.get_job(str(payload["job_id"]))
            if job is None:
                return self._error(404, "Unknown job.")
            session_file = job.output_dir / "session.csv"
            if not session_file.is_file():
                raise ValueError("No recorded session CSV exists for that job.")
            telemetry = str(session_file)
        if telemetry is None:
            raise ValueError("Telemetry data is required.")

        config = payload.get("config")
        if config is not None and not isinstance(config, dict):
            raise ValueError("config must be an object.")
        cutoff_hz = _positive_or_none(payload.get("cutoff_hz"), "cutoff_hz") or DEFAULT_CUTOFF_HZ
        force_threshold_n = (
            _positive_or_none(payload.get("force_threshold_n"), "force_threshold_n")
            or DEFAULT_FORCE_THRESHOLD_N
        )
        linear_drag = float(payload.get("linear_drag_n_s_m") or 0.0)
        angular_drag = float(payload.get("angular_drag_nm_s_rad") or 0.0)
        if not (math.isfinite(linear_drag) and math.isfinite(angular_drag)):
            raise ValueError("Drag coefficients must be finite numbers.")

        planned_samples = payload.get("planned_samples")
        if planned_samples is None:
            planned_samples = payload.get("trajectory")
        if isinstance(planned_samples, dict):
            if isinstance(planned_samples.get("trajectory"), dict):
                planned_samples = planned_samples["trajectory"].get("samples")
            else:
                planned_samples = planned_samples.get("samples")

        observer = DisturbanceObserver(
            config=config,
            cutoff_hz=cutoff_hz,
            force_threshold_n=force_threshold_n,
            linear_drag_n_s_m=linear_drag,
            angular_drag_nm_s_rad=angular_drag,
        )
        obs = observer.observe(
            telemetry,
            planned_samples=planned_samples,
            segment_samples=payload.get("segment_samples"),
            waypoints=payload.get("waypoints"),
            default_segment_index=int(payload.get("default_segment_index") or 0),
        )
        result = obs.to_dict()
        rms_f = float(np.sqrt(np.mean(obs.f_hat_ext_n ** 2))) if obs.f_hat_ext_n.size else 0.0
        peak_f = float(np.max(np.abs(obs.f_hat_ext_n))) if obs.f_hat_ext_n.size else 0.0
        rms_tau = float(np.sqrt(np.mean(obs.tau_hat_ext_nm ** 2))) if obs.tau_hat_ext_nm.size else 0.0
        interactions_ui = []
        for item in obs.interaction_forces:
            entry = dict(item)
            entry.setdefault("waypoint", int(item.get("segment_index", 0)) + 1)
            entry.setdefault(
                "torque_nm",
                round(float(item.get("force_n", 0.0)) * float(item.get("moment_arm_m", 0.0)), 4),
            )
            interactions_ui.append(entry)
        result["interactions"] = interactions_ui
        result["rms_force_residual_n"] = rms_f
        result["peak_force_residual_n"] = peak_f
        result["rms_torque_residual_nm"] = rms_tau
        result["summary"] = (
            "; ".join(obs.cards)
            if obs.cards
            else f"No external load spikes above {force_threshold_n:.2f} N (RMS {rms_f:.2f} N)."
        )
        if planned_samples:
            try:
                result["comparison"] = compare_plan_vs_reality(
                    planned_samples,
                    telemetry,
                    track_width_m=(config or {}).get("track_width")
                    if isinstance(config, dict)
                    else None,
                )
            except (TypeError, ValueError):
                pass
        return self._json(200, result)

    def _telemetry_bake(self):
        """Bake empirical interaction forces into a mission document."""
        from overboard.sysid.disturbance_observer import (
            DisturbanceObserver,
            bake_interaction_forces,
        )

        payload = self._read_body()
        mission = payload.get("mission")
        if mission is None and "waypoints" in payload:
            mission = {"waypoints": payload["waypoints"]}
        elif isinstance(mission, list):
            mission = {"waypoints": mission}
        if not isinstance(mission, dict) or not isinstance(mission.get("waypoints"), list):
            raise ValueError("A mission object with waypoints is required.")

        interactions = payload.get("interactions")
        if interactions is None:
            interactions = payload.get("interaction_forces")
        if interactions is None and isinstance(payload.get("report"), dict):
            interactions = (
                payload["report"].get("interaction_forces")
                or payload["report"].get("interactions")
            )
        if interactions is None:
            telemetry = (
                payload.get("telemetry")
                if payload.get("telemetry") is not None
                else payload.get("session_csv", payload.get("lines", payload.get("rows")))
            )
            if telemetry is None:
                raise ValueError("interactions list or telemetry data is required.")
            planned = payload.get("planned_samples")
            if planned is None:
                planned = payload.get("trajectory")
            observer = DisturbanceObserver(config=payload.get("config"))
            obs = observer.observe(
                telemetry,
                planned_samples=planned,
                segment_samples=payload.get("segment_samples"),
                waypoints=mission.get("waypoints"),
            )
            interactions = obs.interaction_forces
        if not isinstance(interactions, list):
            raise ValueError("interactions must be a list.")

        baked = bake_interaction_forces(
            dict(mission),
            interactions,
            replace=bool(payload.get("replace", True)),
        )
        return self._json(200, {
            "mission": baked,
            "interaction_forces": baked["interaction_forces"],
        })

    def _pybricks_import(self):
        """Parse a Pybricks DriveBase script and synthesize a 50 Hz trajectory."""
        from overboard.importers.pybricks_script import (
            PybricksScriptError,
            record_pybricks_script,
        )
        from overboard.models.pybricks_drivebase import (
            DEFAULT_DT_S,
            DEFAULT_SETTLE_TIME_S,
            score_pybricks_script_audit,
            synthesize_pybricks_trajectory,
        )
        from overboard.models.robot_model import RobotConfig

        payload = self._read_body()
        source = payload.get("source")
        if source is None:
            source = payload.get("script")
        if not isinstance(source, str) or not source.strip():
            raise ValueError("A Pybricks Python script source is required.")

        start_pose = payload.get("start_pose")
        if start_pose is not None:
            if isinstance(start_pose, dict):
                x0 = _finite_number(start_pose.get("x", 0.2), "start_pose.x")
                y0 = _finite_number(start_pose.get("y", 0.2), "start_pose.y")
                if start_pose.get("heading") is not None:
                    h0 = _finite_number(start_pose.get("heading"), "start_pose.heading")
                else:
                    h0 = math.radians(
                        _finite_number(start_pose.get("heading_deg", 0.0), "start_pose.heading_deg")
                    )
                start_pose = (x0, y0, h0)
            elif isinstance(start_pose, (list, tuple)) and len(start_pose) == 3:
                start_pose = tuple(_finite_number(v, "start_pose") for v in start_pose)
            else:
                raise ValueError(
                    "start_pose must be a [x, y, heading] list or {x, y, heading_deg} object."
                )

        dt = _positive_or_none(payload.get("dt"), "dt") or DEFAULT_DT_S
        settle_raw = payload.get("settle_time_s")
        if settle_raw is not None:
            settle_time_s = _finite_number(settle_raw, "settle_time_s")
            if settle_time_s < 0.0:
                raise ValueError("settle_time_s cannot be negative.")
        else:
            settle_time_s = DEFAULT_SETTLE_TIME_S

        raw_cfg = payload.get("config") or payload.get("robot_config")
        robot_cfg = None
        if raw_cfg is not None:
            if not isinstance(raw_cfg, dict):
                raise ValueError("config must be an object.")
            robot_cfg = RobotConfig(raw_cfg)

        try:
            recorded = record_pybricks_script(source, start_pose=start_pose)
            synthesized = synthesize_pybricks_trajectory(
                recorded,
                robot_config=robot_cfg,
                start_pose=recorded.start_pose,
                dt=dt,
                settle_time_s=settle_time_s,
            )
        except PybricksScriptError as exc:
            raise ValueError(str(exc)) from exc

        rc = synthesized.get("robot_config")
        rc_dict = (
            dict(rc)
            if isinstance(rc, dict)
            else {
                "mass": float(rc.mass),
                "inertia": float(rc.inertia),
                "track_width": float(rc.track_width),
                "wheel_radius": float(rc.wheel_radius),
                "v_max_rad_s": float(rc.v_max_rad_s),
                "t_max_nm": float(rc.t_max_nm),
                "gearing": float(rc.gearing),
                "cof": float(rc.cof),
                "width_m": float(getattr(rc, "width_m", RobotConfig.DEFAULT_WIDTH_M)),
                "length_m": float(getattr(rc, "length_m", RobotConfig.DEFAULT_LENGTH_M)),
                "front_bumper_m": float(getattr(rc, "front_bumper_m", RobotConfig.DEFAULT_FRONT_BUMPER_M)),
                "back_bumper_m": float(getattr(rc, "back_bumper_m", RobotConfig.DEFAULT_BACK_BUMPER_M)),
            }
            if rc is not None
            else None
        )

        waste_metrics = dict(synthesized["waste_metrics"])
        waste_metrics.setdefault("settling_pause_s", float(waste_metrics.get("settle_time_s", 0.0)))
        waste_metrics.setdefault("turn_count", int(waste_metrics.get("num_turns", 0)))

        audit_data = None
        reach_data = None
        try:
            audit_data = score_pybricks_script_audit(
                synthesized,
                scoring_profile=str(payload.get("scoring_profile") or "balanced").lower(),
                target_time_s=payload.get("target_time_s"),
                max_time_s=payload.get("max_time_s"),
                envelope_limit_m=float(payload.get("envelope_limit_m") or 0.02),
            )
            reach_data = dict(audit_data.get("reachability") or {})
            max_env_m = float(reach_data.get("max_envelope_radius_m", 0.0))
            reach_data.setdefault("max_envelope_m", max_env_m)
            reach_data.setdefault("max_envelope_cm", max_env_m * 100.0)
        except ImportError:
            audit_data = None

        return self._json(200, {
            "commands": [c.as_dict() for c in recorded.commands],
            "motion_commands": [c.as_dict() for c in recorded.motion_commands],
            "alignment": recorded.alignment.as_dict(),
            "wheel_diameter_mm": recorded.wheel_diameter_mm,
            "axle_track_mm": recorded.axle_track_mm,
            "final_settings": recorded.final_settings,
            "speed_split_sequences": recorded.speed_split_sequences,
            "action_boundaries": recorded.action_boundaries,
            "warnings": list(recorded.warnings),
            "samples": synthesized["samples"],
            "waypoints": synthesized["waypoints"],
            "segments": synthesized["segments"],
            "waste_metrics": waste_metrics,
            "start_pose": synthesized["start_pose"],
            "robot_config": rc_dict,
            "score": audit_data.get("score") if audit_data else None,
            "score_version": audit_data.get("score_version") if audit_data else None,
            "categories": audit_data.get("categories") if audit_data else None,
            "ratios": audit_data.get("ratios") if audit_data else None,
            "passed": audit_data.get("passed") if audit_data else None,
            "audit_card": audit_data.get("audit_card") if audit_data else None,
            "audit": audit_data,
            "reachability": reach_data,
            "cpu_summary": audit_data.get("cpu_summary") if audit_data else None,
        })

    def _save_sheet(self):
        """Save the operator's measurements."""
        payload = self._read_body()
        name = payload.get("name") or "robot"
        rows = payload.get("rows")
        weigh = payload.get("weigh_in")
        if not isinstance(rows, list):
            return self._error(400, "The sheet has no rows.")
        if weigh is not None and not isinstance(weigh, list):
            return self._error(400, "The weigh-in rows are not a list.")
        paths = calibration_paths(name)
        try:
            save_sheet(paths["sheet"], rows + (weigh or []))
        except OSError as exc:
            return self._error(500, f"Could not save the sheet: {exc}")
        # The same rows the GET returns: every measurement the session
        # needs, with whatever is filled in. The rows the browser sent are
        # not the whole sheet.
        if paths["session"].is_file():
            shown = read_sheet_rows(
                paths["sheet"], _sheet_rows(_session_runs(paths["session"])))
        else:
            shown = read_sheet_rows(paths["sheet"], rows)
        missing = count_missing(shown)
        tape_tests = {row["test"] for row in shown}
        if not shown and paths["session"].is_file():
            tier = "express"
        elif shown and tape_tests <= set(ANCHOR_TAPE_TESTS):
            tier = "anchor"
        elif shown:
            tier = "lab"
        else:
            tier = "none"
        return self._json(200, {"rows": shown, "missing": missing,
                                "total": len(shown), "name": name,
                                "session": paths["session"].is_file(),
                                "tier": tier,
                                "weigh_in": read_weigh_in_rows(paths["sheet"])})

    def _cancel_job(self, job_id):
        # See _hubs: the cancel carries an (empty) body that has to be
        # read, or the next request on this connection 501s.
        self._read_body()
        job = self.server.get_job(job_id)
        if job is None:
            return self._error(404, "Unknown job.")
        if job.status == "running":
            # Ask for the cancel and kill the whole tree: the candidates
            # are solved in worker processes, and killing only the parent
            # left them running at full speed (KI-037).
            #
            # The job stays "running" until the process is really gone, so
            # the studio does not accept a second solve while the first
            # one is still finishing.
            job.cancel_requested = True
            _terminate_tree(job.proc)
            job.notify_done()
        return self._json(200, job.snapshot())

    def _save_mission(self):
        payload = self._read_body()
        mission = payload.get("mission")
        if mission is not None:
            waypoints, scoring = mission_parts(mission)
            extras = mission_extras(mission)
        else:
            waypoints, scoring = payload.get("waypoints"), payload.get("scoring") or {}
            extras = mission_extras(payload)
        if not isinstance(waypoints, list) or len(waypoints) < 2:
            raise ValueError("A mission needs at least two waypoints.")
        # The score's timing metadata travels with the mission, so a save
        # must not silently drop it.
        resolve_scoring(scoring, {}, False)
        name = slugify(payload.get("name"))
        MISSIONS_DIR.mkdir(exist_ok=True)
        # The repository is made before the file is written, so its first
        # commit is the folder itself and the mission gets a commit of its own.
        ensure_mission_repo()
        path = MISSIONS_DIR / f"{name}.json"
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(mission_document(waypoints, scoring, extras=extras),
                      handle, indent=1)
        # Every save is a commit, so the mission has a history.
        commit, commit_error = commit_mission(
            name, payload.get("message") or f"Mission {name}")
        response = {"name": name, "path": str(path), "commit": commit,
                    "history": mission_history(name)}
        if commit_error:
            # The mission is saved, but it is not in the history. The studio
            # says so instead of pretending the save is a commit.
            response["commit_error"] = commit_error
        return self._json(200, response)

    def _mission_history(self):
        query = urlparse(self.path).query
        params = parse_qs(query)
        name = slugify((params.get("name") or ["robot"])[0])
        return self._json(200, {"name": name, "history": mission_history(name)})

    def _restore_mission(self):
        payload = self._read_body()
        name = slugify(payload.get("name"))
        sha = payload.get("sha")
        if not sha:
            raise ValueError("Give the commit to restore.")
        waypoints = restore_mission(name, sha)
        mission_waypoints, scoring = mission_parts(waypoints)
        extras = mission_extras(waypoints)
        if mission_waypoints is None:
            raise ValueError("That commit is not a mission.")
        return self._json(200, {"name": name, "waypoints": mission_waypoints,
                                "scoring": scoring,
                                **extras,
                                "mission": mission_document(mission_waypoints, scoring, extras=extras),
                                "history": mission_history(name)})


def create_server(port, presets, initial):
    """Start the studio on the first free port at or after `port`."""
    attempts = [port] if port == 0 else list(range(port, port + 10))
    last_error = None
    for candidate in attempts:
        try:
            return StudioServer(("127.0.0.1", candidate), StudioHandler,
                                presets, initial)
        except OSError as exc:
            last_error = exc
    raise RuntimeError(
        f"No free port between {attempts[0]} and {attempts[-1]}: {last_error}"
    )


def build_initial(config_path=None, waypoints_path=None, auto_solve=False, options=None):
    """The mission and robot the studio opens with."""
    initial = {"config": None, "waypoints": None, "config_name": None,
               "auto_solve": bool(auto_solve), "options": dict(options or {})}
    # A fitted plant is only used by the validator, so it turns validation on.
    if initial["options"].get("sysid_fit") and not initial["options"].get("validate"):
        initial["options"]["validate"] = True

    config_file = Path(config_path) if config_path else EXAMPLES_DIR / "fll_choreo.json"
    if not config_file.is_absolute():
        config_file = REPO_ROOT / config_file
    data = _read_json(config_file)
    if data is not None:
        initial["config"] = data
        initial["config_name"] = config_file.stem

    if waypoints_path:
        waypoint_file = Path(waypoints_path)
        if not waypoint_file.is_absolute():
            waypoint_file = REPO_ROOT / waypoint_file
        data = _read_json(waypoint_file)
        mission_waypoints, scoring = mission_parts(data)
        extras = mission_extras(data)
        if mission_waypoints is not None:
            initial["waypoints"] = mission_waypoints
            if scoring:
                initial["scoring"] = scoring
            if extras:
                initial.update(extras)
    return initial


def run_studio(config_path=None, waypoints_path=None, port=8000, presets=None,
               auto_solve=False, options=None):
    """Run the studio until the user stops it."""
    initial = build_initial(config_path=config_path, waypoints_path=waypoints_path,
                            auto_solve=auto_solve, options=options)
    try:
        server = create_server(port, presets, initial)
    except RuntimeError as exc:
        print(f"Studio error: {exc}")
        raise SystemExit(1)

    actual_port = server.server_address[1]
    url = f"http://127.0.0.1:{actual_port}"
    print("OVERBOARD studio")
    print(f"  Open {url} in your browser. Press Ctrl+C here to stop.")
    try:
        webbrowser.open(url)
    except Exception:
        pass

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStudio stopped.")
    finally:
        job = server.active_job()
        if job and job.proc is not None:
            try:
                job.proc.terminate()
            except OSError:
                pass
        server.shutdown()
        server.server_close()
