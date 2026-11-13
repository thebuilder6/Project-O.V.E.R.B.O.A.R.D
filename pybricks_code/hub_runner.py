"""
HUB RUNNER (Pybricks MicroPython)
----------------------------------
Entry point for a trajectory pushed from the host.

The host writes the packed trajectory to hub_mission.py next to this file
(main.py --push-hub) and pushes this script. pybricksdev bundles the local
imports, so robot_config, ramsete_compact_events and hub_mission all travel
with it.

The console output is the result channel:
  - 50 Hz execution telemetry is buffered in Hub RAM during the run and printed
    between TELEMETRY_START and TELEMETRY_END upon completion (Phase 2.3).
  - Type A wall-datum alignment events ("wall_align" / wall_align_events) run
    stall detection and atomic dead-reckoning reset in the loop (Phase 2.4).
  - The final pose is printed as POSE,x_m,y_m,heading_deg and every exported
    event as EVENT,name, so the host can turn the session into last_run.csv
    and poses.csv.
"""

import umath as math
from pybricks.tools import run_task

import robot_config
from ramsete_compact_events import follow_trajectory
from hub_mission import samples, config, events

# Actions for the exported events. Fill this in for your robot; the archived
# archive/mission_5_lambdas.py shows the same idea with a nested table. An
# event with no action here is only reported, so the trajectory still runs.
MISSION_EVENTS = {}

# Buffer 50 Hz execution telemetry in Hub RAM and emit after stop() (Phase 2.3).
LOG_TELEMETRY = True


def _report(name):
    """Stand-in action for an event the robot has no action for."""

    def action():
        print("EVENT,%s" % name)

    return action


def _event_map():
    """Map exported event names onto actions."""
    actions = {}
    for _, name in events or ():
        actions[name] = MISSION_EVENTS.get(name) or _report(name)
    return actions


async def main():
    print("Hub runner: following the pushed trajectory...")
    cfg = config if isinstance(config, dict) else {}
    log_telem = cfg.get("log_telemetry", LOG_TELEMETRY)
    wall_align_events = cfg.get("wall_align_events")

    x, y, heading = await follow_trajectory(
        robot_config.drivebase,
        samples,
        config=cfg,
        events=events,
        event_map=_event_map(),
        log_telemetry=log_telem,
        motor_left=getattr(robot_config, "motorLeft", None),
        motor_right=getattr(robot_config, "motorRight", None),
        hub=getattr(robot_config, "hub", None),
        wall_align_events=wall_align_events,
    )
    print("POSE,%.4f,%.4f,%.2f" % (x, y, math.degrees(heading)))
    print("Hub runner: done.")


run_task(main())
