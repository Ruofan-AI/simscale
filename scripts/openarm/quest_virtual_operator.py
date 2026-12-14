"""A scripted operator that holds the Quest controllers: PutPotOnCooktop through the live teleop path.

Each tick it emits a Quest controller packet (the 24 floats the headset pipeline emits), and
``run_session`` takes it from there exactly as for the headset: button edges become
commands, the clutch maps controller motion to TCP targets, the driver turns them into
joint actions and the recorder wrapper records them. Only the packet's origin differs.

The motion is the Phase 5 scripted episode (``scripted_pot_episode.Plan``): per control
step each hand's controller is placed at that arm's planned TCP pose. Only the reach to
above the pre-grasp differs: the plan moves the joints there, which drags the hand along
the planner's joint path; the operator moves the hand on a straight line from where it is,
as a person does, and leaves the arm's posture to the teleop IK. The operator clutches
the way a person would compensate by eye: it squeezes while holding the controller at the
measured TCP pose, so with gain 1 the clutch target is the controller pose itself. It
re-clutches before the controller leaves the clutch's 0.45 m translation bound. The trigger
closes a gripper when the plan closes it.

Per episode: right A starts recording at the post-reset scene, the plan runs, right B
saves. A save the session refuses (task not successful) is followed by left X (discard).
An episode the task terminates (an object fell below the table) ends there, unsaved, and the
next episode starts.
Every tick's packet is in <output_dir>/<output_name>.controller_log.npz, which
``scripts/teleop_quest.py --input log`` replays.

    OMNI_KIT_ACCEPT_EULA=YES .venv/bin/python scripts/openarm/quest_virtual_operator.py --headless \
        --episodes 3 --output_dir /tmp/quest_op --output_name openarm_pot_quest --report /tmp/quest_op/report.json
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from simscale.envs.launcher import add_simulation_args, launch_app

TASK = "PutPotOnCooktop-v0"
ASSETS = Path(__file__).resolve().parents[2] / "objects"
RECLUTCH_M = 0.40  # under the clutch's 0.45 m translation bound
REACH_S = 2.0  # the plan's reach segment
AT_LIMIT_RAD = 0.01  # a joint this close to its USD limit counts as at the limit


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--pair", default="000000", help="pot/cooktop asset index")
    parser.add_argument("--demos", default="pot_000000.npz", help="glob of YAM pot demos for the handle grasps")
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--output_name", default="openarm_pot_quest")
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--save-failures", action="store_true")
    parser.add_argument("--max-lead-rad", type=float, default=0.1, help="driver joint reference lead bound")
    add_simulation_args(parser)
    args = parser.parse_args()

    from simscale.configs import resolve_device

    overrides = {"robot": {"name": "openarm"}}
    args.device = resolve_device(TASK, "teleoperation", None, overrides)
    session = launch_app(args)

    # scipy must load after Kit (loading it first crashes Kit's startup).
    from scipy.spatial.transform import Rotation, Slerp
    import torch

    import scripted_pot_episode
    from pot_grasps import demo_grasps, pose_matrix
    from probe_scene import pot_pose
    from usd_fk import UsdChain

    from simscale.teleoperation.quest.clutch import ControllerSample, Pose
    from simscale.teleoperation.quest.driver import JointPositionTeleop
    from simscale.teleoperation.quest.environment import make_environment
    from simscale.teleoperation.quest.loop import (
        Command, ControllerLog, InputSource, Outcome, SourceTick, fired_terminations, run_session,
    )
    from simscale.teleoperation.quest.packet import encode_packet

    scripted_pot_episode.Rotation, scripted_pot_episode.Slerp = Rotation, Slerp
    Plan, CLOSED = scripted_pot_episode.Plan, scripted_pot_episode.APPROACH_CLOSURE
    from scripted_pot_episode import ABOVE_PREGRASP, PREGRASP_BACK, back_along_approach, interpolate_pose, smooth

    def to_pose(T):
        return Pose(tuple(T[:3, 3].tolist()), tuple(Rotation.from_matrix(T[:3, :3]).as_quat().tolist()))

    class PotOperator(InputSource):
        """Episodes of [A] + plan + [B] (+ [X] when the save is refused), then QUIT."""

        def __init__(self, env, chain, demos, episodes):
            self.env, self.chain, self.demos, self.remaining = env, chain, demos, episodes
            self.sides = {m.side: m.name for m in env.robot.spec.manipulators}
            self.queue, self.results, self.plan = [], [], None
            self.anchor = {side: None for side in self.sides}
            self.reach = {}

        def measured(self, side):
            pose = self.env.robot.arm(self.sides[side]).eef_pose_w()[0].cpu().numpy()
            return pose_matrix(pose[:3], pose[3:7])

        def hand(self, side, desired, closure, buttons):
            """The sample that puts the clutch target on ``desired``, re-clutching when needed."""
            trigger = 1.0 if closure > CLOSED else 0.0
            anchor = self.anchor[side]
            if anchor == "drop":  # one released tick before squeezing again
                self.anchor[side] = "release"
                return ControllerSample(to_pose(desired), True, 0.0, trigger, **buttons)
            if anchor == "release" or anchor is None:
                # Squeeze while holding the controller at the measured TCP: anchor == tool.
                pose = to_pose(self.measured(side))
                self.anchor[side] = pose.position_m
                return ControllerSample(pose, True, 1.0, trigger, **buttons)
            if np.linalg.norm(desired[:3, 3] - np.asarray(anchor)) > RECLUTCH_M:
                self.anchor[side] = "release"
                self.result.setdefault("reclutch_ticks", []).append([side, self.result.get("ticks", 0)])
                return ControllerSample(to_pose(desired), True, 0.0, trigger, **buttons)
            return ControllerSample(to_pose(desired), True, 1.0, trigger, **buttons)

        def reach_pose(self, name, side):
            """This tick's hand pose on the straight line from the hand to above the pre-grasp."""
            if name not in self.reach:
                pre = back_along_approach(self.plan.grasp[name], PREGRASP_BACK)
                self.reach[name] = [self.measured(side), back_along_approach(pre, 0.0, ABOVE_PREGRASP), 0]
            start, end, ticks = self.reach[name]
            self.reach[name][2] = ticks = ticks + 1
            return interpolate_pose(start, end, smooth(min(1.0, ticks / self.plan.steps(REACH_S))))

        def count_motor_limits(self, env):
            """Per arm, the ticks whose last control step saturated a motor (any physics step) or
            ended with a joint within ``AT_LIMIT_RAD`` of its USD limit."""
            robot = env.scene["robot"]
            limits = robot.data.joint_pos_limits.torch[0]
            position = robot.data.joint_pos.torch[0]
            for side, name in self.sides.items():
                response = robot.actuators[f"{side}_arm"].streams[0].response
                last = self.saturated_steps.get(side, 0)
                last = 0 if response.saturated_steps < last else last  # the response resets with the scene
                self.saturated_steps[side] = response.saturated_steps
                ids = env.robot.arm(name).arm_joint_ids
                margin = torch.minimum(position[ids] - limits[ids, 0], limits[ids, 1] - position[ids])
                for key, hit in (("saturated_ticks", response.saturated_steps > last),
                                 ("at_limit_ticks", bool((margin < AT_LIMIT_RAD).any()))):
                    counts = self.result.setdefault(key, {s: 0 for s in self.sides})
                    counts[side] += int(hit)

        def held(self, buttons=None):
            """Both controllers released at the measured TCPs, with optional button presses."""
            buttons = buttons or {}
            return encode_packet({side: ControllerSample(to_pose(self.measured(side)), True, 0.0, 0.0,
                                                         **buttons.get(side, {})) for side in self.sides})

        def poll(self, env):
            if self.plan is None:
                if self.remaining == 0:
                    return SourceTick(self.held(), True, False, (Command.QUIT,))
                self.remaining -= 1
                self.plan = Plan(env, self.chain, self.demos)
                self.steps = self.plan.commands()
                self.anchor = {side: None for side in self.sides}
                self.reach = {}
                self.last = {}
                self.saturated_steps = {}
                self.result = {"demo": self.plan.demo, "plan_reach_error": self.plan.reach_error, "phase_end": {}}
                return SourceTick(self.held({"right": {"primary": 1.0}}), True)  # A: start recording
            for phase, step in self.steps:
                if phase == "begin_carry":
                    self.plan.begin_carry(pot_pose(env), {self.sides[s]: self.measured(s) for s in self.sides})
                    # Re-clutch both hands at the grasp, so the carry stays inside the clutch bound.
                    self.anchor = {side: "drop" for side in self.sides}
                    continue
                self.result["ticks"] = self.result.get("ticks", 0) + 1
                self.count_motor_limits(env)
                samples, row = {}, {"pot_z": float(pot_pose(env)[2, 3])}
                for side, name in self.sides.items():
                    command = step[name]
                    if phase == f"{name}_reach":
                        desired = self.reach_pose(name, side)
                    else:
                        desired = command.pose if command.joints is None else self.plan.ik[name].fk(command.joints)
                    samples[side] = self.hand(side, desired, command.closure, {})
                    # Tracking error of the previous tick's target, measured before this tick's step.
                    row[f"{side}_tcp_err_m"] = float(np.linalg.norm(self.measured(side)[:3, 3] - self.last.get(side, desired)[:3, 3]))
                    row[f"{side}_grasp"] = bool(env.robot.arm(name).is_grasping("pot")[0])
                    self.last[side] = desired
                trace = self.result["phase_end"].setdefault(phase, {"ticks": 0, "max_tcp_err_m": {}})
                trace["ticks"] += 1
                for side in self.sides:
                    trace["max_tcp_err_m"][side] = round(max(trace["max_tcp_err_m"].get(side, 0.0), row[f"{side}_tcp_err_m"]), 4)
                trace["end"] = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}
                return SourceTick(encode_packet(samples), True)
            if "save" not in self.result:
                self.result["save"] = "pending"
                self.result["success_at_save"] = bool(env.get_task_success()[0])  # before B resets the scene
                return SourceTick(self.held({"right": {"secondary": 1.0}}), True)  # B: save
            self.plan = None
            return SourceTick(self.held({"left": {"primary": 1.0}}), True)  # X: discard (only after a refused save)

        def on_outcome(self, command, outcome, tick):
            if command is Command.DISCARD and "save" not in self.result:
                self.result["save"] = "terminated"
                self.result["terminated_by"] = fired_terminations(self.env)
                self.results.append(self.result)
                print("EPISODE", json.dumps(self.result), flush=True)
                self.plan = None
            if command is Command.SAVE:
                self.result["save"] = outcome.value
                self.results.append(self.result)
                print("EPISODE", json.dumps(self.result), flush=True)
                if outcome is Outcome.SAVED:
                    self.plan = None

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    assets = {"pot": str(ASSETS / "Pot_eval" / f"cooking_pot_{args.pair}"),
              "cooktop": str(ASSETS / "Cooktop_eval" / f"induction_cooktop_{args.pair}")}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    env, wrapper = make_environment(TASK, assets, overrides=overrides, device=args.device, seed=args.seed,
                                    output_dir=str(args.output_dir), output_filename=args.output_name,
                                    grasp_ray_viz=False)
    driver = JointPositionTeleop(env, gain=1.0, max_lead_rad=args.max_lead_rad)
    source = PotOperator(env, UsdChain(env.scene["robot"].cfg.spawn.usd_path), demo_grasps(args.demos), args.episodes)
    # Same meta keys as scripts/teleop_quest.py, so its --input log replays this log.
    meta = {"task": TASK, "robot": env.robot.spec.name, "assets": assets, "seed": args.seed,
            "gain": 1.0, "save_failures": args.save_failures}
    summary = run_session(env, wrapper, driver, source, log=ControllerLog(meta), output_dir=args.output_dir,
                          log_name=f"{args.output_name}.controller_log.npz", save_failures=args.save_failures,
                          is_running=session.is_running)
    summary["episodes"] = source.results
    args.report.write_text(json.dumps(summary, indent=1))
    print("SUMMARY", json.dumps({k: v for k, v in summary.items() if k != "episodes"}), flush=True)
    wrapper.close()
    env.close()
    session.close()


if __name__ == "__main__":
    main()
