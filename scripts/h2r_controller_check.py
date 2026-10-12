"""Compare external-state control to original REGRIND manager calls over a trace.

This is a native deployment diagnostic, not a common-task benchmark score.
"""
import argparse
import copy
import json
import os
import sys
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--checkpoint", required=True)
parser.add_argument("--task", default="Regrind-LeapHand-Scissors-Play-v0")
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--trace-output", type=Path)
parser.add_argument("--steps", type=int, default=16)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args, fast_shutdown=True).app

import gymnasium as gym
import numpy as np
import torch
from isaaclab.utils.math import quat_apply
import isaaclab_tasks
from isaaclab_tasks.utils import load_cfg_from_registry, parse_env_cfg
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
from rsl_rl.runners import OnPolicyRunner
import rsl_rl.runners.on_policy_runner as runner_module

import regrind.tasks
from regrind.modules.actor_critic import CustomActorCritic
from regrind.deployment.h2r import ExternalStateController, capture_state


@torch.inference_mode()
def main():
    task = args.task
    cfg = parse_env_cfg(task, device=args.device, num_envs=1)
    cfg.seed = 7
    cfg.commands.motion.traj_aug_enabled = False
    cfg.commands.motion.rsi_enabled = False
    cfg.commands.motion.debug_vis = False
    raw_env = gym.make(task, cfg=cfg)
    env = raw_env.unwrapped
    agent_cfg = load_cfg_from_registry(task, "rsl_rl_cfg_entry_point")
    runner_module.CustomActorCritic = CustomActorCritic
    wrapped = RslRlVecEnvWrapper(raw_env, clip_actions=agent_cfg.clip_actions)
    runner = OnPolicyRunner(wrapped, agent_cfg.to_dict(), log_dir=None, device=args.device)
    runner.load(args.checkpoint)
    policy = runner.get_inference_policy(device=args.device)
    controller = ExternalStateController(env, policy, agent_cfg.clip_actions)
    try:
        env.reset(seed=7)
        initial = capture_state(env)
        controller.reset(initial, seed=7)
        trace = []
        command = env.command_manager.get_term("motion")
        # Original observation manager, actor/normalizer and action manager,
        # applied to a physically evolving native scene.
        for tick in range(args.steps):
            state = capture_state(env)
            with torch.inference_mode():
                if tick % cfg.decimation == 0:
                    command.time_steps[:] = tick // cfg.decimation
                    obs = env.observation_manager.compute_group("policy", update_history=True)
                    action = policy({"policy": obs})
                    if agent_cfg.clip_actions is not None:
                        action = action.clamp(-agent_cfg.clip_actions, agent_cfg.clip_actions)
                    env.action_manager.process_action(action)
                env.action_manager.apply_action()
                expected = controller.read_controls()
                trace.append({"state": state, "expected": expected,
                              "observation": obs.clone(), "action": action.clone()})
                env.scene.write_data_to_sim()
                env.sim.step(render=False)
                env.scene.update(cfg.sim.dt)
        controller.reset(initial, seed=7)
        errors = dict(observation=0., action=0., finger_target=0., force=0., torque=0.)
        fields = {"finger_target": "position_targets_rad", "force": "root_force_world_n",
                  "torque": "root_torque_world_nm"}
        for tick, row in enumerate(trace):
            got = controller.control(row["state"], tick, tick * cfg.sim.dt)
            errors["observation"] = max(errors["observation"], float(
                (controller.last_observation - row["observation"]).abs().max()))
            errors["action"] = max(errors["action"], float(
                (controller.last_action - row["action"]).abs().max()))
            assert got["joint_names"] == row["expected"]["joint_names"]
            for key, field in fields.items():
                errors[key] = max(errors[key], float(np.max(np.abs(
                    np.asarray(got[field]) - row["expected"][field]))))
        # Check malformed clocks are rejected, rather than altering the phase.
        rejected_clock = False
        try:
            controller.control(trace[-1]["state"], args.steps, -1.)
        except ValueError:
            rejected_clock = True
        # Re-express the same physical twist at a different COM, as required
        # when common URDF and private USD inertial origins differ.
        state = trace[-1]["state"]
        controller.write_state(state)
        native_before = capture_state(env)
        env.action_manager.apply_action()
        control_before = controller.read_controls()
        shifted = copy.deepcopy(state)
        delta = torch.tensor([[.02, -.01, .03]], device=env.device)
        for name in ("robot", "object"):
            packet = shifted[name]
            root = torch.tensor([packet["root_link_pose_com_velocity"]], device=env.device)
            offset = quat_apply(root[:, 3:7], delta)
            root[:, 7:10] += torch.cross(root[:, 10:], offset, dim=-1)
            packet["root_link_pose_com_velocity"] = root[0].tolist()
            packet["root_com_local_m"] = (np.asarray(packet["root_com_local_m"])+delta[0].cpu().numpy()).tolist()
        controller.write_state(shifted)
        native_after = capture_state(env)
        errors["shifted_com_state"] = max(float(np.max(np.abs(
            np.asarray(native_after[name]["root_link_pose_com_velocity"])-native_before[name]["root_link_pose_com_velocity"])))
            for name in ("robot", "object"))
        env.action_manager.apply_action()
        control_after = controller.read_controls()
        def link_moment(control, packet):
            q = torch.tensor([packet["root_link_pose_com_velocity"][3:7]], device=env.device)
            com = torch.tensor([packet["root_com_local_m"]], device=env.device)
            offset = quat_apply(q, com)[0].cpu().numpy()
            return np.asarray(control["root_torque_world_nm"])+np.cross(offset, control["root_force_world_n"])
        errors["shifted_com_link_moment"] = float(np.max(np.abs(
            link_moment(control_before, state["robot"])-link_moment(control_after, shifted["robot"]))))
        passed = max(errors.values()) < 2e-5 and rejected_clock
        result = {"kind": "native_external_controller_parity", "status": "passed" if passed else "failed",
                  "checkpoint": args.checkpoint, "physics_steps": args.steps,
                  "policy_period_s": cfg.decimation * cfg.sim.dt, "servo_period_s": cfg.sim.dt,
                  "max_absolute_errors": errors, "rejects_wrong_clock": rejected_clock,
                  "physical_benchmark_result": False}
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n")
        if args.trace_output:
            args.trace_output.write_text(json.dumps({
                "seed": 7, "physics_dt": cfg.sim.dt, "initial_state": initial,
                "steps": [{"state": row["state"], "expected": row["expected"]}
                          for row in trace]}, allow_nan=False) + "\n")
        print(json.dumps(result))
        assert passed, result
    finally:
        wrapped.close()


try:
    main()
except BaseException:
    import traceback
    traceback.print_exc()
    sys.stdout.flush(); sys.stderr.flush()
    os._exit(1)  # Isaac fast shutdown otherwise masks Python failures with exit 0.
app.close(wait_for_replicator=False)
