"""Validate the common task's native loader/scene; not a benchmark score."""
import argparse
import json
import os
import sys
import traceback
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--output", type=Path, required=True)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args, fast_shutdown=True).app

import gymnasium as gym
import h5py
import torch
import isaaclab_tasks
from isaaclab_tasks.utils import parse_env_cfg
import regrind.tasks


@torch.inference_mode()
def main():
    task = "Regrind-H2R-LeapHand-Scissors-Play-v0"
    cfg = parse_env_cfg(task, device=args.device, num_envs=1)
    env = gym.make(task, cfg=cfg)
    try:
        raw = env.unwrapped
        mapping = json.loads((Path(os.environ["H2R_REGRIND_INPUT"]) / "input.json").read_text())
        motion = raw.command_manager.get_term("motion").motion
        with h5py.File(cfg.commands.motion.demo_path) as f:
            count = len(f["qpos"])
        duration = (count-1)*cfg.commands.motion.demo_dt
        speed_factor = duration/((raw.max_episode_length-1)*raw.step_dt)
        assert abs(speed_factor-1) < 1e-12
        assert len(motion.demo_qpos) == mapping["frames_30hz"]
        assert abs(duration-mapping["duration_s"]) < 1e-12
        assert cfg.commands.motion.keypoint_scale == 1
        assert not cfg.scene.robot.spawn.rigid_props.disable_gravity
        env.reset(seed=0)
        for _ in range(4):
            env.step(torch.zeros((1, raw.action_manager.total_action_dim), device=raw.device))
        result = {"kind": "common_native_task_configuration_check", "formal_benchmark_result": False,
                  "reference_sha256": cfg.h2r_reference_sha256, "policy_frames": len(motion.demo_qpos),
                  "source_duration_s": duration, "speed_factor": speed_factor,
                  "policy_dt_s": raw.step_dt, "native_physics_dt_s": cfg.sim.dt,
                  "object_keypoint_scale": cfg.commands.motion.keypoint_scale,
                  "object_usd": cfg.scene.object.spawn.usd_path,
                  "steps": 4, "finite_robot_state": bool(torch.isfinite(raw.scene["robot"].data.root_state_w).all()),
                  "finite_object_state": bool(torch.isfinite(raw.scene["object"].data.root_state_w).all())}
        assert result["finite_robot_state"] and result["finite_object_state"]
        args.output.write_text(json.dumps(result, indent=2)+"\n")
        print(json.dumps(result), flush=True)
    finally:
        env.close()


try:
    main()
except BaseException:
    traceback.print_exc()
    sys.stdout.flush(); sys.stderr.flush()
    os._exit(1)
app.close(wait_for_replicator=False)
