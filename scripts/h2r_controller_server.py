"""Persistent local REGRIND controller; physics state arrives from the evaluator."""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
import socket
import subprocess
import time
import traceback

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", default="Regrind-LeapHand-Scissors-Play-v0")
parser.add_argument("--checkpoint", required=True)
parser.add_argument("--socket", type=Path, required=True)
parser.add_argument("--demo")
parser.add_argument("--reference")
parser.add_argument("--episode-length-s", type=float)
parser.add_argument("--seed", type=int, default=0, help="Seed including startup observation calibration")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
if args.socket.exists():
    raise FileExistsError(f"Refusing to replace existing socket/path: {args.socket}")
app = AppLauncher(args, fast_shutdown=True).app

import gymnasium as gym
import isaaclab_tasks
from isaaclab_tasks.utils import load_cfg_from_registry, parse_env_cfg
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
from rsl_rl.runners import OnPolicyRunner
import rsl_rl.runners.on_policy_runner as runner_module
import regrind.tasks
from regrind.modules.actor_critic import CustomActorCritic
from regrind.deployment.h2r import ExternalStateController


def main():
    cfg = parse_env_cfg(args.task, device=args.device, num_envs=1)
    cfg.seed = args.seed
    cfg.commands.motion.traj_aug_enabled = False
    cfg.commands.motion.rsi_enabled = False
    cfg.commands.motion.debug_vis = False
    if args.demo:
        cfg.commands.motion.demo_path = args.demo
    if args.reference:
        cfg.commands.motion.retargeted_traj_path = args.reference
    if args.episode_length_s is not None:
        cfg.episode_length_s = args.episode_length_s
    env = gym.make(args.task, cfg=cfg)
    agent_cfg = load_cfg_from_registry(args.task, "rsl_rl_cfg_entry_point")
    runner_module.CustomActorCritic = CustomActorCritic
    wrapped = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    runner = OnPolicyRunner(wrapped, agent_cfg.to_dict(), log_dir=None, device=args.device)
    runner.load(args.checkpoint)
    controller = ExternalStateController(env.unwrapped, runner.get_inference_policy(device=args.device),
                                         agent_cfg.clip_actions)
    def digest(path):
        with open(path, "rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest()
    identity = {"checkpoint_sha256": digest(args.checkpoint),
                "task_reference_sha256": getattr(cfg, "h2r_reference_sha256", None),
                "demo_sha256": digest(cfg.commands.motion.demo_path),
                "reference_sha256": digest(cfg.commands.motion.retargeted_traj_path),
                "method_revision": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                "method_worktree_dirty": bool(subprocess.check_output(["git", "status", "--porcelain"], text=True))}
    bound = False
    try:
        args.socket.parent.mkdir(parents=True, exist_ok=True)
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as server:
            server.bind(str(args.socket))
            bound = True
            args.socket.chmod(0o600)
            server.listen(1)
            print(f"Controller ready: {args.socket}", flush=True)
            connection, _ = server.accept()
            with connection, connection.makefile("rwb") as stream:
                while line := stream.readline(1024 * 1024 + 1):
                    if len(line) > 1024 * 1024:
                        raise ValueError("Controller request exceeds 1 MiB")
                    request = json.loads(line)
                    op = request["op"]
                    start = time.perf_counter()
                    if op == "describe":
                        response = {**identity, "protocol": "h2r-state-control-v2", "physics_dt": controller.physics_dt,
                                    "policy_decimation": controller.decimation, "startup_seed": args.seed,
                                    "reference_policy_frames": int(controller.command.motion.demo_lengths[0]),
                                    "reference_duration_s": (int(controller.command.motion.demo_lengths[0])-1)
                                                            * controller.physics_dt * controller.decimation,
                                    "joint_names": {name: list(env.unwrapped.scene[name].joint_names)
                                                    for name in ("robot", "object")}}
                    elif op == "reset":
                        controller.reset(request["state"], request.get("seed", args.seed))
                        response = {"reset": "method_internal_state"}
                    elif op == "control":
                        response = controller.control(request["state"], request["tick"], request["time_s"])
                    elif op == "close":
                        stream.write(b'{"closed": true}\n')
                        stream.flush()
                        break
                    else:
                        raise ValueError(f"Unsupported operation: {op}")
                    response["compute_s"] = time.perf_counter() - start
                    stream.write((json.dumps(response, allow_nan=False) + "\n").encode())
                    stream.flush()
    finally:
        if bound:
            args.socket.unlink(missing_ok=True)
        wrapped.close()


try:
    main()
except BaseException:
    traceback.print_exc()
    sys.stdout.flush(); sys.stderr.flush()
    os._exit(1)  # Preserve failure status instead of Isaac fast shutdown's exit 0.
app.close(wait_for_replicator=False)
