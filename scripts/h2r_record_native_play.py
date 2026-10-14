"""Record one native checkpoint episode for inspection, not common evaluation.

Uses the original policy wrapper and env.step. Read-only scene-update taps save
physical link poses before the native auto-reset can replace terminal state.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import traceback

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--checkpoint", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--task", default="Regrind-H2R-LeapHand-Scissors-Play-v0")
parser.add_argument("--seed", type=int, default=0)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.output.mkdir(parents=True, exist_ok=False)
app = AppLauncher(args, fast_shutdown=True).app

import gymnasium as gym
import numpy as np
import torch
from pxr import Usd, UsdGeom, UsdPhysics
from isaacsim.core.utils.stage import get_current_stage
import isaaclab_tasks
from isaaclab_tasks.utils import load_cfg_from_registry, parse_env_cfg
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
from rsl_rl.runners import OnPolicyRunner
import rsl_rl.runners.on_policy_runner as runner_module
import regrind.tasks
from regrind.modules.actor_critic import CustomActorCritic


def digest(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def export_visual_meshes(env):
    """Extract native USD visuals in each recorded physics link's local frame."""
    stage = get_current_stage()
    cache = UsdGeom.XformCache()
    arrays, records, body_names = {}, [], []
    for name, root in (("robot", "Robot"), ("object", "Object")):
        asset = env.scene[name]
        prim = stage.GetPrimAtPath(f"/World/envs/env_0/{root}")
        rigid = {p.GetName(): p for p in Usd.PrimRange(prim, Usd.TraverseInstanceProxies())
                 if p.HasAPI(UsdPhysics.RigidBodyAPI)}
        for body_name in asset.body_names:
            body_index = len(body_names)
            body_names.append(f"{name}/{body_name}")
            body = rigid[body_name]
            inverse = cache.GetLocalToWorldTransform(body).GetInverse()
            for child in Usd.PrimRange(body, Usd.TraverseInstanceProxies()):
                if not child.IsA(UsdGeom.Mesh) or child.HasAPI(UsdPhysics.CollisionAPI):
                    continue
                mesh = UsdGeom.Mesh(child)
                if mesh.ComputeVisibility() == UsdGeom.Tokens.invisible:
                    continue
                points = np.asarray(mesh.GetPointsAttr().Get(), dtype=np.float64)
                matrix = np.asarray(cache.GetLocalToWorldTransform(child) * inverse)
                vertices = (np.column_stack((points, np.ones(len(points)))) @ matrix)[:, :3]
                counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get(), dtype=int)
                indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), dtype=int)
                faces, offset = [], 0
                for count in counts:
                    polygon = indices[offset:offset+count]
                    faces.extend([polygon[0], polygon[j], polygon[j+1]] for j in range(1, count-1))
                    offset += count
                faces = np.asarray(faces, dtype=np.int32)
                if mesh.GetOrientationAttr().Get() == UsdGeom.Tokens.leftHanded:
                    faces = faces[:, ::-1]
                if not len(vertices) or not len(faces) or not np.isfinite(vertices).all():
                    raise ValueError(f"Invalid native mesh: {child.GetPath()}")
                key = f"mesh_{len(records)}"
                arrays[key+"_vertices"] = vertices.astype(np.float32)
                arrays[key+"_faces"] = faces
                color = ([45, 140, 240] if body_name == "bottom" else [255, 122, 30]) if name == "object" else [185, 190, 205]
                records.append({"key": key, "body_index": body_index, "color": color,
                                "usd_prim": str(child.GetPath())})
    covered = {record["body_index"] for record in records}
    if any(i not in covered for i, name in enumerate(body_names) if name.startswith("object/")):
        raise ValueError("Both native scissors links must have visual meshes")
    if not any(body_names[i].startswith("robot/") for i in covered):
        raise ValueError("No native robot visual meshes")
    np.savez_compressed(args.output / "meshes.npz", **arrays)
    return body_names, records


@torch.inference_mode()
def main():
    cfg = parse_env_cfg(args.task, device=args.device, num_envs=1)
    cfg.seed = args.seed
    raw = gym.make(args.task, cfg=cfg)
    env = raw.unwrapped
    agent_cfg = load_cfg_from_registry(args.task, "rsl_rl_cfg_entry_point")
    runner_module.CustomActorCritic = CustomActorCritic
    wrapped = RslRlVecEnvWrapper(raw, clip_actions=agent_cfg.clip_actions)
    try:
        runner = OnPolicyRunner(wrapped, agent_cfg.to_dict(), log_dir=None, device=args.device)
        runner.load(str(args.checkpoint))
        policy = runner.get_inference_policy(device=args.device)
        obs, _ = wrapped.reset()
        body_names, meshes = export_visual_meshes(env)
        frames, joints, times = [], [], []

        def capture(t):
            poses = torch.cat([env.scene[name].data.body_link_state_w[0, :, :7]
                               for name in ("robot", "object")]).cpu().numpy().copy()
            if not np.isfinite(poses).all():
                raise ValueError("Non-finite native physical poses")
            frames.append(poses)
            joints.append(env.scene["object"].data.joint_pos[0].cpu().numpy().copy())
            times.append(t)

        capture(0.)
        start_tick = env._sim_step_counter
        original_update = env.scene.update

        def record_update(dt):
            original_update(dt=dt)
            tick = env._sim_step_counter - start_tick
            if tick == len(frames):
                capture(tick * cfg.sim.dt)

        env.scene.update = record_update
        mapping = json.loads((Path(os.environ["H2R_REGRIND_INPUT"]) / "input.json").read_text())
        steps = round(mapping["duration_s"] / env.step_dt)
        rewards, reason = [], "source_horizon_reached"
        terminal_terms = []
        for _ in range(steps):
            action = policy(obs)
            obs, reward, done, _ = wrapped.step(action)
            rewards.append(float(reward[0]))
            if bool(done[0]):
                reason = "native_episode_terminated"
                terminal_terms = [name for name in env.termination_manager.active_terms
                                  if bool(env.termination_manager.get_term(name)[0])]
                break
        env.scene.update = original_update
        if len(frames) != len(rewards)*cfg.decimation+1:
            raise ValueError("Recording lost physical steps or included reset frames")
        np.savez_compressed(args.output / "trajectory.npz", time_s=np.asarray(times),
                            body_pose_wxyz=np.stack(frames), object_joint_pos=np.stack(joints),
                            policy_rewards=np.asarray(rewards))
        report = {"kind": "native_policy_physical_playback", "common_benchmark_result": False,
                  "task": args.task, "checkpoint": str(args.checkpoint),
                  "checkpoint_sha256": digest(args.checkpoint), "seed": args.seed,
                  "source_reference_sha256": mapping["reference_sha256"],
                  "method_module": str(Path(regrind.tasks.__file__).resolve()),
                  "recorder_sha256": digest(Path(__file__)), "gravity": list(cfg.sim.gravity),
                  "random_start": cfg.commands.motion.rsi_enabled,
                  "trajectory_augmentation": cfg.commands.motion.traj_aug_enabled,
                  "physics_dt_s": cfg.sim.dt, "policy_dt_s": env.step_dt,
                  "frames": len(frames), "duration_s": times[-1],
                  "source_duration_s": mapping["duration_s"], "end_reason": reason,
                  "terminal_terms": terminal_terms, "body_names": body_names, "meshes": meshes,
                  "object_joint_names": list(env.scene["object"].joint_names),
                  "robot_usd": cfg.scene.robot.spawn.usd_path,
                  "object_usd": cfg.scene.object.spawn.usd_path,
                  "trajectory_sha256": digest(args.output / "trajectory.npz"),
                  "meshes_sha256": digest(args.output / "meshes.npz")}
        (args.output / "recording.json").write_text(json.dumps(report, indent=2)+"\n")
        print(json.dumps({k: v for k, v in report.items() if k != "meshes"}), flush=True)
    finally:
        wrapped.close()


try:
    main()
except BaseException:
    traceback.print_exc()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(1)
app.close(wait_for_replicator=False)
