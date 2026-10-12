"""External-state deployment using REGRIND's original observation/action managers.

The IsaacLab environment is a private state/feature mirror. This class never
steps it while controlling an external world and never requests external reset.
Only the floating LeapHand + articulated object path is currently exercised.
"""
from __future__ import annotations

import math

import torch
from isaaclab.utils.math import quat_apply


def capture_state(env) -> dict:
    """Diagnostic helper: serialize physical state, not a policy observation."""
    result = {}
    for name in ("robot", "object"):
        asset = env.scene[name]
        result[name] = {
            "joint_names": list(asset.joint_names),
            # IsaacLab root_state_w: root LINK pose and root COM world velocity.
            "root_link_pose_com_velocity": asset.data.root_state_w[0].tolist(),
            "root_com_local_m": asset.data.body_com_pos_b[0, 0].tolist(),
            "joint_pos": asset.data.joint_pos[0].tolist(),
            "joint_vel": asset.data.joint_vel[0].tolist(),
        }
    return result


class ExternalStateController:
    def __init__(self, env, policy, clip_actions=None):
        if env.num_envs != 1:
            raise ValueError("External deployment currently requires one mirror environment")
        self.env = env
        self.policy = policy
        self.clip_actions = clip_actions
        self.physics_dt = float(env.cfg.sim.dt)
        self.decimation = int(env.cfg.decimation)
        self.command = env.command_manager.get_term("motion")
        if self.command.cfg.traj_aug_enabled or self.command.cfg.rsi_enabled:
            raise ValueError("External deployment needs fixed reference phase and no trajectory augmentation")
        self.root_term = env.action_manager.get_term("root_pose")
        self.finger_term = env.action_manager.get_term("joint_pos")
        self.tick = None
        self.last_action = None
        self.last_observation = None
        self.external_com = {}

    def _tensor(self, values, length):
        value = torch.as_tensor(values, dtype=torch.float32, device=self.env.device)
        if value.shape != (length,) or not torch.isfinite(value).all():
            raise ValueError(f"Expected {length} finite scalars, got {tuple(value.shape)}")
        return value.unsqueeze(0)

    def write_state(self, state):
        # Validate the complete packet before touching the private mirror.
        parsed = {}
        for name in ("robot", "object"):
            asset = self.env.scene[name]
            packet = state[name]
            if packet["joint_names"] != list(asset.joint_names):
                raise ValueError(f"{name} joint names/order do not match the method model")
            root = self._tensor(packet["root_link_pose_com_velocity"], 13)
            com = self._tensor(packet["root_com_local_m"], 3)
            if abs(float(root[0, 3:7].norm()) - 1) > 1e-4:
                raise ValueError(f"{name} quaternion must be normalized wxyz")
            # Preserve the physical link twist at the private model's COM.
            offset = quat_apply(root[:, 3:7], asset.data.body_com_pos_b[:, 0]-com)
            root[:, 7:10] += torch.cross(root[:, 10:13], offset, dim=-1)
            self.external_com[name] = com
            parsed[name] = (root, self._tensor(packet["joint_pos"], asset.num_joints),
                            self._tensor(packet["joint_vel"], asset.num_joints))
        for name, (root, pos, vel) in parsed.items():
            asset = self.env.scene[name]
            asset.write_root_state_to_sim(root)
            asset.write_joint_state_to_sim(pos, vel)
        self.env.scene.update(self.physics_dt)

    @torch.inference_mode()
    def reset(self, initial_state, seed=0):
        self.env.reset(seed=seed)
        self.write_state(initial_state)
        self.command.time_steps.zero_()
        self.env.action_manager.reset()
        self.env.observation_manager.reset()
        if getattr(self.env, "obs_delay_buffers", None) is not None:
            for buffer in self.env.obs_delay_buffers.values():
                buffer.reset()
        self.last_action = None
        self.last_observation = None
        self.tick = 0

    def read_controls(self):
        robot = self.env.scene["robot"]
        body_id = self.root_term._wrench_body_ids[0]
        if not robot._use_global_wrench_frame:
            raise RuntimeError("Expected REGRIND's world-frame root wrench")
        if body_id != 0:
            raise ValueError("Deployment only supports a wrench on the root body")
        force = robot._external_force_b[0, body_id]
        offset = quat_apply(robot.data.root_quat_w, robot.data.body_com_pos_b[:, 0]-self.external_com["robot"])[0]
        torque = robot._external_torque_b[0, body_id] + torch.cross(offset, force, dim=-1)
        ids = self.finger_term._joint_ids
        return {
            "joint_names": list(self.finger_term._joint_names),
            "position_targets_rad": robot.data.joint_pos_target[0, ids].tolist(),
            "root_force_world_n": force.tolist(),
            "root_torque_world_nm": torque.tolist(),
            "wrench_application_point": "root_body_com",
        }

    @torch.inference_mode()
    def control(self, state, tick: int, time_s: float):
        if self.tick is None or tick != self.tick:
            raise ValueError(f"Expected tick {self.tick}, got {tick}; reset before use")
        if not math.isfinite(time_s) or abs(time_s - tick * self.physics_dt) > 1e-9:
            raise ValueError("External clock must match the declared physical control period")
        self.write_state(state)
        update_policy = tick % self.decimation == 0
        if update_policy:
            phase = tick // self.decimation
            if phase >= int(self.command.motion.demo_lengths[0]):
                raise ValueError("Method reference ended before the external task")
            self.command.time_steps[:] = phase
            obs = self.env.observation_manager.compute_group("policy", update_history=True)
            action = self.policy({"policy": obs})
            if self.clip_actions is not None:
                action = action.clamp(-self.clip_actions, self.clip_actions)
            if not torch.isfinite(action).all():
                raise ValueError("Non-finite policy action")
            self.env.action_manager.process_action(action)
            self.last_observation = obs.clone()
            self.last_action = action.clone()
        # Original method PD is recomputed at every physical tick, using the
        # external world's latest pose/velocity; fingers retain original decoding.
        self.env.action_manager.apply_action()
        controls = self.read_controls()
        controls.update(tick=tick, time_s=time_s, policy_updated=update_policy)
        self.tick += 1
        return controls
