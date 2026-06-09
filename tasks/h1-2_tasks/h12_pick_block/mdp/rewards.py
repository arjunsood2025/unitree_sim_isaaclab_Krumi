# Copyright (c) 2025, Unitree Robotics Co., Ltd. All Rights Reserved.
# License: Apache License, Version 2.0
from __future__ import annotations

import torch
from typing import TYPE_CHECKING

from isaaclab.assets import RigidObject
from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

_rewards_dds = None
_dds_initialized = False


def _get_rewards_dds_instance():
    global _rewards_dds, _dds_initialized
    if not _dds_initialized or _rewards_dds is None:
        try:
            from dds.dds_master import dds_manager
            _rewards_dds = dds_manager.get_object("rewards")
        except Exception:
            _rewards_dds = None
        _dds_initialized = True
    return _rewards_dds


def compute_pick_reward(
    env: ManagerBasedRLEnv,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    # Workspace bounds — block outside these is considered fallen.
    workspace_min_x: float = -5.4,
    workspace_max_x: float = -2.9,
    workspace_min_y: float = -5.05,
    workspace_max_y: float = -2.8,
    workspace_min_z: float = 0.5,
    # Height thresholds.
    table_surface_z: float = 0.84,   # block resting height on the table
    pick_target_z: float = 1.05,     # height that counts as "picked up"
) -> torch.Tensor:
    """Dense pick-up reward for the H1-2 block-pick task.

    Reward structure:
      -1.0  — block has left the valid workspace (fell off table / out of bounds)
       0..1 — smooth shaping from table surface height to pick_target_z
      +1.0  — block is at or above pick_target_z (success)
    """
    interval = getattr(env, "_pick_reward_interval", 1) or 1
    counter = getattr(env, "_pick_reward_counter", 0)
    last = getattr(env, "_pick_reward_last", None)
    if interval > 1 and last is not None and counter % interval != 0:
        env._pick_reward_counter = counter + 1
        return last

    block: RigidObject = env.scene[object_cfg.name]
    bx = block.data.root_pos_w[:, 0]
    by = block.data.root_pos_w[:, 1]
    bz = block.data.root_pos_w[:, 2]

    in_workspace = (
        (bx > workspace_min_x) & (bx < workspace_max_x)
        & (by > workspace_min_y) & (by < workspace_max_y)
        & (bz > workspace_min_z)
    )

    # Normalised height progress: 0 when sitting on table, 1 when fully lifted.
    height_range = pick_target_z - table_surface_z
    height_progress = (bz - table_surface_z).clamp(0.0, height_range) / height_range

    reward = torch.where(in_workspace, height_progress, torch.full_like(height_progress, -1.0))

    # Success bonus: cap at 1.0 once the block clears the target height.
    success = in_workspace & (bz >= pick_target_z)
    reward = torch.where(success, torch.ones_like(reward), reward)

    env._pick_reward_last = reward
    env._pick_reward_counter = counter + 1

    rewards_dds = _get_rewards_dds_instance()
    if rewards_dds is not None:
        rewards_dds.write_rewards_data(reward)

    return reward


__all__ = ["compute_pick_reward"]
