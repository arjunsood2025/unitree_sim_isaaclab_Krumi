# Copyright (c) 2025, Unitree Robotics Co., Ltd. All Rights Reserved.
# License: Apache License, Version 2.0
from __future__ import annotations

import torch
from typing import TYPE_CHECKING

from isaaclab.assets import RigidObject
from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def block_left_workspace(
    env: ManagerBasedRLEnv,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    min_x: float = -5.4,
    max_x: float = -2.9,
    min_y: float = -5.05,
    max_y: float = -2.8,
    min_z: float = 0.5,
) -> torch.Tensor:
    """Terminate when the block leaves the valid workspace bounding box.

    Returns a boolean tensor [num_envs] — True means the episode should end.
    """
    block: RigidObject = env.scene[object_cfg.name]
    bx = block.data.root_pos_w[:, 0]
    by = block.data.root_pos_w[:, 1]
    bz = block.data.root_pos_w[:, 2]

    in_workspace = (
        (bx > min_x) & (bx < max_x)
        & (by > min_y) & (by < max_y)
        & (bz > min_z)
    )
    return ~in_workspace


__all__ = ["block_left_workspace"]
