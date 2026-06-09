# Copyright (c) 2025, Unitree Robotics Co., Ltd. All Rights Reserved.
# License: Apache License, Version 2.0
from __future__ import annotations

import torch
from typing import TYPE_CHECKING

from isaaclab.assets import RigidObject
from isaaclab.managers import SceneEntityCfg

from tasks.common_observations.h12_27dof_state import get_robot_boy_joint_states
from tasks.common_observations.inspire_state import get_robot_inspire_joint_states
from tasks.common_observations.camera_state import get_camera_image

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def get_object_position_in_robot_frame(
    env: ManagerBasedRLEnv,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
) -> torch.Tensor:
    """Returns block position (x, y, z) expressed relative to the robot root frame.

    Shape: [num_envs, 3]
    """
    block: RigidObject = env.scene[object_cfg.name]
    robot_base_pos = env.scene["robot"].data.root_pos_w  # [B, 3]
    block_pos = block.data.root_pos_w  # [B, 3]
    return block_pos - robot_base_pos  # [B, 3]


__all__ = [
    "get_robot_boy_joint_states",
    "get_robot_inspire_joint_states",
    "get_camera_image",
    "get_object_position_in_robot_frame",
]
