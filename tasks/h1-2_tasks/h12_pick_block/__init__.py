# Copyright (c) 2025, Unitree Robotics Co., Ltd. All Rights Reserved.
# License: Apache License, Version 2.0
import gymnasium as gym

from . import pick_block_h12_inspire_joint_env_cfg
from .agents.rsl_rl_ppo_cfg import H12PickBlockPPORunnerCfg

gym.register(
    id="Isaac-PickBlock-H12-Inspire-Joint",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": pick_block_h12_inspire_joint_env_cfg.PickBlockH12InspireEnvCfg,
        "rsl_rl_cfg_entry_point": H12PickBlockPPORunnerCfg,
    },
    disable_env_checker=True,
)
