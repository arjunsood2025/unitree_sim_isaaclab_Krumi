# Copyright (c) 2025, Unitree Robotics Co., Ltd. All Rights Reserved.
# License: Apache License, Version 2.0
"""H1-2 block-pick task environment configuration.

The H1-2 robot (with Inspire hands, base-fixed) stands at a table and must
lift a red cube off the surface.  The task is designed for both:
  - Teleoperation / data collection via DDS (sim_main.py --task Isaac-PickBlock-H12-Inspire-Joint)
  - RL training via PPO (scripts/reinforcement_learning/rsl_rl/train.py)
"""
import torch
from dataclasses import MISSING

import isaaclab.envs.mdp as base_mdp
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import EventTermCfg
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.assets import ArticulationCfg
from isaaclab.utils import configclass

from . import mdp

from tasks.common_config import H12RobotPresets, CameraPresets  # isort: skip
from tasks.common_event.event_manager import SimpleEvent, SimpleEventManager
from tasks.common_scene.base_scene_pickplace_redblock import TableRedBlockSceneCfg

# ---------------------------------------------------------------------------
# Scene
# ---------------------------------------------------------------------------

@configclass
class ObjectTableSceneCfg(TableRedBlockSceneCfg):
    """Scene for the H1-2 block-pick task.

    Inherits the table + red-cube layout from TableRedBlockSceneCfg and adds
    the H1-2 robot and its cameras.
    """

    # H1-2 with Inspire hands, base-fixed (waist locked).
    # Position mirrors the G1 redblock tasks: robot faces the table.
    robot: ArticulationCfg = H12RobotPresets.h12_27dof_inspire_base_fix(
        init_pos=(-4.2, -3.7, 0.76),
        init_rot=(0.7071, 0.0, 0.0, -0.7071),
    )

    # Head / chest camera mounted on camera_link of the official H1-2 USD.
    front_camera = CameraPresets.h12_front_camera()

    # Per-wrist cameras (L_hand_base_link / R_hand_base_link in the USD).
    left_wrist_camera = CameraPresets.left_inspire_wrist_camera_h12_floating()
    right_wrist_camera = CameraPresets.right_inspire_wrist_camera_h12_floating()


# ---------------------------------------------------------------------------
# Actions
# ---------------------------------------------------------------------------

@configclass
class ActionsCfg:
    """Joint-space position control — all joints in the articulation."""

    joint_pos = mdp.JointPositionActionCfg(
        asset_name="robot",
        joint_names=[".*"],
        scale=1.0,
        use_default_offset=True,
    )


# ---------------------------------------------------------------------------
# Observations
# ---------------------------------------------------------------------------

@configclass
class ObservationsCfg:
    """Observation groups exposed to the policy."""

    @configclass
    class PolicyCfg(ObsGroup):
        """State observations used by both the RL policy and the DDS publisher."""

        # Body proprioception: leg + arm joint positions, velocities, torques.
        # Shape: [num_envs, 26*3] = [num_envs, 78]  (12 leg + 14 arm joints)
        robot_joint_state = ObsTerm(func=mdp.get_robot_boy_joint_states)

        # Inspire-hand finger positions (proximal joints of both hands).
        # Shape: [num_envs, 12]
        robot_hand_state = ObsTerm(func=mdp.get_robot_inspire_joint_states)

        # Block position relative to robot root frame.
        # Shape: [num_envs, 3]  — informative for RL; also useful during teleoperation.
        object_pos = ObsTerm(
            func=mdp.get_object_position_in_robot_frame,
            params={"object_cfg": SceneEntityCfg("object")},
        )

        # RGB camera frames (head + two wrists); written to shared memory for DDS.
        camera_image = ObsTerm(func=mdp.get_camera_image)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = False

    policy: PolicyCfg = PolicyCfg()


# ---------------------------------------------------------------------------
# Rewards
# ---------------------------------------------------------------------------

@configclass
class RewardsCfg:
    """Dense height-shaping reward for the pick-up task."""

    pick_reward = RewTerm(
        func=mdp.compute_pick_reward,
        weight=1.0,
        params={
            "object_cfg": SceneEntityCfg("object"),
            "table_surface_z": 0.84,
            "pick_target_z": 1.05,
        },
    )


# ---------------------------------------------------------------------------
# Terminations
# ---------------------------------------------------------------------------

@configclass
class TerminationsCfg:
    """End the episode when the block leaves the table workspace."""

    block_out_of_bounds = DoneTerm(func=mdp.block_left_workspace)


# ---------------------------------------------------------------------------
# Events (resets)
# ---------------------------------------------------------------------------

@configclass
class EventCfg:
    """Randomise the block's starting position on the table at each reset."""

    reset_object = EventTermCfg(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": {
                "x": [-0.1, 0.1],
                "y": [-0.05, 0.05],
            },
            "velocity_range": {},
            "asset_cfg": SceneEntityCfg("object"),
        },
    )


# ---------------------------------------------------------------------------
# Top-level environment config
# ---------------------------------------------------------------------------

@configclass
class PickBlockH12InspireEnvCfg(ManagerBasedRLEnvCfg):
    """Complete environment configuration for the H1-2 block-pick task."""

    scene: ObjectTableSceneCfg = ObjectTableSceneCfg(
        num_envs=1,
        env_spacing=2.5,
        replicate_physics=True,
    )

    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventCfg = EventCfg()
    commands = None
    curriculum = None

    def __post_init__(self):
        self.decimation = 2
        self.episode_length_s = 20.0
        self.sim.dt = 0.005
        self.sim.render_interval = self.decimation

        # Physics tuning — matches the G1 redblock task for consistency.
        self.sim.physx.bounce_threshold_velocity = 0.01
        self.sim.physx.gpu_found_lost_aggregate_pairs_capacity = 1024 * 1024 * 4
        self.sim.physx.gpu_total_aggregate_pairs_capacity = 32 * 1024
        self.sim.physx.friction_correlation_distance = 0.003
        self.sim.physx.enable_ccd = True
        self.sim.physx.gpu_constraint_solver_heavy_spring_enabled = True
        self.sim.physx.num_substeps = 2
        self.sim.physx.contact_offset = 0.015
        self.sim.physx.rest_offset = 0.001
        self.sim.physx.num_position_iterations = 12
        self.sim.physx.num_velocity_iterations = 4

        # Register DDS-driven reset commands (categories: 1=block, 2=all).
        self.event_manager = SimpleEventManager()

        self.event_manager.register("reset_object_self", SimpleEvent(
            func=lambda env: base_mdp.reset_root_state_uniform(
                env,
                torch.arange(env.num_envs, device=env.device),
                pose_range={"x": [-0.1, 0.1], "y": [-0.05, 0.05]},
                velocity_range={},
                asset_cfg=SceneEntityCfg("object"),
            )
        ))

        self.event_manager.register("reset_all_self", SimpleEvent(
            func=lambda env: base_mdp.reset_scene_to_default(
                env,
                torch.arange(env.num_envs, device=env.device),
            )
        ))
