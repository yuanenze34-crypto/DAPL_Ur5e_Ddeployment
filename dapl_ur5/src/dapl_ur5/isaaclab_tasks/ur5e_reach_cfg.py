"""Isaac Lab UR5e reach configuration used for a one-environment smoke run.

Classification: UR5_ADAPTATION_SINGLE_ENV_SMOKE / BASELINE_ONLY.
This is not the unavailable DAPL clutter curriculum or world-model trainer.
"""

import math
from pathlib import Path

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg
from isaaclab.utils import configclass

import isaaclab_tasks.manager_based.manipulation.reach.mdp as mdp
from isaaclab_tasks.manager_based.manipulation.reach.reach_env_cfg import ReachEnvCfg


PROJECT_ROOT = Path(__file__).resolve().parents[3]
UR5E_URDF = PROJECT_ROOT / "assets" / "ur5e" / "ur5e.urdf"


UR5E_CFG = ArticulationCfg(
    spawn=sim_utils.UrdfFileCfg(
        asset_path=str(UR5E_URDF),
        fix_base=True,
        merge_fixed_joints=False,
        make_instanceable=False,
        joint_drive=sim_utils.UrdfConverterCfg.JointDriveCfg(
            target_type="position",
            gains=sim_utils.UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=0.0, damping=0.0),
        ),
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False,
            max_depenetration_velocity=5.0,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=False,
            solver_position_iteration_count=8,
            solver_velocity_iteration_count=2,
        ),
        activate_contact_sensors=False,
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        joint_pos={
            "shoulder_pan_joint": 0.0,
            "shoulder_lift_joint": -1.57,
            "elbow_joint": 1.57,
            "wrist_1_joint": -1.57,
            "wrist_2_joint": -1.57,
            "wrist_3_joint": 0.0,
        },
    ),
    actuators={
        "shoulder_arm": ImplicitActuatorCfg(
            joint_names_expr=["shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint"],
            effort_limit_sim=150.0,
            velocity_limit_sim=3.14,
            stiffness=800.0,
            damping=40.0,
        ),
        "wrist": ImplicitActuatorCfg(
            joint_names_expr=["wrist_[1-3]_joint"],
            effort_limit_sim=28.0,
            velocity_limit_sim=3.14,
            stiffness=200.0,
            damping=10.0,
        ),
    },
)


@configclass
class UR5eReachEnvCfg(ReachEnvCfg):
    """Six-DoF UR5e reach task with only local procedural scene geometry."""

    def __post_init__(self):
        super().__post_init__()

        if not UR5E_URDF.is_file():
            raise FileNotFoundError(f"UR5e URDF is missing: {UR5E_URDF}")

        self.scene.num_envs = 1
        self.scene.env_spacing = 2.0
        self.scene.robot = UR5E_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")

        # Avoid remote Nucleus dependencies: use one local procedural tabletop.
        self.scene.ground = None
        self.scene.table.spawn = sim_utils.CuboidCfg(
            size=(1.2, 0.8, 0.1),
            collision_props=sim_utils.CollisionPropertiesCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.35, 0.35, 0.38)),
        )
        self.scene.table.init_state.pos = (0.45, 0.0, -0.05)
        self.scene.table.init_state.rot = (1.0, 0.0, 0.0, 0.0)

        self.events.reset_robot_joints.params["position_range"] = (0.9, 1.1)

        for reward_name in (
            "end_effector_position_tracking",
            "end_effector_position_tracking_fine_grained",
            "end_effector_orientation_tracking",
        ):
            getattr(self.rewards, reward_name).params["asset_cfg"].body_names = ["tool0"]

        self.actions.arm_action = mdp.JointPositionActionCfg(
            asset_name="robot",
            joint_names=[
                "shoulder_pan_joint",
                "shoulder_lift_joint",
                "elbow_joint",
                "wrist_1_joint",
                "wrist_2_joint",
                "wrist_3_joint",
            ],
            scale=0.25,
            use_default_offset=True,
        )

        self.commands.ee_pose.body_name = "tool0"
        self.commands.ee_pose.ranges.pos_x = (0.25, 0.60)
        self.commands.ee_pose.ranges.pos_y = (-0.25, 0.25)
        self.commands.ee_pose.ranges.pos_z = (0.10, 0.45)
        self.commands.ee_pose.ranges.roll = (0.0, 0.0)
        self.commands.ee_pose.ranges.pitch = (math.pi / 2, math.pi / 2)
        self.commands.ee_pose.ranges.yaw = (-math.pi, math.pi)

        self.observations.policy.enable_corruption = False
        self.episode_length_s = 6.0
        self.viewer.eye = (1.8, 1.8, 1.4)


__all__ = ["UR5E_CFG", "UR5E_URDF", "UR5eReachEnvCfg"]
