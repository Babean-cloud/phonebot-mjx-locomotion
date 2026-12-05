"""Model and control conventions shared by training and both MuJoCo viewers."""

from pathlib import Path


STAND_MODEL = Path(__file__).resolve().parents[1] / "mjcf" / "phonebot_stand.xml"
CONTROL_DT = 0.02
ACTION_SCALE = 0.15  # rad, maximum displacement from the CAD standing pose
MIN_PELVIS_HEIGHT = 0.22
MIN_UPRIGHT = 0.82
PUSH_DURATION_TICKS = 5  # 0.10 s


def joint_state_indices(model):
    if model.nu != 13:
        raise ValueError("Expected 13 position actuators")
    joint_ids = model.actuator_trnid[:, 0]
    return model.jnt_qposadr[joint_ids], model.jnt_dofadr[joint_ids]


def standing_observation(data, root, position_ids, velocity_ids, home_targets, concatenate):
    # MuJoCo stores each rotation as 9 numbers. MJX stores it as a 3-by-3 array.
    gravity_in_body = -data.xmat[root].reshape(3, 3)[2]
    return concatenate((
        gravity_in_body,
        data.qvel[3:6],
        data.qpos[position_ids] - home_targets,
        data.qvel[velocity_ids],
    ))
