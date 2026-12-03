# S1 arm model

From the Orin's SDK, `/home/astribot/Documents/astribot_sdk_aarch64/astribot_config/robot_config/astribot_s1/model/`:
the whole-body URDF (chain geometry) and the left arm's URDF (joint limits). With them, `astribot/robot_side/arm_kinematics.py`
runs on the 5090 exactly as the robot side plans, e.g. to check grasps offline:

    from pathlib import Path
    import arm_kinematics as ak   # astribot/robot_side on sys.path
    M = Path("astribot/robot_model")
    kin = ak.ArmKinematics("left", urdf=M / "astribot_whole_body.urdf", limits_urdf=M / "astribot_arm_left.urdf")
    world_t_torso = ak.torso_endpoint(pretask_torso_joints, urdf=M / "astribot_whole_body.urdf")

This reproduces, for example, the robot's own refusals of grasps.
