"""
Proof-of-life: directly set wheel joint drive velocities via USD.
Sim PLAYING. Should spin both wheels forward for a few seconds.
"""
from pxr import UsdPhysics
import omni.usd

LEFT_JOINT  = "/mini_bot/joints/left_wheel_joint"
RIGHT_JOINT = "/mini_bot/joints/right_wheel_joint"

WHEEL_SPEED_RAD_S = 10.0   # about 0.35 m/s with r=0.035


def set_drive(joint_path, target_vel_rad_s):
    stage = omni.usd.get_context().get_stage()
    prim = stage.GetPrimAtPath(joint_path)
    if not prim:
        print(f"NOT FOUND: {joint_path}")
        return
    # Angular drive: target velocity in deg/s (USD convention)
    target_deg_s = target_vel_rad_s * 57.29578
    drive = UsdPhysics.DriveAPI.Apply(prim, "angular")
    drive.CreateTypeAttr().Set("force")
    drive.CreateTargetVelocityAttr().Set(target_deg_s)
    drive.CreateDampingAttr().Set(1e4)
    drive.CreateStiffnessAttr().Set(0.0)
    drive.CreateMaxForceAttr().Set(1e6)
    print(f"  {joint_path}: target_velocity={target_deg_s:.1f} deg/s")


def main():
    print("Setting wheel drive velocities...")
    set_drive(LEFT_JOINT, WHEEL_SPEED_RAD_S)
    set_drive(RIGHT_JOINT, WHEEL_SPEED_RAD_S)
    print("DONE. If sim is Playing, wheels should spin forward now.")
    print("Run drive_stop.py to stop, or re-run with negative speed to reverse.")


main()
