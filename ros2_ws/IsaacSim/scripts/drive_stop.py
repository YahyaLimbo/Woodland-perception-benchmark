"""Set both wheels to zero velocity."""
from pxr import UsdPhysics
import omni.usd

for jp in ["/mini_bot/joints/left_wheel_joint",
           "/mini_bot/joints/right_wheel_joint"]:
    prim = omni.usd.get_context().get_stage().GetPrimAtPath(jp)
    if prim:
        UsdPhysics.DriveAPI.Apply(prim, "angular").CreateTargetVelocityAttr().Set(0.0)
        print(f"stopped {jp}")
