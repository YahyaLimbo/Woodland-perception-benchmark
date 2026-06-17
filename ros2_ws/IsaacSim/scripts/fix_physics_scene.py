"""
Clean up duplicate PhysicsScenes and set proper gravity. Sim STOPPED.
"""
from pxr import UsdPhysics, Gf
import omni.usd


def main():
    stage = omni.usd.get_context().get_stage()

    # Remove the lowercase duplicate if present
    dup = stage.GetPrimAtPath("/physicsScene")
    if dup and dup.IsValid():
        stage.RemovePrim("/physicsScene")
        print("Removed duplicate /physicsScene")

    # Ensure /PhysicsScene exists and has valid gravity
    scene_prim = stage.GetPrimAtPath("/PhysicsScene")
    if not (scene_prim and scene_prim.IsValid()):
        scene = UsdPhysics.Scene.Define(stage, "/PhysicsScene")
        print("Created /PhysicsScene")
    else:
        scene = UsdPhysics.Scene(scene_prim)

    scene.CreateGravityDirectionAttr().Set(Gf.Vec3f(0.0, 0.0, -1.0))
    scene.CreateGravityMagnitudeAttr().Set(9.81)
    print("Set gravity: dir=(0,0,-1), magnitude=9.81")

    # Verify
    print("\nFinal PhysicsScenes:")
    for prim in stage.Traverse():
        if prim.IsA(UsdPhysics.Scene):
            s = UsdPhysics.Scene(prim)
            print(f"  {prim.GetPath()}: dir={s.GetGravityDirectionAttr().Get()}, "
                  f"mag={s.GetGravityMagnitudeAttr().Get()}")


main()
