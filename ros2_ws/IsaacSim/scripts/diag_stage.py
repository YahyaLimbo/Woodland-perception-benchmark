"""
Stage-level diagnostics: ArticulationRoots, RigidBodies, PhysicsScenes, Joints.
Run inside Isaac Sim Script Editor (sim stopped or playing).
"""
from pxr import UsdPhysics
import omni.usd

ROBOT_PATH = "/mini_bot"


def main():
    stage = omni.usd.get_context().get_stage()
    if not stage:
        print("No stage loaded"); return

    # Articulation roots
    roots = [p.GetPath().pathString for p in stage.Traverse()
             if p.HasAPI(UsdPhysics.ArticulationRootAPI)]
    print(f"ArticulationRoot count: {len(roots)}")
    for r in roots:
        print(f"  {r}")

    # Rigid bodies
    rbs = [p.GetPath().pathString for p in stage.Traverse()
           if p.HasAPI(UsdPhysics.RigidBodyAPI)]
    print(f"\nRigidBody count: {len(rbs)}")
    for b in rbs:
        prim = stage.GetPrimAtPath(b)
        rb = UsdPhysics.RigidBodyAPI(prim)
        enabled = rb.GetRigidBodyEnabledAttr().Get() if rb.GetRigidBodyEnabledAttr() else "?"
        kinematic = rb.GetKinematicEnabledAttr().Get() if rb.GetKinematicEnabledAttr() else "?"
        mass_api = UsdPhysics.MassAPI(prim)
        mass = mass_api.GetMassAttr().Get() if mass_api.GetMassAttr() else None
        print(f"  {b}: enabled={enabled}, kinematic={kinematic}, mass={mass}")

    # Physics scenes
    print("\nPhysicsScenes:")
    scenes = []
    for prim in stage.Traverse():
        if prim.IsA(UsdPhysics.Scene):
            s = UsdPhysics.Scene(prim)
            g = s.GetGravityDirectionAttr().Get() if s.GetGravityDirectionAttr() else None
            m = s.GetGravityMagnitudeAttr().Get() if s.GetGravityMagnitudeAttr() else None
            scenes.append(prim.GetPath().pathString)
            print(f"  {prim.GetPath()}: gravity_dir={g}, magnitude={m}")
    if len(scenes) == 0:
        print("  (none — PhysX won't initialize)")
    elif len(scenes) > 1:
        print(f"  WARNING: {len(scenes)} scenes — PhysX may conflict")

    # Joints
    print("\nJoints:")
    for prim in stage.Traverse():
        if prim.IsA(UsdPhysics.Joint):
            j = UsdPhysics.Joint(prim)
            b0 = [str(t) for t in j.GetBody0Rel().GetTargets()]
            b1 = [str(t) for t in j.GetBody1Rel().GetTargets()]
            print(f"  {prim.GetPath()} ({prim.GetTypeName()}): b0={b0}, b1={b1}")


main()
