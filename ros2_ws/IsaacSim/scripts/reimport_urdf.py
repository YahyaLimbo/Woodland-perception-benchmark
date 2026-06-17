"""
Remove the broken articulation and re-import the URDF cleanly.
Sim STOPPED. Keeps the world (trees, rocks, terrain) intact.
"""
import omni.usd
import omni.kit.commands
from isaacsim.asset.importer.urdf import _urdf

URDF_PATH = "/media/yahya/SEAGATE/N1140313_FYP_files/ros2_ws/gazebo/urdf/mini_bot.urdf"
IMPORT_PATH = "/root"   # parent prim; robot will be imported as /root/mini_bot
ROBOT_PATH = "/root/mini_bot"


def main():
    stage = omni.usd.get_context().get_stage()

    # 1. Remove the old broken robot
    if stage.GetPrimAtPath(ROBOT_PATH):
        stage.RemovePrim(ROBOT_PATH)
        print(f"Removed old {ROBOT_PATH}")

    # Remove any stray lowercase duplicate physics scene
    if stage.GetPrimAtPath("/physicsScene"):
        stage.RemovePrim("/physicsScene")
        print("Removed duplicate /physicsScene")

    # 2. Configure URDF importer
    status, import_config = omni.kit.commands.execute(
        "URDFCreateImportConfig")
    import_config.merge_fixed_joints = True
    import_config.convex_decomp = False
    import_config.fix_base = False                   # mobile robot
    import_config.make_default_prim = False
    import_config.self_collision = False
    import_config.create_physics_scene = False       # already exists
    import_config.import_inertia_tensor = True
    import_config.default_drive_type = _urdf.UrdfJointTargetType.JOINT_DRIVE_VELOCITY
    import_config.default_drive_strength = 0.0       # stiffness 0 for velocity drive
    import_config.default_position_drive_damping = 1e4
    import_config.distance_scale = 1.0

    # 3. Run import
    status, prim_path = omni.kit.commands.execute(
        "URDFParseAndImportFile",
        urdf_path=URDF_PATH,
        import_config=import_config,
        dest_path="",                                 # import into current stage
    )
    print(f"Imported to: {prim_path}")

    # 4. If it landed somewhere other than /root/mini_bot, move it
    if prim_path != ROBOT_PATH and stage.GetPrimAtPath(prim_path):
        omni.kit.commands.execute(
            "MovePrim", path_from=prim_path, path_to=ROBOT_PATH)
        print(f"Moved {prim_path} -> {ROBOT_PATH}")

    # 5. Set a sensible spawn pose
    from pxr import UsdGeom, Gf
    robot_prim = stage.GetPrimAtPath(ROBOT_PATH)
    if robot_prim:
        xform = UsdGeom.Xformable(robot_prim)
        xform.ClearXformOpOrder()
        xform.AddTranslateOp().Set(Gf.Vec3d(2.0, 2.0, 0.5))
        print(f"Positioned {ROBOT_PATH} at (2, 2, 0.5)")

    print("\nDONE. Now:")
    print("  1. Save the stage")
    print("  2. Press Play")
    print("  3. Re-run diag_articulation_runtime.py")


main()
