"""
Runtime articulation check. Press PLAY first, then run this in Script Editor.
Determines whether PhysX has registered the articulation.
"""
import omni.physics.tensors as pt

ROBOT_PATH = "/mini_bot"


def main():
    try:
        sim_view = pt.create_simulation_view("warp")
        art = sim_view.create_articulation_view(ROBOT_PATH)
        print(f"OK — DOF count: {art.count}")
        print(f"Joint names: {art.dof_names}")
        print(f"Link names: {art.link_names}")
    except Exception as e:
        print(f"FAILED: {type(e).__name__}: {e}")


main()
