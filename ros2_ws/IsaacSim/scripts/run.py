"""
Convenience runner. Paste this one line into Isaac Sim Script Editor:

    exec(open("/media/yahya/SEAGATE/N1140313_FYP_files/ros2_ws/IsaacSim/scripts/run.py").read())

Then edit SCRIPT below to pick which diagnostic/fix to run, or call run(name).
"""
import os

SCRIPTS_DIR = "/media/yahya/SEAGATE/N1140313_FYP_files/ros2_ws/IsaacSim/scripts"

# Change this to pick which script runs, or call run("name") explicitly
SCRIPT = "drive_wasd"


def run(name):
    path = os.path.join(SCRIPTS_DIR, name + ".py")
    print(f"--- Running {path} ---")
    with open(path) as f:
        exec(f.read(), {"__name__": "__main__"})


run(SCRIPT)
