"""
WASD teleop directly controlling wheel joint velocities via USD drives.
No ROS, no articulation controller — just sets target velocities each frame.

Sim PLAYING. Focus the Viewport window so keystrokes register.
  W/S — forward/back
  A/D — turn left/right
  space or X — stop
  Q      — quit teleop

Run this once; it installs a keyboard listener + per-frame updater.
Re-running replaces the previous listener.
"""
import math
import carb
import carb.input
import omni.appwindow
import omni.usd
import omni.kit.app
from pxr import UsdPhysics

# ---------- config ----------
LEFT_JOINT   = "/mini_bot/joints/left_wheel_joint"
RIGHT_JOINT  = "/mini_bot/joints/right_wheel_joint"
WHEEL_RADIUS   = 0.035
WHEEL_SEP      = 0.14
LIN_SPEED      = 0.3       # m/s
ANG_SPEED      = 1.0       # rad/s
DAMPING        = 1e4
MAX_FORCE      = 1e6
# ----------------------------

_state = {"lin": 0.0, "ang": 0.0, "keys": set()}
_subs = {"kb": None, "upd": None}


def _set_drive(joint_path, target_vel_rad_s):
    stage = omni.usd.get_context().get_stage()
    prim = stage.GetPrimAtPath(joint_path)
    if not prim:
        return
    drive = UsdPhysics.DriveAPI.Apply(prim, "angular")
    drive.CreateTypeAttr().Set("force")
    drive.CreateDampingAttr().Set(DAMPING)
    drive.CreateStiffnessAttr().Set(0.0)
    drive.CreateMaxForceAttr().Set(MAX_FORCE)
    # USD angular drive targetVelocity is in deg/s
    drive.CreateTargetVelocityAttr().Set(target_vel_rad_s * 180.0 / math.pi)


def _update_wheels():
    lin = _state["lin"]
    ang = _state["ang"]
    # Differential drive inverse kinematics
    v_left  = (lin - ang * WHEEL_SEP / 2.0) / WHEEL_RADIUS
    v_right = (lin + ang * WHEEL_SEP / 2.0) / WHEEL_RADIUS
    _set_drive(LEFT_JOINT, v_left)
    _set_drive(RIGHT_JOINT, v_right)


def _recompute():
    keys = _state["keys"]
    lin = 0.0
    ang = 0.0
    if "W" in keys: lin += LIN_SPEED
    if "S" in keys: lin -= LIN_SPEED
    if "A" in keys: ang += ANG_SPEED
    if "D" in keys: ang -= ANG_SPEED
    _state["lin"] = lin
    _state["ang"] = ang


def _on_key(event, *_):
    # event.input is a KeyboardInput enum; event.type is PRESS/REPEAT/RELEASE
    KI = carb.input.KeyboardInput
    ET = carb.input.KeyboardEventType
    name_map = {
        KI.W: "W", KI.A: "A", KI.S: "S", KI.D: "D",
        KI.SPACE: "SPACE", KI.X: "X", KI.Q: "Q",
    }
    name = name_map.get(event.input)
    if not name:
        return True

    if event.type in (ET.KEY_PRESS, ET.KEY_REPEAT):
        if name == "Q":
            stop()
            return True
        if name in ("SPACE", "X"):
            _state["keys"].clear()
        else:
            _state["keys"].add(name)
    elif event.type == ET.KEY_RELEASE:
        _state["keys"].discard(name)

    _recompute()
    return True


def _on_update(_e):
    _update_wheels()


def stop():
    if _subs["kb"] is not None:
        input_iface = carb.input.acquire_input_interface()
        try:
            input_iface.unsubscribe_to_keyboard_events(
                omni.appwindow.get_default_app_window().get_keyboard(),
                _subs["kb"])
        except Exception:
            pass
        _subs["kb"] = None
    if _subs["upd"] is not None:
        _subs["upd"] = None  # drop subscription ref -> auto-unsubscribe
    _state["keys"].clear()
    _state["lin"] = 0.0
    _state["ang"] = 0.0
    _update_wheels()
    print("teleop stopped, wheels zeroed")


def start():
    stop()
    input_iface = carb.input.acquire_input_interface()
    keyboard = omni.appwindow.get_default_app_window().get_keyboard()
    _subs["kb"] = input_iface.subscribe_to_keyboard_events(keyboard, _on_key)
    _subs["upd"] = omni.kit.app.get_app().get_update_event_stream() \
        .create_subscription_to_pop(_on_update, name="mini_bot_teleop")
    print("WASD teleop active. Focus the Viewport window.")
    print("  W/S: forward/back   A/D: turn   SPACE/X: stop   Q: quit")


start()
