"""
Adds an RGB camera ROS2 publisher to the stage.

Creates (if missing):
  - /mini_bot/base_link/Camera  (UsdGeom.Camera)
  - /Graphs/CameraPublisher     (OmniGraph that publishes /camera/image_raw)

Run from Isaac Sim Script Editor (stage can be stopped OR playing).
"""

import omni.usd
import omni.graph.core as og
from pxr import UsdGeom, Gf, Sdf

CAMERA_PATH = "/mini_bot/base_link/Camera"
GRAPH_PATH  = "/Graphs/CameraPublisher"
TOPIC       = "camera/image_raw"
FRAME_ID    = "camera_link"
WIDTH, HEIGHT = 640, 480

stage = omni.usd.get_context().get_stage()

# 1. Create camera prim if missing
cam_prim = stage.GetPrimAtPath(CAMERA_PATH)
if not cam_prim or not cam_prim.IsValid():
    parent = stage.GetPrimAtPath("/mini_bot/base_link")
    if not parent:
        raise RuntimeError("Expected /mini_bot/base_link to exist")
    cam = UsdGeom.Camera.Define(stage, CAMERA_PATH)
    # Put camera slightly in front of / above base_link, facing +X
    xform = UsdGeom.Xformable(cam.GetPrim())
    xform.ClearXformOpOrder()
    t_op = xform.AddTranslateOp()
    t_op.Set(Gf.Vec3d(0.10, 0.0, 0.08))
    r_op = xform.AddRotateXYZOp()
    # -90 about Y then -90 about Z to orient +Z camera-forward to +X world-forward
    r_op.Set(Gf.Vec3f(-90.0, 0.0, -90.0))
    cam.CreateFocalLengthAttr(24.0)
    cam.CreateClippingRangeAttr(Gf.Vec2f(0.05, 1000.0))
    print(f"Created camera at {CAMERA_PATH}")
else:
    print(f"Camera exists at {CAMERA_PATH}")

# 2. Build/replace the Action Graph
keys = og.Controller.Keys
(graph, _, _, _) = og.Controller.edit(
    {"graph_path": GRAPH_PATH, "evaluator_name": "execution"},
    {
        keys.CREATE_NODES: [
            ("OnTick",    "omni.graph.action.OnPlaybackTick"),
            ("RunOnce",   "isaacsim.core.nodes.IsaacRunOneSimulationFrame"),
            ("CreateRP",  "isaacsim.core.nodes.IsaacCreateRenderProduct"),
            ("CamHelper", "isaacsim.ros2.bridge.ROS2CameraHelper"),
        ],
        keys.CONNECT: [
            ("OnTick.outputs:tick",         "RunOnce.inputs:execIn"),
            ("RunOnce.outputs:step",        "CreateRP.inputs:execIn"),
            ("CreateRP.outputs:execOut",    "CamHelper.inputs:execIn"),
            ("CreateRP.outputs:renderProductPath", "CamHelper.inputs:renderProductPath"),
        ],
        keys.SET_VALUES: [
            ("CreateRP.inputs:cameraPrim", [Sdf.Path(CAMERA_PATH)]),
            ("CreateRP.inputs:width",  WIDTH),
            ("CreateRP.inputs:height", HEIGHT),
            ("CamHelper.inputs:type",      "rgb"),
            ("CamHelper.inputs:topicName", TOPIC),
            ("CamHelper.inputs:frameId",   FRAME_ID),
        ],
    },
)

print(f"CameraPublisher graph at {GRAPH_PATH}")
print(f"Publishing RGB {WIDTH}x{HEIGHT} to /{TOPIC} (frame_id={FRAME_ID})")
print("Press Play in Isaac Sim — then check:  ros2 topic hz /camera/image_raw")
