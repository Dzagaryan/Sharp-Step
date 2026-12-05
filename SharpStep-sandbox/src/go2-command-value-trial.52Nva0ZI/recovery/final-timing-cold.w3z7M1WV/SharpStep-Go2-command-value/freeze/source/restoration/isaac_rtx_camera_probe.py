"""Test offscreen RGB and metric depth from the installed Isaac renderer."""

import argparse
from pathlib import Path
import sys
import traceback

from isaacsim import SimulationApp


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--experience", default="/isaac-sim/apps/isaacsim.exp.base.python.kit")
    args = parser.parse_args()
    if args.experience.startswith("/workspace/isaaclab/apps/"):
        sys.argv.extend(("--ext-folder", "/workspace/isaaclab/apps"))
    app = SimulationApp({"headless": True, "renderer": "RayTracedLighting", "anti_aliasing": 0,
                         "sync_loads": True, "width": 384, "height": 216},
                        experience=args.experience)
    try:
        run(args.output)
    except Exception:
        traceback.print_exc()
        raise
    finally:
        app.close()


def run(output):
    import json

    import numpy as np
    import omni.kit.app
    import omni.timeline
    import omni.usd
    from pxr import Gf, UsdGeom, UsdLux

    extensions = omni.kit.app.get_app().get_extension_manager()
    if not extensions.is_extension_enabled("omni.replicator.core"):
        extensions.set_extension_enabled_immediate("omni.replicator.core", True)
    import omni.replicator.core as rep

    rep.orchestrator.set_capture_on_play(False)
    width, height, focal_px = 384, 216, 276
    context = omni.usd.get_context()
    if context.get_stage() is None:
        context.new_stage()
    stage = context.get_stage()
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    camera = UsdGeom.Camera.Define(stage, "/World/Camera")
    camera.CreateClippingRangeAttr(Gf.Vec2f(.01, 100))
    camera.CreateFocalLengthAttr(25.)
    camera.CreateHorizontalApertureAttr(25. * width / focal_px)
    camera.CreateVerticalApertureAttr(25. * height / focal_px)
    translation = camera.AddTranslateOp()

    def cube(name, center, size, color):
        geom = UsdGeom.Cube.Define(stage, f"/World/{name}")
        geom.CreateSizeAttr(1.)
        geom.AddTranslateOp().Set(Gf.Vec3d(*center))
        geom.AddScaleOp().Set(Gf.Vec3d(*size))
        geom.CreateDisplayColorAttr([Gf.Vec3f(*color)])

    # USD cameras look down -Z. The face of this panel is at z=-0.80 m.
    cube("ReferencePanel", (0, 0, -.85), (.8, .5, .1), (.28, .34, .48))
    for row in range(4):
        for col in range(7):
            shade = .1 if (row + col) % 2 else .7
            cube(f"Tile{row}_{col}", ((col - 3) * .08, (row - 1.5) * .08, -.798),
                 (.066, .066, .002), (shade, shade, shade))
    cube("Background", (0, 0, -1.8), (8, 8, .1), (.28, .2, .15))
    light = UsdLux.DomeLight.Define(stage, "/World/Dome")
    light.CreateIntensityAttr(580.)

    product = rep.create.render_product(camera.GetPath(), (width, height))
    rgb = rep.AnnotatorRegistry.get_annotator("rgb")
    distance = rep.AnnotatorRegistry.get_annotator("distance_to_image_plane")
    for annotator in (rgb, distance):
        annotator.attach(product)
    timeline = omni.timeline.get_timeline_interface()
    timeline.play()
    for _ in range(5):
        omni.kit.app.get_app().update()
    captures, ranges = [], []
    for z in (0., -.15):
        translation.Set(Gf.Vec3d(0, 0, z))
        for _ in range(6):
            rep.orchestrator.step(rt_subframes=4, pause_timeline=False)
            image_data, depth_data = rgb.get_data(), distance.get_data()
            if isinstance(depth_data, dict):
                depth_data = depth_data["data"]
            if np.size(image_data) and np.size(depth_data):
                break
        print("Render products", np.shape(image_data), np.shape(depth_data), flush=True)
        image = np.asarray(image_data)[..., :3].copy()
        depth = np.asarray(depth_data).reshape(height, width).copy()
        if image.shape != (height, width, 3) or image.dtype != np.uint8:
            raise ValueError(f"Unexpected RGB product {image.shape} {image.dtype}")
        if image.std() < 2:
            raise ValueError("The RTX image has no measurable texture")
        captures.append(image)
        ranges.append(depth)
    timeline.stop()
    center = tuple(float(depth[height // 2, width // 2]) for depth in ranges)
    np.testing.assert_allclose(center, (.80, .65), atol=.015, rtol=0)
    output.mkdir()
    np.savez_compressed(output / "camera-probe.npz", rgb=np.stack(captures), depth=np.stack(ranges))
    result = {"scope": "Offscreen RTX image/depth calibration. Two hand-positioned camera poses on an independent USD stage.",
              "width": width, "height": height, "focal_px": focal_px,
              "expected_center_depth_m": [.8, .65], "observed_center_depth_m": center}
    (output / "camera-probe.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result, flush=True)


if __name__ == "__main__":
    main()
