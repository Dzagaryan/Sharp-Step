"""Make the Go2 replay materials self-contained and validate playback samples."""

import json
from pathlib import Path

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade, UsdPhysics, UsdUtils


root = Path("/results")
stage = Usd.Stage.Open(str(root / "SharpStep-Go2-Isaac-Sim.usd"))
converted = 0
for prim in list(stage.TraverseAll()):
    if not prim.IsA(UsdShade.Material):
        continue
    material = UsdShade.Material(prim)
    mdl_output = material.GetSurfaceOutput("mdl")
    connection = mdl_output.GetConnectedSource()
    if not connection:
        continue
    shader = UsdShade.Shader(connection[0].GetPrim())
    diffuse = shader.GetInput("diffuse_color_constant").Get()
    emissive = shader.GetInput("emissive_color").Get()
    shader.GetPrim().GetAttribute("info:implementationSource").Set("id")
    shader.CreateIdAttr("UsdPreviewSurface").Set("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(diffuse)
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(.42)
    if emissive is not None:
        shader.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(emissive)
    shader.CreateOutput("surface", Sdf.ValueTypeNames.Token)
    if not material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface"):
        raise RuntimeError(f"Material connection failed for {prim.GetPath()}")
    prim.RemoveProperty("outputs:mdl:surface")
    for prop in ("info:mdl:sourceAsset", "info:mdl:sourceAsset:subIdentifier"):
        shader.GetPrim().RemoveProperty(prop)
    converted += 1
assert converted == 33

# Give the default editor perspective an initial view of the Go2.
layer = stage.GetRootLayer()
data = layer.customLayerData
follow = stage.GetPrimAtPath("/World/FollowCamera")
first_camera = UsdGeom.XformCache(Usd.TimeCode(0)).GetLocalToWorldTransform(follow).ExtractTranslation()
base = stage.GetPrimAtPath("/World/Go2/base")
first_base = UsdGeom.XformCache(Usd.TimeCode(0)).GetLocalToWorldTransform(base).ExtractTranslation()
data["cameraSettings"] = {
    "Perspective": {"position": first_camera, "target": Gf.Vec3d(first_base[0], first_base[1], .24)},
}
layer.customLayerData = data
output = root / "SharpStep-Go2-precision-replay.usd"
assert layer.Export(str(output))

reopened = Usd.Stage.Open(str(output))
layers, assets, unresolved = UsdUtils.ComputeAllDependencies(str(output))
assert len(layers) == 1 and not assets and not unresolved, (assets, unresolved)
assert len([layer for layer in reopened.GetUsedLayers() if not layer.anonymous]) == 1
assert reopened.GetDefaultPrim().GetPath() == Sdf.Path("/World")
assert (reopened.GetStartTimeCode(), reopened.GetEndTimeCode(), reopened.GetTimeCodesPerSecond()) == (0, 500, 50)
meta = json.loads((root / "data" / "metadata.json").read_text())
rows = [json.loads(line) for line in (root / "data" / "walk.jsonl").read_text().splitlines()]
assert len(rows) == 501
body_paths = {
    prim.GetName(): prim.GetPath() for prim in reopened.Traverse()
    if prim.HasAPI(UsdPhysics.RigidBodyAPI)
}
assert len(body_paths) == 19
for path in body_paths.values():
    prim = reopened.GetPrimAtPath(path)
    assert not UsdPhysics.RigidBodyAPI(prim).GetRigidBodyEnabledAttr().Get()
    for op in UsdGeom.Xformable(prim).GetOrderedXformOps():
        assert op.GetNumTimeSamples() == len(rows)
camera_mount = Gf.Vec3d(*meta["camera_position_in_parent_m"])
for frame, row in enumerate(rows):
    cache = UsdGeom.XformCache(Usd.TimeCode(frame))
    world_from_base = cache.GetLocalToWorldTransform(reopened.GetPrimAtPath(body_paths["base"]))
    np.testing.assert_allclose(np.array(world_from_base.Transform(camera_mount)), row["camera_pose_world"]["position_m"], atol=2e-6, rtol=0)
    for name, expected_z in zip(meta["foot_contact_normal_force_body_names"], row["foot_link_height_m"], strict=True):
        foot = cache.GetLocalToWorldTransform(reopened.GetPrimAtPath(body_paths[name]))
        np.testing.assert_allclose(foot.ExtractTranslation()[2], expected_z, atol=1e-7, rtol=0)
meshes = [
    prim for prim in Usd.PrimRange(reopened.GetDefaultPrim(), Usd.TraverseInstanceProxies())
    if prim.IsA(UsdGeom.Mesh) and UsdGeom.Imageable(prim).ComputeVisibility() != UsdGeom.Tokens.invisible
]
assert len(meshes) == 18
print(f"Verified {output.name}: {len(body_paths)} links, {len(rows)} frames at 50 FPS, {len(meshes)} visible meshes, no external files.")
