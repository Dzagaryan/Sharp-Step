"""Export the recorded Go2 poses to a self-contained Isaac Sim USD replay."""

from pathlib import Path

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdUtils


def export_replay(path: Path, asset: Path, body_names: list[str], poses: np.ndarray, dt: float) -> None:
    stage = Usd.Stage.CreateInMemory()
    stage.SetStartTimeCode(0)
    stage.SetEndTimeCode(len(poses) - 1)
    stage.SetTimeCodesPerSecond(round(1 / dt))
    stage.SetFramesPerSecond(round(1 / dt))
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    world = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(world.GetPrim())
    model = UsdGeom.Xform.Define(stage, "/World/Go2")
    if not model.GetPrim().GetReferences().AddReference(str(asset), "/go2_description"):
        raise ValueError("Failed to reference the Go2 asset")

    ground = UsdGeom.Mesh.Define(stage, "/World/Ground")
    ground.CreatePointsAttr([(-15, -15, 0), (15, -15, 0), (15, 15, 0), (-15, 15, 0)])
    ground.CreateFaceVertexCountsAttr([4])
    ground.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    ground.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    ground.CreateDisplayColorAttr([(0.55, 0.55, 0.55)])
    ground.CreateDoubleSidedAttr(True)

    UsdLux.DomeLight.Define(stage, "/World/WalkingLight").CreateIntensityAttr(500.0)
    UsdGeom.Scope.Define(stage, "/World/DistanceMarkers")
    for index, x in enumerate(range(-1, 13)):
        marker = UsdGeom.Cube.Define(stage, f"/World/DistanceMarkers/Mark{index}")
        marker.CreateSizeAttr(1.0)
        marker.AddTranslateOp().Set(Gf.Vec3d(x, -0.75, 0.008))
        marker.AddScaleOp().Set(Gf.Vec3f(0.055, 0.30, 0.012))
        marker.CreateDisplayColorAttr([(0.16, 0.27, 0.40)])

    body_paths = {prim.GetName(): prim.GetPath() for prim in Usd.PrimRange(model.GetPrim()) if prim.HasAPI(UsdPhysics.RigidBodyAPI)}
    if set(body_paths) != set(body_names):
        raise ValueError(f"USD rigid-body names differ from the recorder: {sorted(set(body_paths) ^ set(body_names))}")

    # A flat layer embeds the referenced meshes and materials.
    layer = stage.Flatten()
    stage = Usd.Stage.Open(layer)
    for prim in stage.Traverse():
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            UsdPhysics.RigidBodyAPI(prim).CreateRigidBodyEnabledAttr(False).Set(False)
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            UsdPhysics.CollisionAPI(prim).CreateCollisionEnabledAttr(False).Set(False)
        if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
            prim.RemoveAPI(UsdPhysics.ArticulationRootAPI)
        if prim.IsA(UsdPhysics.Joint):
            UsdPhysics.Joint(prim).CreateJointEnabledAttr(False).Set(False)

    for index, name in enumerate(body_names):
        body = UsdGeom.Xformable(stage.GetPrimAtPath(body_paths[name]))
        body.ClearXformOpOrder()
        body.SetResetXformStack(True)
        position = body.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble, "walk")
        orientation = body.AddOrientOp(UsdGeom.XformOp.PrecisionDouble, "walk")
        for step, pose in enumerate(poses[:, index]):
            px, py, pz, qx, qy, qz, qw = map(float, pose)
            translation = Gf.Vec3d(px, py, pz)
            rotation = Gf.Quatd(qw, Gf.Vec3d(qx, qy, qz)).GetNormalized()
            if step == 0:
                position.Set(translation)
                orientation.Set(rotation)
            position.Set(translation, step)
            orientation.Set(rotation, step)

    camera = UsdGeom.Camera.Define(stage, "/World/FollowCamera")
    camera.CreateFocalLengthAttr(24.0)
    camera.CreateClippingRangeAttr(Gf.Vec2f(0.035, 200))
    view = camera.AddTransformOp()
    base_index = body_names.index("base")
    for step, pose in enumerate(poses[:, base_index]):
        px, py = map(float, pose[:2])
        eye = Gf.Vec3d(px - 1.3, py - 1.65, .86)
        target = Gf.Vec3d(px, py, .24)
        transform = Gf.Matrix4d().SetLookAt(eye, target, Gf.Vec3d(0, 0, 1)).GetInverse()
        if step == 0:
            view.Set(transform)
        view.Set(transform, step)

    if not stage.GetRootLayer().Export(str(path)):
        raise OSError(f"Could not export {path}")
    reopened = Usd.Stage.Open(str(path))
    assert reopened.GetDefaultPrim().GetPath() == Sdf.Path("/World")
    assert reopened.GetStartTimeCode() == 0 and reopened.GetEndTimeCode() == len(poses) - 1
    assert reopened.GetTimeCodesPerSecond() == round(1 / dt)
    assert len([layer for layer in reopened.GetUsedLayers() if not layer.anonymous]) == 1
    layers, assets, unresolved = UsdUtils.ComputeAllDependencies(str(path))
    if assets or unresolved or len(layers) != 1:
        raise RuntimeError(f"External USD dependencies: assets={assets}, unresolved={unresolved}")

    # Confirm that the baked body transforms reproduce the recorded robot states.
    for index, name in enumerate(body_names):
        prim = reopened.GetPrimAtPath(body_paths[name])
        assert not UsdPhysics.RigidBodyAPI(prim).GetRigidBodyEnabledAttr().Get()
        for step in (0, len(poses) // 2, len(poses) - 1):
            matrix = UsdGeom.XformCache(Usd.TimeCode(step)).GetLocalToWorldTransform(prim)
            np.testing.assert_allclose(np.array(matrix.ExtractTranslation()), poses[step, index, :3], atol=1e-7, rtol=0)
    visible_meshes = sum(
        prim.IsA(UsdGeom.Mesh) and UsdGeom.Imageable(prim).ComputeVisibility() != UsdGeom.Tokens.invisible
        for prim in Usd.PrimRange(reopened.GetDefaultPrim(), Usd.TraverseInstanceProxies())
    )
    if visible_meshes < 20:
        raise RuntimeError(f"Go2 visual meshes did not resolve: {visible_meshes}")
    print(f"USD replay verified with {visible_meshes} visible meshes, {len(body_names)} animated links and {len(poses)} time samples.", flush=True)
