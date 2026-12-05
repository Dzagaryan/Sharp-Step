"""Restore the generated flat terrain in the current preview."""
import json
from pathlib import Path

import omni.usd
from pxr import Gf, UsdGeom, UsdPhysics

context = omni.usd.get_context()
ground = context.get_stage().GetPrimAtPath("/World/ground/terrain/mesh")
assert ground.IsA(UsdGeom.Mesh)
terrain = UsdGeom.Xformable(ground)
before = tuple(terrain.GetLocalTransformation().ExtractTranslation())
terrain.ClearXformOpOrder()
assert terrain.GetLocalTransformation() == Gf.Matrix4d(1)
collider = UsdPhysics.CollisionAPI(ground)
assert collider and collider.GetCollisionEnabledAttr().Get()
context.get_selection().set_selected_prim_paths([], False)
Path("/results/ground-recovery.json").write_text(json.dumps({
    "translation_before_m": before,
    "translation_after_m": tuple(terrain.GetLocalTransformation().ExtractTranslation()),
    "collision_enabled": True,
}, indent=2) + "\n")
print("Restored flat terrain and verified its collision is enabled.")
