"""Record the actual authored collision surface, in the same world coordinates as the camera."""
from pathlib import Path
from unittest.mock import patch
import numpy as np


def mesh_arrays(points, faces, counts, world_from_local, meters_per_unit):
    points=np.asarray(points,dtype=np.float64)
    faces=np.asarray(faces,dtype=np.int32).reshape(-1,3)
    counts=np.asarray(counts)
    transform=np.asarray(world_from_local,dtype=np.float64)
    if points.ndim!=2 or points.shape[1]!=3 or not (len(faces)==len(counts) and np.all(counts==3)):
        raise ValueError("Expected an authored triangular collision mesh")
    if faces.min()<0 or faces.max()>=len(points) or not np.isfinite(points).all() or meters_per_unit<=0:
        raise ValueError("Invalid metric mesh")
    # USD Gf matrices multiply homogeneous row vectors; affine translation is in the last row.
    world=np.column_stack((points,np.ones(len(points))))@transform
    np.testing.assert_allclose(world[:,3],1.,rtol=0,atol=1.e-10)
    world=world[:,:3]*meters_per_unit
    if not np.isfinite(world).all():raise ValueError("Nonfinite world points")
    return dict(vertices_world_m=world.astype("f4"),triangles=faces,world_from_local=transform,meters_per_unit=np.asarray(meters_per_unit))


def read_authored(stage,prim_path):
    from pxr import Usd,UsdGeom,UsdPhysics
    prim=stage.GetPrimAtPath(prim_path)
    if not prim.IsValid() or not prim.HasAPI(UsdPhysics.CollisionAPI):raise ValueError(prim_path)
    mesh=UsdGeom.Mesh(prim)
    unit=UsdGeom.GetStageMetersPerUnit(stage)
    transform=UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    arrays=mesh_arrays(mesh.GetPointsAttr().Get(),mesh.GetFaceVertexIndicesAttr().Get(),
                       mesh.GetFaceVertexCountsAttr().Get(),transform,unit)
    arrays["prim_path"]=np.asarray(prim_path)
    return arrays


def capture(key, output, recorder):
    import motions_isaac
    original=motions_isaac.collect
    snapshots=[]
    def collect(args,rec):
        from isaaclab.terrains import TerrainImporter
        from isaacsim.core.utils.stage import get_current_stage
        install=TerrainImporter.import_mesh
        def observe(importer,name,mesh):
            result=install(importer,name,mesh)
            if name=="terrain":
                snapshot=read_authored(get_current_stage(),f"{importer.cfg.prim_path}/{name}/mesh")
                if len(snapshot["triangles"])!=len(mesh.faces):raise ValueError("Authored mesh topology differs")
                snapshots.append(snapshot)
            return result
        with patch.object(TerrainImporter,"import_mesh",observe):
            return original(args,rec)
    with patch.object(motions_isaac,"collect",collect):
        recorder(key,output)
    if len(snapshots)!=1:raise ValueError(("Unexpected terrain captures",len(snapshots)))
    # The original recorder creates physics/ itself at the end of native capture.
    dest=Path(output)/"physics/terrain-surface.npz"
    temp=dest.with_suffix(".partial.npz")
    np.savez_compressed(temp,**snapshots[0])
    temp.replace(dest)


def smoke():
    from pxr import Gf,Usd,UsdGeom,UsdPhysics
    stage=Usd.Stage.CreateInMemory()
    UsdGeom.SetStageMetersPerUnit(stage,.1)
    parent=UsdGeom.Xform.Define(stage,"/Terrain");parent.AddTranslateOp().Set((5.,10.,20.))
    parent.AddRotateZOp().Set(90.)
    geo=UsdGeom.Mesh.Define(stage,"/Terrain/mesh")
    geo.CreatePointsAttr([(0.,0.,0.),(1.,0.,0.),(0.,2.,.5)])
    geo.CreateFaceVertexIndicesAttr([0,1,2]);geo.CreateFaceVertexCountsAttr([3])
    UsdPhysics.CollisionAPI.Apply(geo.GetPrim())
    values=read_authored(stage,"/Terrain/mesh")
    np.testing.assert_allclose(values["vertices_world_m"],[[.5,1.,2.],[.5,1.1,2.],[.3,1.,2.05]],rtol=0,atol=1.e-6)
    np.testing.assert_array_equal(values["triangles"],[[0,1,2]])
    print("Authored USD collider, translation, rotation, units, topology verified")

if __name__=="__main__":smoke()
