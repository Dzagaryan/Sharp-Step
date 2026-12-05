import time
from world import World,scene_v2
class MaterialWorld(World):
    def __init__(self,env,d,route,arm):
        super().__init__(env,d,route,arm)
        from pxr import UsdShade
        mesh=env.scene.stage.GetPrimAtPath(scene_v2.prim_path('moving_target')+'/geometry/mesh')
        bound=UsdShade.MaterialBindingAPI(mesh).ComputeBoundMaterial()[0]
        self.shade=bound.ComputeSurfaceSource()[0].GetInput('diffuseColor')
        self.change=None
    def read_and_advance(self,t):
        super().read_and_advance(t)
        if self.change is None and t>=self.route['cue_s']-1e-10:
            from pxr import Gf
            external=self.d['materials'][self.route['kind']]
            self.shade.Set(Gf.Vec3f(*(v/255 for v in external)))
            seen=[round(float(n)*255) for n in self.shade.Get()]
            assert seen==external and abs(t-self.route['cue_s'])<1e-9
            self.change=dict(before_rgb=list(self.color),after_rgb=seen,native_s=t,host_s=time.monotonic(),property=str(self.shade.GetAttr().GetPath()))
