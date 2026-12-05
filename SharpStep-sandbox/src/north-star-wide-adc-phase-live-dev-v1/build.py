from pathlib import Path
R=Path(__file__).resolve().parent
parent=R.parent/'north-star-wide-adc-servo-integration-dev-v1'
def edit(s,a,b,count=1):
    assert s.count(a)==count,(a,s.count(a))
    return s.replace(a,b)
s=(parent/'camera.py').read_text()
s=edit(s,'now=time.monotonic',"""sys.path.insert(0,str(RUNS/'north-star-wide-material-freshness-dev-v1'))
from event_override import detect_event,EventOverride
from material import MaterialWorld
now=time.monotonic""")
s=edit(s,'ROOT/\'moving.so\'',"RUNS/'north-star-wide-adc-servo-integration-dev-v1/moving.so'")
s=edit(s,"self.d,self.route,self.arm,self.out=d,route,arm,out","""self.d,self.route,self.arm,self.out=d,route,arm,out
        self.phase=d['phases_s'][arm[-1]];self.override=EventOverride();self.pre_roll=None""")
s=edit(s,"arm=='C8'","arm.startswith('C')",3)
s=edit(s,"if self.arm=='LS':","if self.arm.startswith('L'):")
s=edit(s,"self.arm!='LS'","not self.arm.startswith('L')")
s=edit(s,"self.prepare(0,-.005)","self.prepare(0,float(np.floor((.5/30+self.phase-.020)*200+1e-8)/200))")
s=edit(s,"c=(i+.5)/30","c=(i+.5)/30+self.phase")
s=edit(s,"np.floor(((i+.5)/30-.020)","np.floor(((i+.5)/30+self.phase-.020)")
s=edit(s,'view.atlas,view.atlas,material','view.atlas,self.changed_atlas,material')
s=edit(s,'start=now();a[\'futures\']',"""if self.world.change is not None:
            material|=(ts>=self.world.change['native_s']-1e-12).astype('u1')
        start=now();a['futures']""")
s=edit(s,'self.world=World(','self.world=MaterialWorld(')
s=edit(s,'self.half=np.array','self.changed_atlas=self.view.atlas;self.half=np.array')
s=edit(s,'self.poses.append((t,pos,q))',"""self.poses.append((t,pos,q))
        if t<0:self.pre_roll=(t,pos.copy(),q.copy())
        if self.world.change is not None and self.changed_atlas is self.view.atlas:
            self.changed_atlas=self.view.atlas.copy();self.changed_atlas[2]=self.world.change['after_rgb']""")
s=edit(s,'while self.published in self.jobs and self.jobs[self.published].done():',"""while (self.published in self.jobs and self.jobs[self.published].done()
               and t>=(self.published+.5)/30-1e-10 and call>=self.epoch+(self.published+.5)/30):""")
s=edit(s,'self.pending[k]=(dict(tick=k,',"""base_yaw=yaw;signal=detect_event(copied) if copied is not None else None
        yaw,signal_active=self.override.step(k,i,signal,base_yaw)
        self.pending[k]=(dict(signal_sign=signal,signal_active=signal_active,base_yaw=base_yaw,tick=k,""")
s=edit(s,'self.world.finish(self.out);v=',"""self.world.finish(self.out)
        write(self.out/'material-witness.json',self.world.change)
        pt,pp,pq=self.pre_roll
        np.savez(self.out/'pre-roll.npz',time_s=[pt],camera_position_m=pp[None],camera_orientation_wxyz=pq[None])
        v=""")
s=edit(s,"centers_s=[a['c'] for a in self.P]","centers_s=[a['c'] for a in self.P],common_centers_s=(np.arange(72)+.5)/30")
(R/'camera.py').write_text(s)
s=(parent/'native.py').read_text()
s=edit(s,'def main(route_id,arm,cohort):','def main(route_id,kind,arm,cohort):')
s=edit(s,'[route_id,arm]','[route_id,kind,arm]')
s=edit(s,";out=ROOT/cohort/f'{route_id}-{arm}'",";route=dict(route,kind=kind);out=ROOT/cohort/f'{route_id}-{kind}-{arm}'")
s=edit(s,'from motions_isaac import collect','from phased_collector import collect')
(R/'native.py').write_text(s)
s=(R.parents[1]/'control_gs/motions_isaac.py').read_text()
s=edit(s,'if tick < warm:\n            return','if tick < warm - 1:\n            return')
s=edit(s,'samples.append(torch.cat(values, dim=-1)[0])','if tick >= warm:\n            samples.append(torch.cat(values, dim=-1)[0])')
s=edit(s,'if hasattr(vision, "telemetry"):','if tick >= warm and hasattr(vision, "telemetry"):')
(R/'phased_collector.py').write_text(s)
s=(parent/'launch.py').read_text()
s=edit(s,"for rid,arm in D[stage]:","for rid,kind,arm in D[stage]:")
s=edit(s,"f'{rid}-{arm}'","f'{rid}-{kind}-{arm}'")
s=edit(s,"'native.py',rid,arm,cohort","'native.py',rid,kind,arm,cohort")
(R/'launch.py').write_text(s)
