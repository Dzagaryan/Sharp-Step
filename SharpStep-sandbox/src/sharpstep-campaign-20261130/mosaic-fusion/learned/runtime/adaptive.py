"""Acknowledge the frozen refit first; admit the rich head only with measured slack."""
from engine import *
class Adaptive(Engine):
    def __init__(self,arm='rgb',**kwargs):
        super().__init__('rgb',**kwargs)
        model=Residual().eval();model.load_state_dict(torch.load(LEARN/'models/base_refit.pt',weights_only=True,map_location='cpu'))
        self.refits={light:Head(model,light,True).eval().to(memory_format=torch.channels_last) for light in LEVELS}
        self.born=None;self.deadline=None
    def geometry_work(self,guide,gray,dose,rich):
        if rich:return self.geometry(guide,gray,dose)
        old=self.prev[0];fwd=self.pool.submit(visual,gray,old.gray,None);back=visual(old.gray,gray,None)
        return ca.compose(old,fwd.result(),back,3),[]
    def apply_head(self,base,raw,direct,light,past,full):
        n=28 if full else 7
        packed=np.empty((H//2,W//2,n*4),'f4')
        args=[a.ctypes.data for a in past]+[None]*(3-len(past))
        LIB.pack(*ca.ptr(base,raw,direct),*args,LUT.ctypes.data,n,packed.ctypes.data)
        inp=torch.from_numpy(packed).permute(2,0,1)[None]
        net=(self.heads if full else self.refits)[light]
        out=net(inp)[0].permute(1,2,0).contiguous().numpy()
        final=np.empty_like(base);LIB.emit(*ca.ptr(base,out,final));return final
    @torch.inference_mode()
    def process(self,payload,frame,light,ms,publish,fmt='u16le'):
        if (light,ms) not in ca.SETTINGS:raise ValueError('unsupported light or shutter')
        if self.setting and self.setting!=(light,ms):raise ValueError('reset on exposure setting change')
        if self.frame is not None:
            if frame<=self.frame:raise ValueError('frame IDs must increase')
            if frame!=self.frame+1:self.reset()
        self.setting=light,ms;self.frame=frame;start=time.perf_counter_ns()
        born=start if self.born is None else self.born;deadline=start+int(1e9/30) if self.deadline is None else self.deadline
        rich=start-born<=5_000_000;raw=ca.unpack(payload,fmt,128,3968)
        guide=ca.to8(ca.mhc(ca.filter_planes(raw,light,ms)));gray=cv2.cvtColor(guide,cv2.COLOR_RGB2GRAY)
        geo=self.pool.submit(self.geometry_work,guide,gray,light*ms/8,rich) if self.prev else None
        direct=ca.to8(ca.mhc(raw));prior=self.history.update(guide,light*ms/8)
        x=torch.from_numpy(np.concatenate((direct,guide,prior),2)).permute(2,0,1)[None].to(torch.float32,memory_format=torch.channels_last)
        y=self.base(x,x[:,6:9],self.levels[light])[0];base=y.mul(255).round().clamp(0,255).byte().permute(1,2,0).contiguous().numpy()
        fallback=self.apply_head(base,raw,direct,light,[],False);publish(frame,'base',fallback)
        can_compute=rich and (geo is None or geo.done()) and time.perf_counter_ns()+10_000_000<=deadline
        pairs,past=geo.result() if geo else ([],[])
        if can_compute:publish(frame,'candidate',self.apply_head(base,raw,direct,light,past,True))
        self.prev.appendleft(Entry(direct,guide,gray,pairs))
        return dict(can_compute=int(can_compute),new_fields=int(rich))
