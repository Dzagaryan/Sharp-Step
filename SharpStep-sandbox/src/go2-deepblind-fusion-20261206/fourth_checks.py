"""Check the direct signal paths and whole-frame inference for all fourth-series operators."""
import torch

from fourth_models import FourthAdapter, MECHANISMS
from fourth_screen import ROOT
from screen import configure, SEEDS
from selection import digest
from study_data import save_json


def main():
    configure()
    torch.manual_seed(SEEDS[0])
    x=torch.rand(2,3,32,40)
    anchor=x*.45+torch.rand_like(x)*.45+.05
    motion=torch.eye(3).repeat(2,2,9,1,1)
    motion[:,:,:,0,2]=torch.randn(2,2,9)*2
    motion[:,:,:,1,2]=torch.randn(2,2,9)
    motion.requires_grad_()
    sensors=torch.randn(2,10,50,requires_grad=True)
    commands=torch.randn(2,10,21,requires_grad=True)
    xy=torch.tensor([[0.,0.],[48.,24.]])
    packet=(x,xy,motion,sensors,commands)
    full=torch.rand(1,3,216,384)
    full_packet=(full,xy[:1],motion[:1],sensors[:1],commands[:1])
    result={}
    for name in MECHANISMS:
        net=FourthAdapter(name).eval()
        torch.testing.assert_close(net(packet,anchor),anchor,atol=0,rtol=0)
        with torch.no_grad():
            net.strength.fill_(.25)
            output=net(full_packet,full)
            if output.shape!=full.shape or not torch.isfinite(output).all():
                raise ValueError((name,'invalid whole frame'))
        y=net(packet,anchor)
        gs=torch.autograd.grad(y.square().mean(),(motion,sensors,commands))
        norms=[float(g.norm()) for g in gs]
        if not all(torch.isfinite(g).all() for g in gs) or min(norms)<=0:
            raise ValueError((name,'missing signal path',norms))
        result[name]=dict(parameters=sum(p.numel() for p in net.parameters()),grad_motion_sensors_commands=norms)
        if name=='symmetric_trace':
            yc=net((x,xy,motion.flip(2),sensors,commands),anchor)
            torch.testing.assert_close(yc,y,atol=1.e-6,rtol=0)
            result[name]['path_reversal_error']=float((y-yc).abs().max().detach())
    save_json(ROOT/'smoke.json',dict(architectures=len(result),whole_image=[216,384],correct_identity_at_start=True,
              direct_gradient_order=['sensor_predicted_path','raw_sensors','direct_commands'],results=result,
              training_design=digest(ROOT/'series-design.json')))


def optimizer_checks():
    from candidate_confirmation import subset
    from study_data import ARMS
    configure()
    torch.manual_seed(SEEDS[0])
    x=torch.rand(2,3,32,40)
    anchor=x*.55+torch.rand_like(x)*.25+.1
    sharp=torch.rand_like(x)
    maps=torch.eye(3).repeat(2,2,9,1,1)
    maps[:,:,:,0,2]=torch.rand(2,2,9)*4-2
    packet=x,torch.zeros(2,2),maps,torch.randn(2,10,50),torch.randn(2,10,21)
    records=[]
    for name in MECHANISMS:
        for arm in ARMS:
            torch.manual_seed(SEEDS[0])
            m=FourthAdapter(name)
            opt=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.0001)
            args=subset(packet,arm)
            for _ in range(2):
                out,aux=m.estimate(args,anchor)
                obj=(out-sharp).square().mean()
                if aux is not None:
                    obj=obj+.002*m.operator.supervision(aux,sharp-anchor)
                opt.zero_grad(set_to_none=True)
                (obj*100).backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(),2,error_if_nonfinite=True)
                opt.step()
            corrected=m(args,anchor)
            if not torch.isfinite(corrected).all():
                raise ValueError((name,arm,'nonfinite optimizer output'))
            change=float((corrected-anchor).abs().mean().detach())
            if change<=0:
                raise ValueError((name,arm,'unlearnable at initialization'))
            records.append(dict(name=name,arm=arm,mean_abs_update=change))
    save_json(ROOT/'optimizer-smoke.json',dict(updates_per_synthetic_arm=2,checks=len(records),results=records))


if __name__=='__main__':
    main()
    optimizer_checks()
