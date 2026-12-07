"""Learn to use a frame-specific optical residual, including a same-budget spatial-misalignment control."""
import numpy as np
import torch

from campaign_models import folder
from choice_cache import ANCHOR,ROOT as BANK,SEED
from choice_cohorts import mapping
from choice_train import Samples,avg,BATCH,SIDE
from convergence_validation import compare,PAIRS
from detail_study import measure,MODES
from frame_adaptation import FrameAdaptation,PROGRAMS,COUNT,BLOCK,update,shift_tiles
from latent_study import baseline
from screen import atomic_torch,configure
from selection import digest
from shutter_visibility import rows
from study_data import HERE,ARMS,write_rows,save_json
from data import read

ROOT=HERE/'frame-adaptation'
CHECKS=(400,900,1600)


def smoke():
    torch.manual_seed(SEED)
    m=FrameAdaptation(PROGRAMS[0])
    img=torch.rand(2,3,BLOCK,BLOCK*2)
    fields=torch.randn(2,COUNT*3,BLOCK,BLOCK*2)*.05
    expected=torch.tensor([.25,-.6,.8])[None,:,None,None].expand(2,-1,1,2)
    change=(fields.reshape(2,COUNT,3,BLOCK,BLOCK*2)*expected.repeat_interleave(BLOCK,2).repeat_interleave(BLOCK,3)[:,:,None]).sum(1)
    recovered=update(img+change,img,fields,torch.zeros_like(expected),torch.full((2,1,1,2),1.e-10))
    torch.testing.assert_close(recovered,expected,rtol=0,atol=2.e-5)
    torch.testing.assert_close(shift_tiles(shift_tiles(img)),img,rtol=0,atol=0)
    pose=torch.eye(3).repeat(2,2,9,1,1)
    pose[:,:,0,0,2]=3
    s=torch.randn(2,10,50,requires_grad=True)
    c=torch.randn(2,10,21,requires_grad=True)
    packet=(img,torch.zeros(2,2),pose,s,c)
    torch.testing.assert_close(m(packet,img),img,rtol=0,atol=0)
    with torch.no_grad():
        m.parameters_map[-1].weight.normal_(std=.03)
    z=m(packet,img)
    z.square().mean().backward()
    if not torch.isfinite(z).all() or min(s.grad.norm(),c.grad.norm())<=0:
        raise ValueError('Missing working direct path from commands or measurements')
    return dict(synthetic_coefficient_error=float((recovered-expected).abs().max()),zero_matches_rgb=True,
                sensor_gradient=float(s.grad.norm()),command_gradient=float(c.grad.norm()))


def fit(train,val,mode,arm):
    dest=ROOT/'fits'/f'{mode}-{arm}-{SEED}'
    if (dest/'done.json').exists():
        return
    dest.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(SEED)
    m=FrameAdaptation(mode).cuda()
    opt=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.0001)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,CHECKS[-1],eta_min=1.e-5)
    draws=np.random.default_rng(SEED)
    masks=np.random.default_rng(SEED+40)
    resume=dest/'resume.pt'
    if resume.is_file():
        record=torch.load(resume,weights_only=False,map_location='cuda')
        m.load_state_dict(record['net'])
        opt.load_state_dict(record['optim'])
        sched.load_state_dict(record['schedule'])
        draws.bit_generator.state=record['draws']
        masks.bit_generator.state=record['masks']
        start,best,curve=record['step'],record['best'],record['curve']
    else:
        start=0
        rec=measure(val,baseline,m.eval(),arm,1)
        best=(avg(rec),0)
        np.testing.assert_allclose(best[0],avg(rows(BANK/'cache/historical/frames.csv')),rtol=0,atol=1.e-8)
        curve=[dict(step=0,val_mse=best[0])]
        atomic_torch(dest/'best.pt',m.state_dict())
        write_rows(dest/'validation.csv',rec)
    for step in range(start+1,CHECKS[-1]+1):
        packet,anchor,target=train.batch(train.sample(draws),arm,SIDE,dropout=masks.random((BATCH,3))>=.05)
        pred=m.train()(packet,anchor)
        opt.zero_grad(set_to_none=True)
        (100*(target-pred).square().mean()).backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(),2,error_if_nonfinite=True)
        opt.step()
        sched.step()
        if step in CHECKS:
            rec=measure(val,baseline,m.eval(),arm,1)
            score=avg(rec)
            curve.append(dict(step=step,val_mse=score))
            write_rows(dest/f'step-{step}.csv',rec)
            if score<best[0]:
                best=(score,step)
                atomic_torch(dest/'best.pt',m.state_dict())
                write_rows(dest/'validation.csv',rec)
            print(mode,arm,step,score,flush=True)
        if step%200==0:
            atomic_torch(resume,dict(net=m.state_dict(),optim=opt.state_dict(),schedule=sched.state_dict(),
                draws=draws.bit_generator.state,masks=masks.bit_generator.state,step=step,best=best,curve=curve))
    count=sum(p.numel() for p in m.parameters())
    base=read(folder(ANCHOR,'rgb',SEED)/'done.json')['parameters']
    save_json(dest/'done.json',dict(architecture=mode,arm=arm,seed=SEED,steps=CHECKS[-1],best=best[0],
              best_step=best[1],parameters=base+count,trainable_parameters=count,history=curve))
    resume.unlink(missing_ok=True)


def evaluate(data,mode,arm):
    dest=ROOT/'scores'/mode/(arm+'.csv')
    if dest.exists():
        return
    m=FrameAdaptation(mode).cuda().eval()
    m.load_state_dict(torch.load(ROOT/'fits'/f'{mode}-{arm}-{SEED}'/'best.pt',weights_only=True))
    rec=measure(data,baseline,m,arm,1,MODES if arm=='full' else ('native',))
    for r in measure(data,baseline,lambda p,a:m.restore(p,a,False),arm,1):
        rec.append(dict(r,condition='without_fit'))
    write_rows(dest,rec)


def summarize():
    gains=[]
    sources={}
    for mode in PROGRAMS:
        for arm in ARMS:
            file=ROOT/'scores'/mode/(arm+'.csv')
            if not file.exists():
                continue
            rec=rows(file)
            for tag in {r['condition'] for r in rec}:
                sources[mode,arm,tag]=mapping([r for r in rec if r['condition']==tag],'mse')
    def add(b,a):
        if b in sources and a in sources:
            gains.append(dict(before_model=b[0],after_model=a[0],before=b[1],after=a[1],
                              before_condition=b[2],after_condition=a[2],**compare(sources[b],sources[a])))
    for mode in PROGRAMS:
        for b,a in (*PAIRS,('path','path_sensors')):
            add((mode,b,'native'),(mode,a,'native'))
        for arm in ARMS:
            add((mode,arm,'without_fit'),(mode,arm,'native'))
        for tag in MODES[1:]:
            add((mode,'full',tag),(mode,'full','native'))
    for arm in ARMS:
        add((PROGRAMS[1],arm,'native'),(PROGRAMS[0],arm,'native'))
    if gains:
        write_rows(ROOT/'validation-gains.csv',gains)


def main():
    configure()
    files=(HERE/'frame_adaptation.py',HERE/'frame_adaptation_study.py',HERE/'exposure_operator.py',
           ROOT/'protocol.txt',HERE/'context-selection/bounds/validation/gains.csv',BANK/'anchor.json')
    lock={str(p.relative_to(HERE)):digest(p) for p in files}
    old=ROOT/'training-design.json'
    if old.exists() and read(old)!=lock:
        raise ValueError('Frame adaptation protocol changed')
    save_json(old,lock)
    save_json(ROOT/'synthetic.json',smoke())
    train,val,data=(Samples(s) for s in ('train','historical','validation'))
    for mode in PROGRAMS:
        for arm in ARMS:
            fit(train,val,mode,arm)
            evaluate(data,mode,arm)
            summarize()
        from luminance_groups import run
        run(ROOT,mode,ROOT/'events'/(mode+'.csv'))
        from followup_jobs import publish
        publish()


if __name__=='__main__':
    main()
