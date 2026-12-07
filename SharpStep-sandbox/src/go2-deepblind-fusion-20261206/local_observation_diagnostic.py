"""Intervene only on the exposure used by the frozen coefficient estimator."""
import torch
import torch.nn.functional as F

from choice_cache import SEED
from choice_cohorts import mapping
from choice_train import Samples
from convergence_validation import compare
from data import read
from frame_adaptation import BLOCK, COUNT, SCALE, FrameAdaptation, update
from frame_adaptation_study import ROOT as PRIOR
from local_shutter import COARSE_FRACTION, FINE, Optics, Transport, expand, fine_update
from local_shutter_study import ROOT, ORIGINAL
from screen import configure
from selection import digest
from shutter_visibility import rows
from study_data import HERE, save_json, write_rows

DEST = ROOT/'observation'
MODES = (ORIGINAL, 'local_independent', 'local_transport')


@torch.inference_mode()
def measure(data, arm, m):
    refs = {}
    for mode in MODES:
        f = (PRIOR/'scores' if mode==ORIGINAL else ROOT/'transfer') / mode / (arm+'.csv')
        refs[mode] = {(r['route'],int(r['frame'])):float(r['mse']) for r in rows(f) if r['condition']=='native'}
    out = []
    for off in range(0,len(data.keys),3):
        keys = data.keys[off:off+3]
        packet, anchor, target = data.batch([(*key,0,0) for key in keys],arm)
        meta = data.metadata(keys)
        context = m.features(packet,anchor)
        state = context.mixed()
        b,_,h,w = anchor.shape
        fields = .18*m.image_fields(state).tanh()
        params = F.avg_pool2d(m.parameters_map(state),BLOCK//SCALE)
        prior,gains,scales,trust,reg = torch.split(params,[COUNT,COUNT,2,1,1],dim=1)
        prior, gains = prior.tanh(), gains.tanh()
        optics = Optics(packet,context,scales,trust)
        transport = Transport(fields,optics)
        blurred = optics.apply(torch.cat((anchor,fields),dim=1))
        blurred_anchor, blurred_fields = blurred[:,:3], blurred[:,3:]
        matched = optics.apply(target)
        penalty = .0001+.0018*reg.sigmoid()
        truth = target.mul(255).round()
        time_factor = BLOCK//FINE
        small_prior = expand(prior,time_factor)
        small_gain = expand(gains,time_factor)
        small_reg = expand(penalty,time_factor)
        groups = [(mode,[dict(r) for r in meta]) for mode in MODES]
        for tag, obs in [('real',packet[0]),('matched',matched),('anchor_observation',blurred_anchor)]:
            residual = obs-blurred_anchor
            coarse = update(obs,blurred_anchor,blurred_fields,prior,penalty)
            simple = fine_update(residual,blurred_fields,small_prior,small_reg)-small_prior
            center = expand(prior+COARSE_FRACTION*coarse,time_factor)
            coupled = transport.solve(residual,center,small_reg)-small_prior
            for (mode,record), n, change in zip(groups,(BLOCK,FINE,FINE),(coarse,simple,coupled),strict=True):
                base = prior if n==BLOCK else small_prior
                gate = gains if n==BLOCK else small_gain
                for unit in ([False,True] if tag!='anchor_observation' else [False]):
                    coeff = base+(1 if unit else gate)*2*(change/2).tanh()
                    image = (anchor+(transport.fields*expand(coeff,n)[:,:,None]).sum(1)).clamp(0,1)
                    err = (image.mul(255).round()-truth).double().square().mean((1,2,3))
                    name = tag+'_unit' if unit else tag
                    for r, e in zip(record,err.tolist(),strict=True):
                        if name=='real' and abs(e-refs[mode][r['route'],r['frame']])>1.e-8:
                            raise ValueError((mode,arm,r,e,refs[mode][r['route'],r['frame']]))
                        r[name] = e
        for mode,record in groups:
            for r,sharp,base in zip(record,((matched-packet[0])*255).double().square().mean((1,2,3)).tolist(),
                                   ((blurred_anchor-packet[0])*255).double().square().mean((1,2,3)).tolist(),strict=True):
                out.append(dict(mode=mode, **r, exposure_mse_sharp=sharp, exposure_mse_anchor=base))
    return out


def main():
    configure()
    import time
    transfer=ROOT/'transfer/gains.csv'
    expected={(mode,arm) for mode in ('local_independent','local_coarse_prior','local_transport') for arm in ('rgb','full')}
    while not transfer.exists() or {(r['after_model'],r['arm']) for r in rows(transfer)}!=expected:
        time.sleep(5)
    files=[HERE/'local_observation_diagnostic.py',ROOT/'observation-protocol.txt',ROOT/'design.json',
           transfer]
    lock={str(p.relative_to(HERE)):digest(p) for p in files}
    existing=DEST/'design.json'
    if existing.exists() and read(existing)!=lock:
        raise ValueError('Observation design changed')
    save_json(existing,lock)
    data=Samples('validation')
    comparisons=[]
    for arm in ('rgb','full'):
        weights=PRIOR/'fits'/f'{ORIGINAL}-{arm}-{SEED}'/'best.pt'
        f=DEST/(arm+'-frames.csv')
        if not f.exists():
            m=FrameAdaptation(ORIGINAL).cuda().eval()
            m.load_state_dict(torch.load(weights,weights_only=True))
            write_rows(f,measure(data,arm,m))
        results=rows(f)
        for mode in MODES:
            records=[r for r in results if r['mode']==mode]
            for a,b in [('anchor_observation','real'),('real','matched'),('real','real_unit'),
                        ('matched','matched_unit'),('real_unit','matched_unit')]:
                comparisons.append(dict(arm=arm,mode=mode,before=a,after=b,**compare(mapping(records,a),mapping(records,b))))
        write_rows(DEST/'gains.csv',comparisons)
        print(arm,'verified',flush=True)
    from followup_jobs import publish
    publish()


if __name__=='__main__':
    main()

