"""Restore a full Go2 RGB8 image with the frozen RGB network and the external residual gallery."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image
import torch

from campaign_models import folder, predict
from choice_cache import ANCHOR,ROOT as CACHE
from data import read
from exemplar_data import ROOT
from exemplar_history_model import HistorySelector,decoded,extra,vector
from exemplar_model import Gallery, NTILES, SEED, MemorySelector, arrays, assemble, geometry, restored, tensors, tiles, visual
from exemplar_study import flags
from optical_fusion import OpticalFusion
from pilot_restore import PilotRestorer
from screen import configure
from selection import digest
from study_data import ARMS,IDENTITY,PREVIOUS,save_json


class ExemplarRestorer(PilotRestorer):
    def __init__(self, arm, device='cuda', gallery=None, recipe='memory'):
        configure()
        self.use_p,self.use_c,self.use_s=ARMS[arm]
        self.device=device;self.arm=arm;self.name='exemplar_memory';self.recipe=recipe
        with np.load(PREVIOUS.parent/'go2-deblur-multimodal-20261204'/'normalization.npz') as z:
            self.sm,self.sd,self.cm,self.cd=[z[k].reshape(1,10,-1) for k in ('sm','sd','cm','cd')]
        weights=folder(ANCHOR,'rgb',SEED)/'best.pt'
        if digest(weights)!=read(CACHE/'anchor.json')['sha256']:raise ValueError('Frozen RGB anchor')
        self.base=OpticalFusion(ANCHOR.split('__')[-1])
        self.base.load_state_dict(torch.load(weights,map_location='cpu',weights_only=True));self.base.to(device).eval()
        self.gallery=Gallery(ROOT/'gallery.npz') if gallery is None else gallery
        self.expanded=recipe in ('decoded','actual')
        self.selector=HistorySelector() if self.expanded else MemorySelector()
        self.selector.eval()
        dest=ROOT/'fits'/arm if recipe=='memory' else ROOT.parent/('exemplar-history' if self.expanded else 'exemplar-projection')/'fits'/recipe/arm
        self.selector.load_state_dict(torch.load(dest/'best.pt',map_location='cpu',weights_only=True))
        self.step=read(dest/'done.json')['step']
        self.lookup_gallery=self.gallery
        if self.expanded and self.step:
            from types import SimpleNamespace
            data=dict(self.gallery.data)
            with np.load(ROOT.parent/'exemplar-history/train-features.npz') as z:
                for key in ('s','c'):
                    f=data['frame'];data[key]=vector(data[key],z[key+'_actual'][f],z[key+'_decoded'][f],recipe)
            self.lookup_gallery=SimpleNamespace(data=data)

    @torch.inference_mode()
    def anchor(self,packet):
        x,xy,p,s,c=packet
        ident=torch.as_tensor(IDENTITY,device=x.device).expand_as(p)
        out=predict(ANCHOR,self.base,(x,xy,ident,torch.zeros_like(s),torch.zeros_like(c)))
        return out[0].clamp(0,1).mul(255).round().byte().permute(1,2,0).cpu().numpy()

    @torch.inference_mode()
    def apply(self,rgb,anchor,packet):
        if self.step==0:return anchor.copy()
        p,s,c=(v.cpu().numpy() for v in packet[2:])
        aa=tiles(anchor)
        v,neigh=self.gallery.lookup(visual(tiles(rgb),aa))
        query=(v,geometry(p[0,0],np.arange(NTILES)),np.zeros(NTILES,dtype=int),aa)
        histories=[]
        for prefix,original in (('s',s),('c',c)):
            code=self.gallery.history(original,prefix)
            if self.expanded:
                estimated=decoded(self.gallery,code,prefix)
                code=vector(code,extra(original,prefix),extra(estimated,prefix),self.recipe)
            histories.append(code)
        out=[]
        for start in range(0,NTILES,256):
            section=slice(start,min(start+256,NTILES))
            pack=tensors(arrays(self.lookup_gallery,query,histories,neigh,section),'cpu')
            allowed=flags(self.arm,len(pack[-1]),'native')
            if self.recipe=='memory':
                result=restored(self.selector,pack,allowed)
            else:
                from exemplar_projection import forward
                result=forward(self.selector,pack,allowed)[0]
            out.append(result.round().byte().numpy())
        return assemble(np.concatenate(out).reshape(NTILES,64,3))

    def __call__(self,rgb,rec=None,center=None):
        packet=self.prepare(rgb,rec,center)
        return self.apply(rgb,self.anchor(packet),packet)


@torch.inference_mode()
def archived_image(model,data,index):
    start=index*data.count
    result=[]
    for pos in range(start,start+data.count,256):
        section=slice(pos,min(pos+256,start+data.count))
        if model.step==0:
            output=torch.from_numpy(np.array(data.a[section]))
        else:
            pack=data.batch(section,'native')
            mask=flags(model.arm,len(pack[-1]),'native')
            if model.recipe=='memory':
                output=restored(model.selector,pack,mask)
            else:
                from exemplar_projection import forward
                output=forward(model.selector,pack,mask)[0]
        result.append(output.round().byte().numpy())
    return assemble(np.concatenate(result).reshape(NTILES,64,3))


def replay(device,recipe):
    from choice_train import Samples
    from exemplar_history import HistorySet
    from exemplar_study import QuerySet
    from shutter_visibility import rows
    val=Samples('validation');g=Gallery(ROOT/'gallery.npz')
    if recipe in ('actual','decoded'):
        archive=HistorySet('validation',g)
        archive.activate(recipe)
    else:
        archive=QuerySet('validation',g)
    indices=[0,len(val.keys)//2,len(val.keys)-1]
    result=[];profiles=[]
    for arm in ARMS:
        model=ExemplarRestorer(arm,device,g,recipe)
        module=ROOT.parent/('exemplar-history' if model.expanded else 'exemplar-projection')
        scored=ROOT/'scored' if recipe=='memory' else module/('scored' if model.expanded else 'scores')/recipe
        expected={(r['route'],int(r['frame'])):float(r['mse']) for r in rows(scored/(arm+'-native.csv'))}
        for n in indices:
            i,j=val.keys[n];route=val.data.routes[i];motion=Path(route.r['motion']);rgb=route.x[j]
            rec=model.open(motion,motion.parents[1]/'wire.json')
            args=model.prepare(rgb,rec,(j+.5)/30)
            offline,anchor,_=val.batch([(i,j,0,0)],arm,device=device)
            for x,y in zip(args,offline,strict=True):torch.testing.assert_close(x,y,rtol=0,atol=2e-5)
            cached=anchor[0].mul(255).round().byte().permute(1,2,0).cpu().numpy()
            measured=model.apply(rgb,cached,offline)
            mse=lambda y:np.square(y.astype('f8')-route.y[j]).mean()
            archived=archived_image(model,archive,n)
            stored=expected[route.r['key'],int(route.r['ids'][j])]
            np.testing.assert_allclose(mse(archived),stored,rtol=0,atol=1.e-9)
            cached_error=np.abs(measured.astype('i2')-archived)
            if cached_error.max()>1:raise ValueError((arm,j,'reconstructed versus stored inputs',cached_error.max()))
            live=model(rgb,rec,(j+.5)/30)
            real_anchor=model.anchor(args)
            difference=np.abs(live.astype('i2')-measured)
            drift=np.abs(real_anchor.astype('i2')-cached)
            if drift.max()>1:raise ValueError((arm,j,'anchor',drift.max()))
            packet_error=np.abs(live.astype('i2')-archived)
            if packet_error.max()>1:raise ValueError((arm,j,'packet versus archived image',packet_error.max()))
            result.append(dict(arm=arm,route=route.r['key'],frame=j,exact_mse_from_cached_anchor=mse(measured),packet_mse=mse(live),
                               archived_mse=stored,cached_vs_archived_channels=int(np.count_nonzero(cached_error)),
                               packet_vs_archived_channels=int(np.count_nonzero(packet_error)),packet_vs_archived_max=int(packet_error.max()),
                               maximum_anchor_difference=int(drift.max()),max_rgb_difference=int(difference.max()),
                               mean_abs_rgb_difference=float(difference.mean()),changed_channels=int(np.count_nonzero(difference))))
        times=[]
        for trial in range(10):
            start=perf_counter();model(rgb,rec,(j+.5)/30);elapsed=(perf_counter()-start)*1000
            if trial>=3:times.append(elapsed)
        profiles.append(dict(arm=arm,median_ms=float(np.median(times)),p95_ms=float(np.percentile(times,95)),
                    device=device,trials=len(times),params=sum(p.numel() for p in model.base.parameters())+sum(p.numel() for p in model.selector.parameters()),
                    gallery_file_bytes=(ROOT/'gallery.npz').stat().st_size,selected_step=model.step))
    path=ROOT/'packet-replay.json' if recipe=='memory' else module/('packet-replay-'+recipe+'.json')
    save_json(path,dict(tests=result,profile=profiles,shared_workstation=True,includes_packet_preparation=True))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--verify',action='store_true')
    p.add_argument('--recipe',choices=('memory','ordinary','distilled','decoded','actual'),default='memory')
    p.add_argument('--arm',choices=ARMS);p.add_argument('--device',choices=('cpu','cuda'),default='cuda')
    for key in ('image','motion','wire','out'):p.add_argument('--'+key,type=Path)
    p.add_argument('--center-s',type=float);a=p.parse_args()
    if a.verify:replay(a.device,a.recipe)
    else:
        if not (a.arm and a.image and a.out):p.error('Supply --arm, --image and --out')
        if a.arm!='rgb' and any(v is None for v in (a.motion,a.wire,a.center_s)):p.error('Supply --motion, --wire and --center-s')
        m=ExemplarRestorer(a.arm,a.device,recipe=a.recipe)
        image=np.asarray(Image.open(a.image).convert('RGB'))
        Image.fromarray(m(image,m.open(a.motion,a.wire),a.center_s)).save(a.out)
