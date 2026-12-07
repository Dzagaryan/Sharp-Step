"""Cross-check the restoration bound on real tiles with a separate float64 constrained optimizer."""
import numpy as np
from scipy.optimize import minimize
import torch

from exemplar_model import Gallery,NTILES
from exemplar_projection import ROOT,MEMORY,candidates,project
from exemplar_study import QuerySet
from screen import configure
from study_data import save_json,write_rows


def main():
    configure();gallery=Gallery(MEMORY/'gallery.npz');data=QuerySet('validation',gallery)
    first={}
    for i,r in enumerate(data.meta):first.setdefault(r['route'],i)
    if len(first)!=12:raise ValueError('Missing validation route')
    checks=[]
    for route,f in sorted(first.items()):
        for tile in (0,NTILES//2+24,NTILES-1):
            idx=f*NTILES+tile
            raw=np.asarray(data.a[idx],dtype='f8');target=np.asarray(data.target[idx],dtype='f8')
            residual=gallery.data['residual'][data.neighbors[idx]]
            vertex=np.vstack((raw,np.clip(raw+residual,0,255)))
            weights,hard,achieved,lower=project(torch.tensor(vertex[None],dtype=torch.float32),torch.tensor(target[None],dtype=torch.float32))
            delta=vertex-raw;y=target-raw
            gram=delta@delta.T/len(y);signal=delta@y/len(y)
            scale=max(1.,np.max(np.diag(gram)))
            cost=lambda w:float((w@gram@w-2*w@signal)/scale)
            grad=lambda w:2*(gram@w-signal)/scale
            start=np.zeros(len(vertex));start[0]=1.
            sol=minimize(cost,start,jac=grad,method='SLSQP',bounds=[(0,1)]*len(vertex),
                         constraints=[dict(type='eq',fun=lambda w:w.sum()-1,jac=lambda w:np.ones_like(w))],
                         options=dict(ftol=1.e-13,maxiter=600))
            if not sol.success:raise ValueError((route,tile,sol.message))
            w=sol.x.clip(0,1);w=w/w.sum();image=w@vertex
            error=target-image;opt=float((error**2).mean());quant=float(np.mean((target-image.round())**2))
            dual_gap=max(0.,2*float(((vertex-image)@error/len(error)).max()))
            if dual_gap>2.e-3:raise ValueError((route,tile,'KKT residual',dual_gap))
            checked=(max(0.,np.sqrt(max(0.,opt-dual_gap))-.5))**2
            float_fw=np.asarray(weights[0],dtype='f8');fw=float_fw/float_fw.sum()@vertex
            if (float(lower)>min(quant,float(achieved))+1e-8 or checked>float(achieved)+1e-8
                    or opt-dual_gap>float(np.mean((target-fw)**2))+1e-8):
                raise ValueError((route,tile,quant,float(achieved),float(lower),checked))
            checks.append(dict(route=route,frame=data.meta[f]['frame'],tile=tile,original_certificate_rgb8=float(lower),
                               independent_optimum_float_mse=opt,independent_dual_gap=dual_gap,
                               independent_certificate_rgb8=checked,independent_feasible_rgb8_mse=quant,
                               privileged_study_achieved_rgb8_mse=float(achieved)))
    write_rows(ROOT/'independent-certificate-tiles.csv',checks)
    save_json(ROOT/'independent-certificate.json',dict(tiles=len(checks),routes=len(first),precision='float64',solver='SLSQP',
              tile_rule='First strong exposure in each route, first/central/last fixed tiles',maximum_kkt_gap=max(r['independent_dual_gap'] for r in checks)))


if __name__=='__main__':main()
