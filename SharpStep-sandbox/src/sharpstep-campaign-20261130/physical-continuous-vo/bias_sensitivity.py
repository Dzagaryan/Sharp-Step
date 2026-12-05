from scorer_vo import *
from analyze_vo import angular
def main():
    cfg=read(D/'wheel/coefficients.json');bias=np.array(cfg['gyro_bias_rad_s']);out={}
    for ride,start,end in [('short',31,111),('long',404,524)]:
        path=D/'test'/f'{ride}-{start}-{end}-raw-20-0.2-0.npz';ts=np.load(path)['ts'];tt,w=gyro_source(ride)
        keep=(tt>ts[0])&(tt<ts[-1]);t=np.unique(np.r_[ts,tt[keep]]);v=np.column_stack([np.interp(t,tt,x) for x in w.T]);ix=np.searchsorted(t,ts)
        def integrate(d):
            rates=.5*(v[1:]+v[:-1])-d;Rs=np.repeat(np.eye(3)[None],len(t),axis=0)
            for i,inc in enumerate(Rotation.from_rotvec(rates*np.diff(t)[:,None]).as_matrix()):Rs[i+1]=Rs[i]@inc
            return Rs[ix]
        before=integrate(0.);after=integrate(bias)
        out[ride]=dict(reference_endpoint_change_deg=float(np.rad2deg(Rotation.from_matrix(before[-1].T@after[-1]).magnitude())),methods={})
        for m in ['raw','photon','clahe','first_blind']:
            obs=np.load(D/'test'/f'{ride}-{start}-{end}-{m}-20-0.2-0.npz')['T'][:,:3,:3]
            a,b=angular(ts,obs,before),angular(ts,obs,after)
            out[ride]['methods'][m]=dict(original=[a['terminal_deg'],a['rpe']['1.0']['mean_deg']],short_bias=[b['terminal_deg'],b['rpe']['1.0']['mean_deg']])
        if ride=='short':
            r=read_lidar(ts)[:,:3,:3];out[ride]['gyro_reference_to_lidar']=[angular(ts,k,r)['terminal_deg'] for k in (before,after)]
    write(D/'gyro-reference-sensitivity.json',dict(frozen_short_bias=bias.tolist(),**out))
if __name__=='__main__':main()
