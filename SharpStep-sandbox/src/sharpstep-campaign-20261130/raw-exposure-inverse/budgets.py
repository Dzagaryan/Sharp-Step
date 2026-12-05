"""Diagnostic measured optical perturbation and sensor noise, unrelated to estimator fitting."""
from selection import *
def main():
    root=D.parent/'cfa-independent';worlds=[]
    for i in range(21,31):
        a=[]
        for start in (38,98):
            key=f'{i:04d}';nm=f'{start}.npz'
            with np.load(root/'blur-attribution/captures'/key/nm) as q:
                blurred=q['motion_clean_50'].astype('f4');sharp=q['still_clean_50'].astype('f4')
            with np.load(root/'images'/key/nm) as q:raw=q['raw_50']
            valid=(raw>0)&(raw<4095)
            val=(blurred-128)*(255./3840);motion=(blurred-sharp)*(255./3840);noise=(raw-blurred)*(255./3840)
            std=np.sqrt(np.maximum(val,0)*(255/125)+9*(255/125)**2)
            signal=np.square(motion[valid]).mean();variance=np.square(noise[valid]).mean()
            a.append([signal,variance,np.mean(np.abs(motion[valid])>std[valid]),np.mean(np.abs(motion[valid])>2*std[valid])])
        worlds.append(np.mean(a,axis=0))
    worlds=np.asarray(worlds);sm=np.mean(worlds,axis=0)
    out=dict(n=10,blur_rms=float(sm[0]**.5),noise_rms=float(sm[1]**.5),dose=125,
             mse_ratio_blur_to_noise=float(sm[0]/sm[1]),fraction_blur_one_sigma=float(sm[2]),fraction_blur_two_sigma=float(sm[3]))
    (D/'val-power.json').write_text(json.dumps(out,indent=1)+'\n')
if __name__=='__main__':main()
