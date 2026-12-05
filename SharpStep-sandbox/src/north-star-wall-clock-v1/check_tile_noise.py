"""Serial/parallel bit parity and calibrated signal variance for the registered tile streams."""
import json
from pathlib import Path
import numpy as np
from tile_noise import TileNoise

ROOT=Path(__file__).resolve().parent
if __name__=='__main__':
    with np.load(ROOT/'photon-cases/01-motion_c-photon_c/vision/photon-rgb.npz') as source:rgb=source['noisy_rgb']
    pipelines=[TileNoise(289612,1000,m,pin=False) for m in ('serial','parallel')];trials=0;stats=[]
    for i in range(72):
        ms=(2,8)[i%2];x=rgb[i//2].astype(np.float64)/255.
        out=[]
        for op in pipelines:op.prepare(i,ms);out.append(op.acquire(x,i,ms))
        np.testing.assert_array_equal(*out);trials+=1
    for ms in (2,8):
        for j,mean in enumerate((.15,.45,.75)):
            sample=np.full(rgb.shape[1:],mean,np.float64);values=[]
            for repeat in range(6):
                index=1000+100*ms+10*j+repeat;output=[]
                for op in pipelines:op.prepare(index,ms);output.append(op.acquire(sample,index,ms))
                np.testing.assert_array_equal(*output);trials+=1;values.append(output[0].astype(np.float32))
            sampled=np.array(values);counts=1000*ms/8;targetvar=(mean*counts+9)*(255/counts)**2+1/12
            relative=(float(sampled.var())-targetvar)/targetvar;offset=float(sampled.mean())-mean*255
            assert abs(relative)<.02 and abs(offset)<.1
            stats.append(dict(exposure_ms=ms,linear_intensity=mean,measured_mean_rgb8=float(sampled.mean()),expected_mean_rgb8=mean*255,
                              variance_measured=float(sampled.var()),variance_predicted=targetvar,relative_error=relative))
    for op in pipelines:op.close()
    data=dict(exact_image_pairs=trials,bit_equal=True,monte_carlo=stats,noise_model='Photoelectrons Poisson(lambda), read N(0,3 e-) independently per pixel/channel, quantized RGB8')
    (ROOT/'tile-noise-validation.json').write_text(json.dumps(data,indent=2)+'\n');print(trials,max(abs(r['relative_error']) for r in stats))
