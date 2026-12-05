from pathlib import Path
import importlib.util,json,sys
import numpy as np
H=Path(__file__).resolve().parent;R=H.parent
sys.path[:0]=[str(R/'north-star-shot-readout-dev-v1'),str(R/'north-star-photometric-gain-dev-v1')]
from adc import ADC,display
from gain import sensor_counts
def main():
    seed=171;linear=np.random.default_rng(17).random((216,384,3));cam=ADC(seed,1000,'serial',pin=False)
    for i,(ms,lv) in enumerate([(8,50),(20,5000),(8,5000),(20,50),(8,200)]):
        cam.prepare(i,ms);raw=cam.capture(linear,i,ms,lv*ms/8)
        shot,read,dose=sensor_counts(linear,seed,i,ms,np.full(24,lv))
        expected=np.rint(np.clip(np.minimum(shot,16383)+read,0,16383)).astype('u2')
        np.testing.assert_array_equal(cam.adc_cache[i],expected)
        v=round(np.quantile(expected[:,:,1],.90)*255/180);white=int(np.clip(v,32,16383))
        out=np.rint(255*np.minimum(expected.astype('f8')/white,1.)).astype('u1')
        # Tone uses round(255 * value / white) in that operation order.
        out=np.rint(np.minimum(255*expected.astype('f8')/white,255)).astype('u1')
        assert white==cam.whites[i];np.testing.assert_array_equal(raw,out)
    cam.close()
    (H/'preflight.json').write_text(json.dumps(dict(verified_uint16_and_toned_pixels=5*216*384*3,input_bytes=497664,output_bytes=248832))+'\n')
if __name__=='__main__':main()
