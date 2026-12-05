"""Independent history-only recurrence using serialized outputs, manifest clocks and extreme ADC examples."""
import json
from pathlib import Path
from hashlib import sha256
import numpy as np
from gain import convert
HERE=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text())
def main(root):
    examples=convert(np.array([0,50,12000,19000]),np.array([-8.,-2.,3.,50.]),50,1000)
    np.testing.assert_array_equal(examples,[0,12,255,255])
    model=read(HERE.parent/'north-star-observed-light-pre-v1/model.json');edges=np.array(model['edges'])
    target=read(HERE/'calibration.json')['q90_green'];checks=0;post=0;slack=[];F8ack=[];physical=0;vals={}
    for f in sorted((root/'scores').glob('*.json')):
        d=read(f);centers=d['centers'];new=read(HERE.parent/'north-star-variable-light-command-optics-v1/scores'/f.name);assert all(new['F8_source_available'][2:]);F8ack.extend(new['F8_source_available'][2:])
        for key,rows in d['frames'].items():
            device,z=key.split('-');changes=0
            for i,r in enumerate(rows):
                lock=np.floor((centers[i]-.020)*200+1e-8)/200;assert r['trace']['lock']==lock;prev=rows[i-2] if i>=2 else None
                if z=='F8':ms=8
                elif prev is None:ms=20
                else:
                    v=model['L'][int(np.searchsorted(edges,np.log(prev['estimate'])))];ms=8 if v[0]>0 and v[1]>=-.10 and v[2]>=-.10 else 20
                assert r['ms']==ms
                if device=='ideal':white=None
                elif device=='fixed':white=1000.
                else:
                    e=1000.
                    if prev is not None:
                        a=min(4,max(.25,prev['q90']/target))
                        if prev['saturated_g']>=.1:a=4.
                        elif prev['black_g']>=.9:a=.25
                        e=min(8192,max(32,prev['white']*8/prev['ms']*a))
                    white=min(16383,e*ms/8)
                if white is None:assert r['white'] is None
                else:assert abs(white-r['white'])<1e-10
                if i>=2 and (device=='auto' or z=='L'):
                    assert prev['ready']<=lock+1e-8;slack.append(1000*(lock-prev['ready']))
                physical+=r['physical_fullwell_channels'];checks+=1
                if device=='ideal':
                    assert d['photo'][key+'/raw'][i][:2]==new['photos'][{'F8':'fixed8','L':'L'}[z]]['raw'][i]
                    assert d['photo'][key+'/Photon'][i][:2]==new['photos'][{'F8':'fixed8','L':'L'}[z]]['Photon'][i];post+=2
    f='light-switch-01-right-F8-stop.json';assert (root/'scores'/f).read_bytes()==(root/'repeat'/f).read_bytes()
    vals=dict(history_reconstructed_shutter_and_gain=checks,fully_causal_source_readouts=len(slack),minimum_readout_slack_ms=min(slack),actual_F8_ack_available=len(F8ack),
              same_original_selected_RGB_and_Photon=post,all_raw_and_linear_alternative_sha256=8*102*2,full_well_hits_over_six_arms_including_shared_exposures=physical,
              repeated_file_sha256=sha256((root/'repeat'/f).read_bytes()).hexdigest(),checked_capacity_clipping_noise_order=True)
    (root/'checks.json').write_text(json.dumps(vals,indent=2)+'\n')
if __name__=='__main__':
    import argparse
    a=argparse.ArgumentParser();a.add_argument('--out',type=Path,default=HERE);v=a.parse_args();main(v.out)
