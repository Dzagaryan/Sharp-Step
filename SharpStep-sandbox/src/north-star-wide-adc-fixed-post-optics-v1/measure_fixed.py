import argparse,json,sys
from pathlib import Path
H=Path(__file__).resolve().parent
P=H.parent/'north-star-wide-adc-phase-optics-dev-v1';N=H.parent/'north-star-wide-adc-fixed-post-dev-v1'
sys.path.insert(0,str(P));import measure
measure.NATIVE=N
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('route');ap.add_argument('kind');ap.add_argument('arm');ap.add_argument('--out',type=Path,required=True);a=ap.parse_args()
    r=measure.render_record(a.route,a.kind,a.arm,N/'cases');assert r['phase_s']==0 and set(r['source_ms'])=={8}
    assert r['clocks']['own']==r['clocks']['common'];a.out.parent.mkdir(parents=True,exist_ok=True);a.out.write_text(json.dumps(r,separators=(',',':'),allow_nan=False)+'\n')
