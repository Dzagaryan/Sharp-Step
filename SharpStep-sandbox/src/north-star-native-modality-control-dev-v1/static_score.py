from pathlib import Path
import json,sys,argparse
H=Path(__file__).resolve().parent
sys.path.insert(0,str(H.parent/'north-star-wide-adc-servo-optics-v1'))
import score_tracks as helper
helper.NATIVE=H
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('route');p.add_argument('--out',type=Path,required=True);a=p.parse_args();d=helper.score(a.route,['RS','RJ','RSJ'],False);a.out.parent.mkdir(exist_ok=True,parents=True);a.out.write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')
