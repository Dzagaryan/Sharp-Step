"""Re-score the 54 archived early-turn images with the published Go2 evaluation adapter."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.stats import t
import torch

HERE = Path(__file__).resolve().parent
RUNS = HERE.parent
PUB = RUNS / "go2-published-baselines.uqFOEQkd"
TURNS = RUNS / "north-star-preview-shape-confirm-v1"
sys.path[:0] = [str(PUB), str(RUNS.parent)]
from published import DeepGyro, gyro_maps, gyro_author_png

@torch.inference_mode()
def run(output_dir, public_only):
    torch.set_num_threads(5)
    torch.set_num_interop_threads(1)
    networks = {}
    names = ("DeepBlind", "DeepGyro") if public_only else ("DeepBlind", "DeepGyro", "DeepGyro-Go2")
    for name in names:
        path = PUB / ("DeepBlind.hdf5" if name == "DeepBlind" else "DeepGyro.hdf5")
        net = DeepGyro(path)
        if name == "DeepGyro-Go2":
            net.load_state_dict(torch.load(PUB / "DeepGyro-Go2.pt", map_location="cpu", weights_only=True)["model"])
        networks[name] = net.to(memory_format=torch.channels_last).eval()
    archive = json.loads((RUNS / "trajectory-wiener-cnn-v1/noisy-calibrated.json").read_text())
    rows = []
    for case in archive:
        clip, frame = case['clip'], case['frame']
        sc = json.loads((TURNS / 'scores' / (clip+'.json')).read_text())
        center = next(v['center'] for v in sc['rows'] if v['frame']==frame)
        with np.load(TURNS/'physical'/clip/'physics/trajectory.npz') as motion:
            time = motion['time_s'][::20]
            imu = motion['imu'][0,::20][:,[1,2,0,4,5,3]] * [-1,-1,1,-1,-1,1]
        with np.load(TURNS/'images'/(clip+'.npz')) as bank:
            img,target = bank[f'raw_{frame}_20'],bank[f'sharp_{frame}']
        def psnr(pred):
            return 10*np.log10(255**2/np.mean((pred.astype('f8')-target)**2))
        ref = case['metrics']
        assert abs(psnr(img)-ref['raw'][0]) < 1e-8
        data = dict(reference_s=[center], blur_only_ready=[center+.010], sparse_measured=time,sparse_delivered=time+.020,sparse_imu=imu)
        field = gyro_maps(data,'sparse','blur_only',(.020,0),img.shape[:2])
        rgb = torch.from_numpy(img.copy()).permute(2,0,1).unsqueeze(0).float()/255
        rg = torch.cat((rgb,torch.from_numpy(field).float()/255),dim=1)
        record=dict(family=case['route'],clip=clip,frame=frame,input_sha256=hashlib.sha256(img).hexdigest())
        for name in ('raw','photon','sensor','command_sensor','cal_sensor','cal_command_sensor','cal_blind'):
            record[name]=ref[name][0]
        for name, net in networks.items():
            inp=rgb if name=='DeepBlind' else rg
            output=net(inp.contiguous(memory_format=torch.channels_last))
            pred=output.clamp(0,1).mul(255).round().to(torch.uint8).squeeze(0).permute(1,2,0).numpy()
            record[name]=float(psnr(pred))
            if name in ("DeepGyro","DeepBlind"):
                normalized=gyro_author_png(output).mul(255).round().to(torch.uint8).squeeze(0).permute(1,2,0).numpy()
                record[name+"_png"]=float(psnr(normalized))
        rows.append(record)
    assert len(rows)==54 and len({(r['clip'],r['frame']) for r in rows})==54
    families=sorted({r['family'] for r in rows})
    assert len(families)==9 and all(sum(r['family']==f for r in rows)==6 for f in families)
    values={key:np.array([np.mean([r[key] for r in rows if r['family']==f]) for f in families]) for key in list(rows[0])[4:]}
    def paired(a,b):
        d=values[a]-values[b]
        h=float(t.ppf(.975,len(d)-1)*np.std(d,ddof=1)/np.sqrt(len(d)))
        return [float(d.mean()),float(d.mean()-h),float(d.mean()+h)]
    result={'n_frames':54,'n_families':9,'mean_full_psnr_db':{k:float(v.mean()) for k,v in values.items()},'paired_cal_command_minus_other_95pct':{k:paired('cal_command_sensor',k) for k in values if k!='cal_command_sensor'}}
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir/'scores.csv').open('w', newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    (output_dir/'result.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result['mean_full_psnr_db']))
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, help="Directory for recomputed scores.csv and result.json.")
    parser.add_argument("--public-only", action="store_true", help="Run the original DeepBlind and DeepGyro weights.")
    args = parser.parse_args()
    output_dir = args.output_dir or (HERE / "public-only" if args.public_only else HERE)
    if args.public_only and output_dir.resolve() == HERE:
        parser.error("Choose a separate output directory for the two-model table.")
    run(output_dir, args.public_only)
