import ast,json,struct
from pathlib import Path
from zipfile import ZipFile
D=Path(__file__).resolve().parent
P=D.parent/'go2-gs-corpus-v1'
def rd(f):return json.loads(f.read_text())
def header(raw):
    assert raw.read(6)==b'\x93NUMPY';major,minor=raw.read(2);length=struct.unpack('<H' if major==1 else '<I',raw.read(2 if major==1 else 4))[0]
    return ast.literal_eval(raw.read(length).decode().strip())
def run():
    m=rd(P/'manifest.json');out={};seeds=set();frames=0
    for s in m['clips']:
        assert s['seed'] not in seeds;seeds.add(s['seed']);files=P/s['frames'];motion=P/s['motion']
        with ZipFile(files) as z:
            shapes={p:header(z.open(p+'.npy'))['shape'] for p in ('target','blur_20ms','depth_z_m','reference_s','frame_id','exposure_20ms_subframe_s')}
        assert shapes==dict(target=(150,216,384,3),blur_20ms=(150,216,384,3),depth_z_m=(150,216,384),reference_s=(150,),frame_id=(150,),exposure_20ms_subframe_s=(150,48))
        with ZipFile(motion) as z:
            h={p:header(z.open(p+'.npy'))['shape'] for p in ('camera_position_m','camera_orientation_wxyz','time_s')}
        assert s['exposure_ms']==[20] and s['camera_fps']==30 and h['camera_orientation_wxyz'][-1]==4 and h['camera_position_m'][-1]==3
        old=rd(D.parent/'north-star-original-motion-range-v1'/'scores'/('corpus-'+s['clip_id']+'.json'))['data']['20']['windows']
        out[s['clip_id']]=dict(split=s['split'],seed=s['seed'],bytes=files.stat().st_size,frames=shapes,poses=h,eligible_windows=sum(x['support']>0 for x in old),supported_points=sum(x['support'] for x in old))
    return dict(manifest_split=m['split_counts'],routes=out,primary='test IDs 51–60',total_rgb=60*150,windows_per_route=12,tail_per_route=6)
if __name__=='__main__':(D/'corpus-audit.json').write_text(json.dumps(run(),sort_keys=True,indent=1)+'\n')
