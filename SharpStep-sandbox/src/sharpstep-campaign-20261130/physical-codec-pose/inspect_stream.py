from pathlib import Path
from collections import Counter
import subprocess,json,hashlib
here=Path(__file__).resolve().parent;recs={}
for side in ('left','right'):
    path=here.parents[2]/'cache/octosense/long'/f'img_{side}.mp4'
    rob=subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_entries','packet=pts,dts,size,pos,flags','-of','csv=p=0',str(path)])
    types=Counter();pattern=Counter();access=[];total=0
    with path.open('rb') as f:
        for idx,line in enumerate(rob.decode().splitlines()):
            pt,dt,size,pos,key=line.split(',');assert int(pt)==int(dt)==128*idx
            f.seek(int(pos));blob=f.read(int(size));assert len(blob)==int(size);total+=len(blob);off=0;nal=[]
            while off<len(blob):
                n=int.from_bytes(blob[off:off+4],'big');assert n>=2
                nal.append((blob[off+4]>>1)&63);off+=4+n
            assert off==len(blob)
            vcl=[n for n in nal if n<32];assert len(vcl)==1
            types.update(vcl);pattern.update([','.join(map(str,nal))])
            if 'K' in key:
                assert vcl[0] in (19,20,21) and all(n in nal for n in (32,33,34));access.append(idx)
            else:assert vcl[0]==1
    with path.open('rb') as f:sha=hashlib.file_digest(f,'sha256').hexdigest()
    recs[side]=dict(frames=idx+1,file_bytes=path.stat().st_size,packet_bytes=total,sha256=sha,types=types,patterns=pattern,access=access)
(here/'streams.json').write_text(json.dumps(recs,indent=2)+'\n')
