"""Read-only local archive inspection. Searches known Go2-W/ANYmal sources only."""
from pathlib import Path
import json,tarfile,sqlite3,subprocess
D=Path(__file__).resolve().parent
cache=D.parents[3]/'cache'
def inspect():
    paths={}
    for p in sorted((cache/'octosense').glob('*/*.mp4')):
        args=['ffprobe','-v','error','-select_streams','v:0','-show_entries','stream=codec_name,pix_fmt,width,height,r_frame_rate,nb_frames','-of','json',str(p)]
        paths[str(p.relative_to(cache))]=json.loads(subprocess.check_output(args))['streams'][0]
    missions={}
    for p in sorted((cache/'grandtour-exposure').glob('*/hdr_frames.tar')):
        with tarfile.open(p) as ar:
            names=[a.name for a in ar if a.isfile()];suffix=sorted({Path(n).suffix.lower() for n in names})
        missions[p.parent.name]=dict(n=len(names),suffix=suffix,range=[names[0],names[-1]])
    jeplo={}
    for p in sorted((cache/'jeplo').glob('*/*.db3')):
        with sqlite3.connect(p.resolve().as_uri()+'?mode=ro',uri=True) as db:
            jeplo[p.parent.name]=db.execute('SELECT name,type FROM topics ORDER BY name').fetchall()
    groups=dict(octosense=paths,grandtour_hdr=missions,jeplo=jeplo)
    (D/'cache.json').write_text(json.dumps(groups,indent=1)+'\n')
if __name__=='__main__':inspect()
