"""Count exactly identical delivered RGB under S/C and command-free startup using stored frame digests."""
import json
from pathlib import Path
here=Path(__file__).resolve().parent
def load(p):return json.loads(p.read_text())
out={}
for split in ('test','validation'):
    for label in ('all','high','low'):
        rr={}
        for fam,ss,cc in [('fast','FastS','FastC'),('net','NetS','NetC')]:
            n=same=cold=coldsame=0
            for p in sorted((here/'scores'/fam).glob('*.json')):
                z=load(p)
                if z['split']!=split:continue
                ii=range(150) if label=='all' else [i for w in z['windows'] if w['high']==(label=='high') for i in range(w['first'],w['first']+12)]
                for i in ii:
                    equal=z['photos'][ss][i]['sha']==z['photos'][cc][i]['sha'];early=not z['history_valid'][i]
                    n+=1;same+=equal;cold+=early;coldsame+=early and equal
            assert cold==coldsame
            rr[fam]=dict(frames=n,same_RGB=same,different_RGB=n-same,shared_zero_start=cold,nonzero_field_RGB_identical=same-cold)
        out[split+'/'+label]=rr
(here/'field-usage.json').write_text(json.dumps(out,indent=2)+'\n')
