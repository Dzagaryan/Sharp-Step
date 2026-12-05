from pathlib import Path
from collections import Counter
import json,hashlib
here=Path(__file__).resolve().parent
lines=[json.loads(p.read_text()) for p in sorted((here/'profiles').glob('*.json'))];assert len(lines)==6
means={};signals={}
for m in ('cv-bgr','cv-y','ff-y','ff-gray'):
    a=[v for row in lines for k,v in row['diag'].items() if k.endswith('-'+m)]
    means[m]=sum(sum(w['cpu_ms'].values()) for w in a)/sum(w['frames'] for w in a)
for m in ('ff-y','expanded','cv-bgr'):
    a=[r['angles'][m] for r in lines];signals[m]=dict(useful=sum(v['useful'] for v in a),mean_error_deg=sum(v['err'] for v in a)/6)
rep=sorted(('ff-y','expanded'),key=lambda k:(-signals[k]['useful'],signals[k]['mean_error_deg'],k!='ff-y'))[0]
assert means['ff-y']<means['cv-y'] and all(r['ff_against_cv_bitwise'] and all(r['gray_flag_equal']) for r in lines)
doc=dict(decoder='libavcodec-60-single',gray_build_supported=False,representation=rep,dev=signals,ms_per_packet=means,
         modes=['raw','post-ready','light','post-buffer','demand'],criteria_ms=[10,1000/30,100,500],
         project='aligned exact area ROI with original fixed-point maps, conditional on bitwise parity')
(here/'frozen.json').write_text(json.dumps(doc,indent=2)+'\n')
