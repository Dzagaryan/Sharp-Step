"""ID and four-corner retention by apparent side on the original camera grid."""
from pathlib import Path
import numpy as np,sys,json
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]))
from paths import read,write
from metrics import evaluate

def main(phase):
    session=read(HERE/(phase+'-session.json'))['session']
    rows=read(HERE/'receipts'/phase/(session+'-events.json'))['records'];tab={}
    for r in rows:
        gt=read(HERE.parent/'captures/dev'/r['clip']/'truth.json')
        for mode in ('all','live'):
            preds=[e['outputs'] if mode=='all' or e['timely'] else [] for e in r['events']]
            _,_,meta=evaluate(gt,preds);bucket=tab.setdefault(str(r['light']),{}).setdefault(r['mode'],{}).setdefault(mode,{})
            for g,o in zip(gt,meta):
                for t in g:
                    if not t['eligible']:continue
                    size=t['side_px'];band='under18' if size<18 else '18to26' if size<26 else '26to35' if size<35 else 'over35'
                    b=bucket.setdefault(band,{'eligible':0,'hit':0,'sides':[],'instances':[]})
                    b['eligible']+=1
                    if t['id'] not in o['useful']:continue
                    b['hit']+=1;b['sides'].append(size)
                    pair=[r['clip'],t['id']]
                    if pair not in b['instances']:b['instances'].append(pair)
    for methods in tab.values():
        for modes in methods.values():
            for bands in modes.values():
                for stats in bands.values():
                    s=stats.pop('sides');stats['min_side_native384']=min(s) if s else None
    write(HERE/(phase+'-sizes.json'),tab)
if __name__=='__main__':main(sys.argv[1])
