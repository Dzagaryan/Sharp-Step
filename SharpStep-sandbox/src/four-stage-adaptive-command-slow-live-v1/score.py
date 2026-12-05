"""Equal-route summaries from paired sharp-supported world landmarks and independently verified motor data."""
import time
import numpy as np
import optical
from receipts import H,D,read,save,receipt
keys=('A-MLP','B-gyro','V-gyro','B-shared')
def diff(x,y):return None if x is None or y is None else x-y
def comp(spec):
    rid=spec['clip_id'];folder=H/'scores';folder.mkdir(exist_ok=True)
    if (folder/f'{rid}.json').is_file():return
    if not all((H/'cases'/f'{rid}-{a}'/'finished.txt').exists() for a in keys):return
    data={};stat={};ledger={};tracks={}
    for arm in keys:
        data[arm],stat[arm]=optical.load_one(rid,arm)
        ledger[arm]=receipt(spec,arm)
    for a,b in [('A-MLP','B-gyro'),('A-MLP','B-shared'),('A-MLP','V-gyro'),('B-gyro','V-gyro')]:
        windows=[]
        for w in optical.WINDOWS:
            pts,tags=optical.track.landmarks(data[a],w)
            pa=optical.track.track(data[a],w,pts,tags);pb=optical.track.track(data[b],w,pts,tags)
            keep=pa['eligible']&pb['eligible'];win=dict(frame=int(w),initial=len(pts),common=int(keep.sum()))
            if keep.any():
                win['epe']=float(np.mean(pa['errors']['post'][keep]-pb['errors']['post'][keep]))
                win['retention_pp']=100*float(pa['alive']['post'][keep].mean()-pb['alive']['post'][keep].mean())
            windows.append(win)
        ids=D['primary_frame_ids'];aligned=[(ledger[a]['frames'][i]['consumed_tick'],ledger[b]['frames'][i]['consumed_tick']) for i in ids]
        ta,tb=ledger[a]['p95'],ledger[b]['p95'];aa,bb=stat[a]['photo']['post'],stat[b]['photo']['post']
        get=lambda n:None if not any(n in w for w in windows) else float(np.mean([w[n] for w in windows if n in w]))
        ticks=[None if x is None or y is None else int(y-x) for x,y in aligned]
        observed=[t for t in ticks if t is not None]
        tracks[a+'/'+b]=dict(gain_rgb=diff(tb['ready_ms'],ta['ready_ms']),gain_motor=diff(tb['applied_ms'],ta['applied_ms']),psnr=aa['scene_full']-bb['scene_full'],crop=aa['scene_crop8']-bb['scene_crop8'],epe=get('epe'),retention_pp=get('retention_pp'),windows=windows,
            ticks_comparator_minus_reference=ticks,earlier=sum(v>=1 for v in observed),same=sum(v==0 for v in observed),later=sum(v<=-1 for v in observed),missing=len(ids)-len(observed),engineering=ledger[a]['engineering'] and ledger[b]['engineering'])
    save(folder/f'{rid}.json',dict(route=rid,phase_ms=spec['camera_phase_ms'],start=spec['paired_start'],cases=ledger,pairs=tracks,photo={k:v['photo'] for k,v in stat.items()}))
    print(rid,flush=True)
if __name__=='__main__':
    while True:
        for spec in D['clips']:comp(spec)
        if all((H/'scores'/f"{s['clip_id']}.json").exists() for s in D['clips']):break
        time.sleep(2)
