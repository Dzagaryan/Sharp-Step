from physical_io import *
def main():
    rows=read(P/'lidar-results.json');out={}
    for crop in ('central','lower'):
        rr=[r for r in rows if r['crop']==crop];out[crop]=d=dict(snapshots=len(rr),median_abs_skew_ms=np.median([abs(r['dt_ms']) for r in rr]),maximum_abs_skew_ms=max(abs(r['dt_ms']) for r in rr),
          stable_pixels=sum(r['stable'] for r in rr),projected_pixels=sum(r['projected'] for r in rr),share_of_image=sum(r['stable'] for r in rr)/(384*216*len(rr)))
        mt={}
        for m in ('ref','base','adv'):
            mt[m]={}
            for reg in ('all','near1','one_three','three_eight','far'):
                parts=[r['metrics'][m][reg] for r in rr]
                s={k:sum(v[k] for v in parts) for k in parts[0]}
                if s['matched']:
                    for k in ('inv_abs','log_abs','rel_abs'):s[k+'_mean']=s[k]/s['matched']
                mt[m][reg]=s
            a=mt[m]['all']['pred_near1'];hit=mt[m]['near1']['pred_near1']
            mt[m]['near_precision']=hit/a if a else None
        d['depth']=mt
        d['timestamp_sensitivity']={off:sum(r['clock'][off]['inv_abs'] for r in rr)/sum(r['clock'][off]['n'] for r in rr) for off in ('-0.01','0.01')}
    write(P/'lidar-summary.json',out)
if __name__=='__main__':main()
