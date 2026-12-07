"""Estimate camera phase coverage of rare in-exposure returns, on development physics only."""
from collections import defaultdict
import numpy as np
from study_data import HERE,write_rows,save_json
from data import fast,baseline,read,source

OFFSETS=np.arange(16)/480.
def count_by_phase(z):
    rows=[]
    for phase in OFFSETS:
        times=(np.arange(149)+.5)/30+phase
        truth=fast.truth(z,times)
        uv=2*baseline.projected_pixels(truth,1.)
        total=np.linalg.norm(np.diff(uv,axis=1),axis=-1).sum(axis=1).mean(-1)
        chord=np.linalg.norm(uv[:,-1]-uv[:,0],axis=-1).mean(-1)
        strong=total>=4.37
        fraction=chord/np.maximum(total,1e-10)
        elig=strong&(fraction<=.5)
        rows.append((times,elig,total,fraction))
    return rows

def select(results):
    # Shared single 30 Hz clock for both sister branches. The starting phase is adjusted
    # once using only physics to catch rare reversals, never using a restored RGB output.
    counts=np.asarray([[a[1].sum() for a in matrices] for matrices in results])
    return int(np.argmax(counts.sum(0)))
def main():
    grouped=defaultdict(list)
    for row in read(HERE/"maneuvers/routes.json"):
        if row["split"]=="development":grouped[row["family"]].append(row)
    summary=[];frames=[]
    for fam,rows in sorted(grouped.items()):
        results=[count_by_phase(source(r)) for r in rows]
        chosen=select(results)
        counts=[int(sum(m[i][1].sum() for m in results)) for i in range(len(OFFSETS))]
        summary.append(dict(family=fam,original_count=counts[0],phase_index=chosen,offset_s=OFFSETS[chosen],selected_count=counts[chosen]))
        for r,result in zip(rows,results):
            ts,ok,length,frac=result[chosen]
            for j in np.flatnonzero(ok):
                frames.append(dict(family=fam,route=r["key"],frame=int(j),center_s=ts[j],length=length[j],chord_fraction=frac[j]))
    write_rows(HERE/"diagnostics/return-phase-coverage.csv",summary)
    if frames:write_rows(HERE/"diagnostics/return-phase-frames.csv",frames)
    out={k:int(sum(row[k] for row in summary)) for k in ("original_count","selected_count")}
    out.update(total_families=len(summary),families_original=sum(r["original_count"]>0 for r in summary),
               families_selected=sum(r["selected_count"]>0 for r in summary),total_phase_choices=len(OFFSETS))
    save_json(HERE/"diagnostics/return-phase-coverage.json",out);print(out)
if __name__=="__main__":main()
