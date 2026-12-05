"""Measure publication-era Keras-Preprocessing PNG conversion, keeping the frozen networks and inputs."""
import numpy as np
import evaluate as e

modern=e.prep_readout
def historical(prediction):
    shifted=prediction+max(-np.min(prediction),0)
    peak=float(np.max(shifted))
    if peak:
        shifted/=peak
    return (shifted*255).astype('u1'),modern(prediction)[1]

if __name__=='__main__':
    models,weights=e.build()
    e.prep_readout=historical
    rows=[]
    for i,(s,b) in enumerate((s,b) for s in e.SEEDS for b in e.BRANCHES):
        name=s+'-'+b
        row=e.case_score(name,models,i+9)  # same round-robin; leave original parity inputs intact
        source=e.read(e.ROOT/'scores'/(name+'.json'))
        for k in ('raw','S','blind_radiometric','gyro_radiometric','gtgyro_radiometric'):
            assert row['scores'][k]==source['scores'][k], (name,k)
        rows.append(row)
        print(name,'radiometric repeat identical',flush=True)
    summary=e.aggregate(rows,weights)
    keys=('blind','gyro','gtgyro')
    e.save(e.ROOT/'brightness-legacy.json',dict(edition='Keras-Preprocessing 1.0.5',methods={k:summary['methods'][k+'_author'] for k in keys},range_positive_min={k:sum(f[k+'_network_range'][0]>0 for r in rows for f in r['frames']) for k in keys},case_scores={r['case']:{k:r['scores'][k+'_author'] for k in keys} for r in rows},all_unchanged_radiometric_and_raw_S_scores_exactly_equal=True))
