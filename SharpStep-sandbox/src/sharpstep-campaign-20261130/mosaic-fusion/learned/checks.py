from samples import *
import evaluate_bank as ev
def main():
    os.sched_setaffinity(0,{2,4,6});cv2.setNumThreads(1);torch.set_num_threads(1)
    with np.load(SRC/'images/0001/38.npz') as z:imgs=z['raw_1000_8'][-12:]
    v=np.stack([mosaic(im) for im in imgs[:5]])
    from cfa import stream,mhc
    src8=sensor8(np.rint(v.astype('f4')*(3840/255.)+128).astype('u2'));np.testing.assert_array_equal(src8,v)
    for im in v:np.testing.assert_array_equal(mosaic(to8(mhc(im))),im)
    scorer=BurstScorer(1);seq=scorer.predict_sequence(v,1000,8);short=scorer.predict_sequence(v[:3],1000,8)
    for m in seq:np.testing.assert_array_equal(seq[m][:3],short[m])
    seq12=scorer.predict_sequence(np.rint(v.astype('f4')*(3840/255)+128).astype('u2'),1000,8)
    for m in seq:np.testing.assert_array_equal(seq12[m],seq[m])
    _,aware=stream(v,1000,8);base=ev.output(scorer.inputs.model,aware,1000,8,'video')
    err=abs(base.astype(int)-seq['base']);assert err.mean()<.0001
    # With a static uniform red/green/blue field, covered coordinates carry only the measured physical site.
    maker=Inputs(frozen_base());color=np.zeros_like(imgs[0]);color[:]=[231,103,34];flat=mosaic(color)
    maker.update(flat,1000,8);c,r,g=maker.update(flat,1000,8)
    ca=c[10:-10,10:-10,7:10];raw=r[10:-10,10:-10,:3];interpol=g[10:-10,10:-10,:3]
    assert np.all(raw[ca>253]==np.broadcast_to([231,103,34],raw.shape)[ca>253])
    assert np.max(ca.sum(2))<=256;assert np.max(abs(interpol.astype(int)-[231,103,34]))==0
    write(HERE/'checks.json',dict(prefix_5_vs_3='byte identical',raw8_vs_raw12='byte identical for exact encoded transfer',MHC_keeps_measured_sites=True,baseline_max_error=int(err.max()),baseline_avg_error=float(err.mean()),static_RGGB_coverage_and_values=True))
if __name__=='__main__':
    while not (HERE/'FROZEN.json').exists():time.sleep(.4)
    main()
