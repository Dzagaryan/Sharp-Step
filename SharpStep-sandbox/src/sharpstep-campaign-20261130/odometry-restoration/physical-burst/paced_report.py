from integrated_report import *
def main():
    out={}
    for ride in ('short','long'):
        result={};path=P/'paced'
        for method in ('video','fast_extra','fast_equal','selected_extra','selected_equal'):
            files=sorted(path.glob(f'{ride}-*-{method}.json'))
            if not files:continue
            t=[];lat=[];wr=[];fresh=[];timegain=[];gain=[];allage=[];zero=0;ss=bb=nt=0
            for f in files:
                tag=f.name.removesuffix(f'-{method}.json');dat=io.read(f);control=io.read(path/(tag+'-video.json'))
                st=dat['sink'][4:];b=control['sink'][4:];e=dat['events'];ids={d['j'] for d in e}
                t.extend(d['cpu_job_wall_ms'] for d in e if d['j']>=4);lat.extend(d['complete_ms'] for d in e if d['j']>=4)
                fresh.extend(d['fresh'] for d in st);wr.extend(d['sink_write_late_ms'] for d in st)
                zero+=sum(d['selected'] is None for d in st);allage.extend(d['response_age_ms'] for d in st if d['selected'] is not None)
                s=np.array([q['score_sq'] for q in st]);base=np.array([q['score_sq'] for q in b]);gain.append(np.mean(10*np.log10(base/s)));ss+=s.sum();bb+=base.sum();nt+=len(s)
            qu=lambda v:np.quantile(v,[.5,.95,1]).tolist() if v else None
            result[method]=dict(n=nt,fresh=int(sum(fresh)),no_output=zero,cpu_job_ms=qu(t),close_to_complete_ms=qu(lat),sensor_to_actual_write_age_ms=qu(allage),sink_late_ms=qu(wr),mean_sink_psnr=10*np.log10(255**2/(ss/nt)),gain_descriptive_over_video=ci(gain),pooled_delta=10*np.log10(bb/ss))
        out[ride]=result
    io.write(P/'paced-summary.json',out)
if __name__=='__main__':main()
