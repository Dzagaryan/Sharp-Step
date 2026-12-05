"""Single-core raw-to-output timing, with stage boundaries on each real image and no reused outputs."""
import os
from time import perf_counter_ns
from evaluate import ROOT,IMAGES,bank,schedule,save,sha,Temporal,RGBAlignment,DiagnosticAlignment,np,cv2,filter_rgb,read

def timed(d,selected,method):
    times=[]
    result=[]
    if method=="temporal":proc=Temporal(RGBAlignment())
    if method=="oracle":proc=Temporal(DiagnosticAlignment(d["depth"],d["position"],d["rotation"]))
    for j,ms in enumerate(selected):
        raw=d["raw"+str(ms)][j]
        start=perf_counter_ns()
        if method=="photon":
            image=filter_rgb(raw,1000,ms)
            split=end=perf_counter_ns()
        else:
            image,split=proc.restore(raw,ms)
            end=perf_counter_ns()
        times.append([int((end-start)),int((end-split))])
        result.append(image)
    return times,sha(np.stack(result))

def summary(x):
    a=np.array(x,dtype=np.float64)/1e6
    return {"n":len(a),"p50_ms":float(np.percentile(a,50)),"p95_ms":float(np.percentile(a,95))}

def main():
    assert os.sched_getaffinity(0)=={27}
    cv2.setNumThreads(1)
    methods=("photon","temporal","oracle")
    warm="confirm-01-positive"
    data=bank(warm)
    for m in methods:timed(data,schedule(warm)["C_active"],m)
    records=[];summary_rows={}
    for i,p in enumerate(sorted(IMAGES.glob("*.npz"))):
        data=bank(p.stem);choices=schedule(p.stem)
        expected=read(ROOT/"scores"/(p.stem+".json"))["output_sha"]
        pre_order=("S","C_active") if i%2==0 else ("C_active","S")
        for j,pre in enumerate(pre_order):
            order=methods if (i+j)%2==0 else tuple(reversed(methods))
            for method in order:
                values,digest=timed(data,choices[pre],method)
                assert expected[pre+"_"+method]==digest
                records.append(dict(case=p.stem,pre=pre,post=method,frame_id=list(range(30,48)),
                                    full_and_increment_ns=values,output_sha=digest))
    for pre in ("S","C_active"):
        for post in methods:
            group=[r for r in records if r["pre"]==pre and r["post"]==post]
            for tag,cut in (("all",slice(None)),("primary",slice(6,18)),("secondary",slice(0,12))):
                values=[v for r in group for v in r["full_and_increment_ns"][cut]]
                summary_rows[f"{pre}_{post}_{tag}"]={"full":summary([x[0] for x in values]),"after_photon":summary([x[1] for x in values])}
    save(ROOT/"timing.json",dict(measurement="single E27, one OpenCV thread, order counterbalanced, histories not cached",summary=summary_rows,rows=records))

if __name__=="__main__":main()
