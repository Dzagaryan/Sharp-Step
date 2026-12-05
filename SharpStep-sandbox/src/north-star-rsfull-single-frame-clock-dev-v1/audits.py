import hashlib,json,os,subprocess,sys,time
from concurrent.futures import ThreadPoolExecutor
from common_clock import ROOT,read

PY="/home/robotics/dojo-robodojo/miniconda3/envs/robodojo/bin/python"
def main(repeat):
    jobs=read(ROOT/"design.json")["assignments"]
    env=dict(os.environ,OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",PYTHONDONTWRITEBYTECODE="1")
    cores=list(range(0,23,2)) if repeat and "--station-free" in sys.argv else [26,28,30]
    def group(j):
        records=[]
        for rid,a in jobs[j::len(cores)]:
            path=ROOT/"cases"/f"{rid}-{a}";st=time.monotonic()
            while not any((path/f).exists() for f in ("finished.txt","failed.txt","event-absent.txt")):
                if time.monotonic()-st>900:raise RuntimeError(path)
                time.sleep(1)
            if (path/"event-absent.txt").exists():continue
            assert (path/"finished.txt").exists()
            cmd=["taskset","-c",str(cores[j]),PY,"-B"]
            dest=ROOT/"scores"/(path.name+".json")
            if repeat:
                code="from check_case import verify;import json,sys;print(json.dumps(verify('cases',*sys.argv[1:]),sort_keys=True,default=lambda x:x.item()))"
                value=subprocess.check_output(cmd+["-c",code,rid,a],cwd=ROOT,env=env)
                assert value==dest.read_bytes(),path
                records.append(dict(case=path.name,sha=hashlib.sha256(value).hexdigest()))
            else:
                with (ROOT/("audit-"+path.name+".log")).open("w") as log:
                    subprocess.run(cmd+["check_case.py","cases",rid,a,str(dest.parent)],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
        return records
    ids=[int(sys.argv[sys.argv.index("--group")+1])] if "--group" in sys.argv else range(len(cores))
    with ThreadPoolExecutor(len(cores)) as pool:
        records=[v for g in pool.map(group,ids) for v in g]
    if repeat:(ROOT/"repeated-scores.json").write_text(json.dumps(sorted(records,key=lambda a:a["case"]),indent=2)+"\n")

if __name__=="__main__":main("--repeat" in sys.argv)
