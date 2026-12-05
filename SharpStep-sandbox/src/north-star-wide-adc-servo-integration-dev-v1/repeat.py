import concurrent.futures,hashlib,json,os,pathlib,subprocess
R=pathlib.Path(__file__).resolve().parent;D=json.loads((R/'design.json').read_text())
py='/home/robotics/dojo-robodojo/miniconda3/envs/robodojo/bin/python'
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def check(item):
    cpu,(r,a)=item
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
    k=r+'-'+a
    code="from audit import verify; import json,sys; print(json.dumps(verify('cases',*sys.argv[1:]),sort_keys=True,default=lambda x:x.item()))"
    b=subprocess.check_output(['taskset','-c',str(cpu),py,'-Bc',code,r,a],cwd=R,env=env)
    h=hashlib.sha256(b).hexdigest();assert h==digest(R/'cases-scores'/(k+'.json')),k
    return dict(case=k,sha=h)
if __name__=='__main__':
    cpus=[0,2,4,6,8,10,12,14,16,18,20,22]
    with concurrent.futures.ThreadPoolExecutor(12) as pool:data=list(pool.map(check,zip(cpus,D['assignments'],strict=True)))
    (R/'repeat.json').write_text(json.dumps(data,indent=2)+'\n');print('Verified',len(data))
