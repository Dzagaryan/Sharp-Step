from pathlib import Path
import importlib.util,sys
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent))
from analyze_geometry import *
spec=importlib.util.spec_from_file_location('measured_local_estimator',D.parent/'experiment.py')
operation=importlib.util.module_from_spec(spec);spec.loader.exec_module(operation)
def lane(i):
    bind(i);torch.set_num_threads(1)
    if torch.get_num_interop_threads()!=1:torch.set_num_interop_threads(1)
    bank=nn.weights(841135,['motion'])
    for spec in read(D/'design.json')['clips'][i::4]:
        key=spec['clip_id'];ledger=D/'images'/key/'complete.json'
        while not ledger.exists():time.sleep(1.)
        sl=read(ledger)['windows']
        for start in sl:
            out=D/'scores'/key/f'{start}.json'
            if out.exists():continue
            w=get_window(spec,start,root=D,right_dir=D/'stereo');masks=local_masks(w['depth'])
            tic=time.perf_counter_ns();obs=operation.estimator_inputs(w);elapsed=(time.perf_counter_ns()-tic)/1.e6/12
            signs=operation.geom_scores(w,obs);signs['new_sensor_ms']=elapsed;rows={}
            for arm,hist in operation.receiver(obs,['g','s','select','zt_dis']):
                x=w['x'];x[...,6:9]=hist;pred=nn.output(bank,x,200,8)['motion'];rows[arm]=measure(w,pred,masks)
            write(out,dict(rows=rows,geom=signs))
        write(D/'scores'/key/'complete.json',dict(windows=sl));print(key,flush=True)
if __name__=='__main__':
    with ProcessPoolExecutor(4) as pool:list(pool.map(lane,range(4)))
