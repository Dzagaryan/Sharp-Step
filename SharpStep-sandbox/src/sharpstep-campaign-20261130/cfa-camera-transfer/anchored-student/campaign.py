"""Orchestrate the independently gated case, fail visibly, resume published rows."""
from pathlib import Path
import json
import os
import subprocess
import sys
import time
HERE=Path(__file__).resolve().parent
def run_batch(jobs):
    streams=[];procs=[]
    try:
        for name,cpus,args in jobs:
            f=(HERE/(name+'.log')).open('a');streams.append(f)
            cmd=['taskset','-c',cpus,sys.executable,'-u',*args]
            procs.append((name,subprocess.Popen(cmd,stdout=f,stderr=subprocess.STDOUT)))
        failures=[(name,code) for name,p in procs if (code:=p.wait())!=0]
        if failures:raise RuntimeError('failed executable stages '+str(failures))
    finally:
        for f in streams:f.close()
def main():
    while not (HERE/'DECISION.json').is_file():time.sleep(1)
    decision=json.loads((HERE/'DECISION.json').read_text())
    if not decision['enter_new_windows']:
        print('No access to 72 new windows: the development gate closed',flush=True);return
    if not (HERE/'FROZEN.json').is_file():
        run_batch([('freeze','23',['confirmation.py','freeze'])])
    run_batch([(f'acquire-{i}',c,['confirmation.py','capture',str(i),'4']) for i,c in enumerate(('19','20','21','30'))])
    print('All assigned RAW windows ready',flush=True)
    if not (HERE/'fresh/endpoint.json').is_file():
        run_batch([('fresh-receiver','22',['fresh_delivery.py'])])
    print('Fresh real endpoint complete',flush=True)
    jobs=[(f'fresh-five-{i}',c,['confirmation.py','five',str(i),'5','2']) for i,c in enumerate(('0,2','4,6','8,10','19,20','21,30'))]
    jobs += [(f'fresh-fast-{i}',c,['confirmation.py','fast',str(i),'4','1']) for i,c in enumerate(('18','22','23','31'))]
    run_batch(jobs)
    run_batch([('fresh-report','23',['fresh_report.py'])])
    print('All 72 paired windows and scores complete',flush=True)
if __name__=='__main__':main()
