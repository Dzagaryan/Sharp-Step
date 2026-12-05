"""Read only this actor's completed archive, on one core outside the timing station."""
import argparse,time
from pathlib import Path
import analyze
def main(cpu,out):
    out.mkdir(exist_ok=True,parents=True)
    for row in analyze.D['order']:
        name='-'.join(row);f=analyze.HERE/'cases'/name
        while not (f/'finished.txt').exists():
            if (f/'failed.txt').exists():raise RuntimeError(f'Recorded failure in {f}')
            time.sleep(2)
        if not (out/(name+'.json')).exists():analyze.run((row,out,cpu))
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('--cpu',type=int,required=True);a.add_argument('--out',type=Path,default=analyze.HERE/'scores');v=a.parse_args();main(v.cpu,v.out)
