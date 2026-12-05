import os
from concurrent.futures import ProcessPoolExecutor
from signals import DES,main,H,read
from forecast import scoreboard
def lane(args):
 i,work=args;os.sched_setaffinity(0,{(10,12,14)[i]})
 for ds,n in work:
  if not (H/'derived'/n/'source.json').exists():main(ds,n)
  if not (H/'outcomes'/ds/(n+'.json')).exists():scoreboard(ds,n)
  print(ds,n,flush=True)
if __name__=='__main__':
 assert (H/'frozen.json').exists()
 rows=[(d,n) for d in ['grandtour','jeplo'] for n in DES[d]['holdout']]
 with ProcessPoolExecutor(3) as ex:list(ex.map(lane,[(i,rows[i::3]) for i in range(3)]))
