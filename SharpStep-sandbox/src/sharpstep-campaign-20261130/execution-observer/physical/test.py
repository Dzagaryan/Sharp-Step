from study import *
from data import build
from concurrent.futures import ProcessPoolExecutor
def lane(i):
    os.sched_setaffinity(0,{(30,31)[i]})
    for n in DES['grandtour']['holdout'][i::2]:
        if not (HERE/'derived'/n/'manifest.json').exists():build(n,'holdout')
        evaluate(n)
if __name__=='__main__':
    assert (HERE/'FROZEN.json').is_file()
    with ProcessPoolExecutor(2) as pool:list(pool.map(lane,(0,1)))
