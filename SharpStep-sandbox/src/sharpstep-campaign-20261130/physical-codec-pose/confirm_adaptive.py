import os,json,sys,multiprocessing as mp,cv2
from design_codec import HERE,write
from adaptive_replay import run as adaptive_run
from measure_codec import run as baseline_run,receiver
def main(lane,lanes):
    cv2.setNumThreads(1)
    raw=[json.loads(p.read_text()) for p in (HERE/'results/new').glob('*/raw.json')]
    ar=[json.loads(p.read_text()) for p in (HERE/'results/adaptive-new').glob('*/*.json')]
    assert len(raw)==len(ar)==24
    by={r['j']:r for r in raw};given=lambda r:r['useful'] and r['receipt']<=100/3
    assert sum(map(given,ar))>=sum(map(given,raw)) and any(given(r) and by[r['j']]['pose'] is None for r in ar)
    rows=json.loads((HERE/'reserve.json').read_text())
    modes=['raw','post-buffer','demand-buffer','light']
    con,rx=mp.Pipe();sink=mp.get_context('fork').Process(target=receiver,args=(rx,));sink.start();rx.close()
    try:
        for i,row in enumerate(rows):
            if i%lanes!=lane:continue
            for m in modes[i%4:]+modes[:i%4]:
                dst=HERE/'results/confirm'/f"{row['b']}-{row['i']}"/(m+'.json')
                if dst.exists():continue
                ans=adaptive_run(row,con) if m=='demand-buffer' else baseline_run(row,m,con,False)
                write(dst,ans)
            print(row['b'],row['i'],flush=True)
    finally:con.send(None);sink.join()
if __name__=='__main__':main(int(sys.argv[1]),int(sys.argv[2]))
