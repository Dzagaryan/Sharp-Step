"""One real packed RAW12 at a time; deliver and timestamp an entire RGB buffer in another process."""
import csv,os,time,zlib,multiprocessing as mp,struct,json
from shared import *
from runtime import CameraISP
M=['mhc','wiener','old','refit','global','inner','adaptive']
IN=struct.Struct('<IBqqI');OUT=struct.Struct('<IBqqqqI')
def pin(k):os.sched_setaffinity(0,{k})
def wait(t):
    until=t-time.monotonic_ns()
    if until>0:time.sleep(until*1e-9)
def prepare_jobs():
    jobs=[(i,g,m) for i in range(1,25) for g in GROUPS for m in M]
    np.random.default_rng(3587941).shuffle(jobs)
    return [(i,g,m,f) for i,g,m in jobs for f in range(6)]
def send(raw,ctl,jobs):
    pin(24);save={}
    for i,g,m,f in jobs:
        key=(i,g,f)
        if key not in save:
            with np.load(D/'data/test'/ident(i)/f'{g}-{f}.npz') as ar:data=pack(ar['raw'])
            save[key]=(data,zlib.crc32(data))
    ctl.send('ready');origin=ctl.recv()
    for seq,(i,g,m,f) in enumerate(jobs):
        data,crc=save[i,g,f];center=origin+round(seq*1e9/30);due=center+12000000
        wait(due);sent=time.monotonic_ns();raw.send_bytes(IN.pack(seq,M.index(m),center,sent,crc)+data)
    raw.send_bytes(b'')
def process(inp,wire,ctl,sample):
    pin(25);ops={m:CameraISP(m,D/'portable') for m in M}
    for op in ops.values():op.process(sample)
    ctl.send('ready')
    while True:
        pkg=inp.recv_bytes();at=time.monotonic_ns()
        if not pkg:break
        i,m,center,send,crc=IN.unpack_from(pkg);buf=memoryview(pkg)[IN.size:]
        assert len(buf)==124416 and zlib.crc32(buf)==crc
        rgb=ops[M[m]].process(buf);finish=time.monotonic_ns();check=zlib.crc32(rgb);wire.send_bytes(OUT.pack(i,m,center,send,at,finish,check)+rgb.tobytes())
    for op in ops.values():op.close()
    wire.send_bytes(b'')
def receiver(inp,ctl):
    pin(26);ctl.send('ready');rows=[];seq=0
    while True:
        b=inp.recv_bytes();now=time.monotonic_ns()
        if not b:break
        i,m,ctr,send,at,finish,crc=OUT.unpack_from(b);view=memoryview(b)[OUT.size:]
        assert len(view)==248832 and zlib.crc32(view)==crc and i==seq and ctr<send<=at<=finish<=now
        rows.append((i,m,ctr,send,at,finish,now,crc));seq+=1
    ctl.send(rows)
def main():
    pin(27);jobs=prepare_jobs();ctx=mp.get_context('spawn')
    with np.load(D/'data/test/0001/normal-0.npz') as ar:sample=pack(ar['raw'])
    ir,iw=ctx.Pipe(False);wr,ww=ctx.Pipe(False)
    a,aa=ctx.Pipe();b,bb=ctx.Pipe();c,cc=ctx.Pipe()
    ps=[ctx.Process(target=send,args=(iw,aa,jobs)),ctx.Process(target=process,args=(ir,ww,bb,sample)),ctx.Process(target=receiver,args=(wr,cc))]
    for p in ps:p.start()
    assert a.recv()==b.recv()==c.recv()=='ready';a.send(time.monotonic_ns()+50000000)
    logs=c.recv()
    for p in ps:p.join();assert p.exitcode==0
    assert len(logs)==3024
    rows=[]
    for row,assigned in zip(logs,jobs):
        i,m,t,sent_at,at,finish,now,crc=row;family,g,mode,f=assigned
        assert M[m]==mode
        rows.append(dict(seq=i,family=family,group=g,mode=mode,frame=f,center=t,dispatch=sent_at,read=at,completed=finish,received=now,
                crc=crc,isp=(finish-at)*1e-6,source_to_sink=(now-sent_at)*1e-6,age=(now-t)*1e-6,fresh=(now-t)<=1e9/30))
    with (D/'timing.csv').open('w') as stream:wr=csv.DictWriter(stream,fieldnames=rows[0]);wr.writeheader();wr.writerows(rows)
    out={}
    for m in M:
        sub=[r for r in rows if r['mode']==m]
        out[m]={k:np.quantile([r[k] for r in sub],[.5,.95,.99]).tolist() for k in ('isp','source_to_sink','age')}
        out[m].update(n=len(sub),fresh=sum(r['fresh'] for r in sub))
    write(D/'timing.json',out)
if __name__=='__main__':main()
