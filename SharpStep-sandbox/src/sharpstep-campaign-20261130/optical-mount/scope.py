from diagnostic import *
from summarize import groups,ci
def run(lane,n):
    for k,(sp,peers) in enumerate(cases(DEV)):
        if k%n!=lane:continue
        dst=HERE/'scope'/f"{sp['clip_id']}.json"
        if dst.exists():continue
        c=Case(DEV,sp,peers);cent=(np.arange(150)+.5)/30
        cent=cent[(cent-.010>=c.t[0])&(cent+.010<=c.t[-1])]
        a=c.run('sensor',None,0.,'correct',PLANT)[0];b=c.run('sensor','learned',1.,'correct',PLANT)[0]
        more=[]
        for t in cent:
            g=scores(c,np.array([t]));v=[]
            for x in [a,b]:v.append(float(optics(g,c,x,PLANT,1.)['rms'][0]))
            more.append(dict(center=float(t),base=v[0],plan=v[1],gain=v[0]-v[1]))
        write(dst,dict(family=sp['family'],clip=sp['clip_id'],rows=more))
def finish():
    ds=[read(p) for p in (HERE/'dev').glob('*.json')]
    oracle=[]
    for profile in ('main','slow'):
        group=[]
        for d in ds:
            vv=[v for v in d['v'] if v['profile']==profile and v['base']=='sensor']
            raw=next(v for v in vv if v['ff']=='none');opts=[v for v in vv if v['ff'] in ('none','learned')]
            win=min(opts,key=lambda x:x['rms'])
            group.append(dict(family=d['family'],gain=raw['rms']-win['rms'],changed=float(win['gain']>0)))
        _,tmp=groups([dict(**g,profile=profile) for g in group],['profile'],['gain','changed']);oracle+=tmp
    savecsv(HERE/'menu-ceiling.csv',oracle)
    data=[read(p) for p in (HERE/'scope').glob('*.json')];assert len(data)==27
    rr=[dict(family=d['family'],**v,abs01=float(abs(v['gain'])>=.01),improved01=float(v['gain']>=.01),worse01=float(v['gain']<=-.01)) for d in data for v in d['rows']]
    vals,tab=groups([dict(all=1,**v) for v in rr],['all'],['base','plan','gain','abs01','improved01','worse01'])
    write(HERE/'broad.json',dict(n=len(rr),each=len(data[0]['rows']),values=tab,average_gain_ci=ci([v['gain'] for v in vals[1,].values()])))
if __name__=='__main__':
    if len(sys.argv)>1:run(int(sys.argv[1]),int(sys.argv[2]))
    else:finish()
