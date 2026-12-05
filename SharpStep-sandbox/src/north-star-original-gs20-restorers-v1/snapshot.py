"""Report completed TEST subgroup before validation is finished, using only its 10 real trajectories."""
from analyze import HERE,BASE,NEURAL,load,per_state,estimate,clipcontrast,OPTICAL,PHOTO

def main():
    cases={}
    for i in range(51,61):
        z=load(HERE/'scores'/'fast'/(str(i)+'.json'));v=load(HERE/'scores'/'net'/(str(i)+'.json'))
        z['photos'].update(v['photos'])
        for a,b in zip(z['windows'],v['windows'],strict=True):
            assert a['support']==b['support'] and a['scores']['raw']==b['scores']['raw']
            a['scores'].update(b['scores'])
        cases[str(i)]=z
    for d in ('high','all'):
        s={k:per_state(z,d,BASE+NEURAL) for k,z in cases.items()}
        rival=['raw','Fast0','FastG','FastS','RGB3','NetS']
        def rank(a):
            return tuple(f*estimate([p['absolute'][a][q] for p in s.values()])['mean'] for f,q in ((1,'epe'),(-1,'retention'),(-1,'full'),(-1,'crop')))
        best=min(rival,key=lambda x:(*rank(x),x))
        print(d,'best',best)
        for a,b in [('NetC','NetS'),('NetC',best),('NetC','raw'),('FastC',best),('NetS','raw'),('RGB3','raw')]:
            if a==b:continue
            vs=[clipcontrast(z,s[k],d,a,b) for k,z in cases.items()]
            print(a,b,[(q,round(x['mean'],5),[round(v,5) for v in x['ci95']]) for q in OPTICAL+PHOTO if (x:=estimate([j[q] for j in vs]))])
if __name__=='__main__':main()
