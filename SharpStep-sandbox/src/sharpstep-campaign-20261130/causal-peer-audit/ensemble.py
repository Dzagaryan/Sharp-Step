"""Post-opening sensitivity. Fixed 50:50 control or weight fit exclusively on DEV raw errors."""
from landmarks import *
def inputs(g):
    w=read(CMD/'selection.json')['-20_55']['model'];z=read(CMD/'conditional-weights.json')['-20_55'];rr=[]
    for r in g:
        x=r['x'];a=r['base'][2];b=r['base'][-1]+w['ym']+np.clip((x-w['xm'])/w['scale'],-8,8)@w['w']
        xx=np.column_stack((np.ones(len(x)),(x[:,:2]-MID)/100,x[:,11:23],x[:,23:47],x[:,47:51]/100))
        correction=np.clip(xx*r['u']/z['scale'],-8,8)@z['coef'];m=r['valid'][55];rr.append((a[m],b[m],r['goals'][55][m],correction[m]))
    return rr
def score(g,alpha):
    return np.mean([[np.linalg.norm((1-alpha)*a+alpha*b+extra-y,axis=1).mean()*.5 for extra in (0.,v)] for a,b,y,v in g],axis=0)
def main():
    dev,_=data('dev');d=[inputs(g) for g in dev.values()]
    weights=np.linspace(0,1,21);loss=[np.mean([score(r,k)[0] for r in d]) for k in weights];alpha=float(weights[np.argmin(loss)])
    out={'dev_alpha':alpha,'observational_note':'after seeing individual anchor aggregates, chosen fixed half and DEV weight only'}
    for phase in ('transfer','fresh'):
        ds,_=data(phase);g=[inputs(r) for r in ds.values()]
        orig=np.array([score(r,1.)[1] for r in g]);out[phase]={}
        for name,w in [('half',.5),('dev',alpha)]:
            y=np.array([score(r,w) for r in g]);out[phase][name]=dict(no_packet=stats(y[:,0]),with_packet=stats(y[:,1]),increment=stats(y[:,0]-y[:,1]),orig_vs_no_packet=stats(y[:,0]-orig))
    save(HERE/'ensemble.json',out)
if __name__=='__main__':main()
