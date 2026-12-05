import json,numpy as np
from design_codec import HERE,BASE,S,nearest,ride_info,write
def main():
    d,*_=ride_info('holdout');t=d['left_t'];rt=d['right_t']
    ex,_=S.ranges('long',d,True)
    prior=json.loads((BASE/'physical-stereo-correspondence/design.json').read_text())['long']['windows']
    for w in prior:ex[max(w['left'][0]-2,0):w['left'][-1]+3]=True
    for w in json.loads((HERE/'design.json').read_text())['new']:ex[w['j']-11:w['ids'][-1]+3]=True
    edges=np.linspace(0,len(t),9);out=[]
    for b,(a,e) in enumerate(zip(edges,edges[1:])):
        near=np.linspace((a+e)/2,e,3)
        for k,target in enumerate((near[1:]+near[:-1])/2):
            for j in sorted(range(int(a)+12,int(e)-123),key=lambda j:(j<near[0],abs(j-target))):
                ids=nearest(t,t[j]+np.arange(37)/30)
                if ex[j-11:ids[-1]+2].any() or np.max(abs(t[ids]-(t[j]+np.arange(37)/30)))>.0055:continue
                rr=nearest(rt,t[ids[[0,12,24]]]);assert np.max(abs(t[ids[[0,12,24]]]-rt[rr]))<.002
                out.append(dict(b=b,i=k,j=j,ids=ids.tolist(),right=rr.tolist(),second_half=bool(j>=near[0])))
                ex[j-11:ids[-1]+2]=True;break
    assert len(out)==16
    write(HERE/'reserve.json',out)
if __name__=='__main__':main()
