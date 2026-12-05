from itertools import permutations
from landmarks import *
def main():
    ds,_=data('fresh');z=read(CMD/'conditional-weights.json')['-20_55'];w=read(CMD/'selection.json')['-20_55']['model'];banks=[];turns=[];fallback=[]
    for fam,g in ds.items():
        m=np.logical_and.reduce([r['valid'][55] for r in g])
        x=g[0]['x'];ridge=g[0]['base'][-1]+w['ym']+np.clip((x-w['xm'])/w['scale'],-8,8)@w['w']
        rs=np.column_stack((np.ones(len(x)),(x[:,:2]-MID)/100,x[:,11:23],x[:,23:47],x[:,47:51]/100))
        pred=[ridge+np.clip(rs*r['u']/z['scale'],-8,8)@z['coef'] for r in g]
        matrix=np.asarray([[(np.linalg.norm(p-r['goals'][55],axis=1)[m]*.5).mean() for p in pred] for r in g])
        fallback.append(float(np.mean([np.linalg.norm(ridge-r['goals'][55],axis=1)[m].mean()*.5 for r in g])))
        banks.append([matrix[np.arange(3),q].mean() for q in permutations(range(3))])
        turns.append((g[0]['turn']-g[2]['turn'])/(g[0]['u']-g[2]['u']))
    v=np.array(banks);a=v[:,0];r=np.random.default_rng(903991);perm= r.integers(6,size=(100000,len(v)))
    null=v[np.arange(len(v))[None,:],perm].mean(axis=1)
    wrong_only=(3*v.mean(axis=1)-a)/2;fb=np.array(fallback)
    ix=np.random.default_rng(626971).integers(len(v),size=(20000,len(v)))
    crossing=(wrong_only-fb).mean()/(wrong_only-a).mean()
    rep=(wrong_only-fb)[ix].mean(axis=1)/(wrong_only-a)[ix].mean(axis=1)
    turns=np.asarray(turns);out=dict(fallback_sensor=float(fb.mean()),random_wrong_only=float(wrong_only.mean()),minimum_packet_correct_probability=dict(point=float(crossing),ci=np.quantile(rep,[.025,.975]).tolist()),n=len(v),common_visibility=True,correct_mean=float(a.mean()),unrelated_packet_mean=float(v.mean()),true_vs_unrelated=stats(v.mean(axis=1)-a),permutation_p=(1+int((null<=a.mean()+1e-12).sum()))/100001,
        naive_turn_slope={k:stats(turns[:,i]) for i,k in enumerate(['roll','pitch','yaw'])})
    save(HERE/'randomization.json',out);print(out)
if __name__=='__main__':main()
