from analysis_reg import *
def main():
    dep=[read(p) for p in (D/'val-depth').glob('*/*.json')]
    assert len(dep)==20
    ds={k:float(np.mean([x[k] for x in dep if x[k] is not None])) for k in dep[0]}
    write(D/'depth-quality.json',ds)
    groups=[[read(D/'decompose45'/f'{i:04d}'/f'{j}.json') for j in (38,98)] for i in range(1,46)]
    def comp(a,b):
        return {f:boot([np.mean([w[a][f]-w[b][f] for w in world])*(-1 if f=='epe' else 1) for world in groups]) for f in ('db','epe','ret')}
    out={a+' vs '+b:comp(a,b) for a,b in [('true2','dis9'),('true9','dis9'),('true2','dis2'),('true2','true9'),('dis2','dis9')]}
    write(D/'previous-45-factorized.json',out)
if __name__=='__main__':main()
