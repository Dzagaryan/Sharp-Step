from report import *
def main():
    stage=sys.argv[1];ids=range(21,31) if stage=='val' else range(1,46)
    rows=[[read(D/stage/f'{i:04d}'/f'{j}.json')['result'] for j in (38,98)] for i in ids]
    if stage=='test':
        src=D.parent/'exposure-inverse/test'
        for i,world in zip(ids,rows):
            for j,row in zip((38,98),world):
                old=read(src/f'{i:04d}'/f'{j}.json')['50']
                for tag in ('visual','visual_gyro'):row['original-post-'+tag]=old[tag]
                assert abs(old['identity']['db']-row['base']['db'])<1e-5
    cmp=['rgb-past','raw-past','post-visual','four/visual']
    if stage=='test':cmp.extend(['original-post-visual','original-post-visual_gyro'])
    result={}
    for k in ('four/command','four/oracle','four/bothoracle'):
        for b in cmp:
            result[k+' vs '+b]={
              f:ci(np.asarray([np.mean([w[k][f]-w[b][f] for w in world]) for world in rows])*(-1 if f=='epe' else 1))
              for f in ('db','epe','ret')
            }
    (D/(stage+'-competitors.json')).write_text(json.dumps(result,indent=1)+'\n')
if __name__=='__main__':main()
