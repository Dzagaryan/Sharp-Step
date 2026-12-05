import json
from pathlib import Path
from centroid import CentroidVelocity
x=CentroidVelocity()
assert x.step(4,(100.,105.,150),0,0.02)['state']=='cold'
r=x.step(5,(110.,100.,120),.04,.06)
assert abs(r['predicted'][0]-115)<1e-9 and abs(r['predicted'][1]-97.5)<1e-9
assert x.step(6,None,.07,.088)['state']=='missing'
assert x.step(7,(230.,110.,140),.10,.12)['state']=='cold'
assert x.step(8,(20.,110.,140),.13,.14)['state']=='association'
assert x.step(10,(23.,110.,140),.16,.17)['state']=='gap'
assert x.step(11,(23.,110.,140),.19,.21)['correction']==[0.,0.]
assert x.step(12,(23.,110.,140),None,.24)['state']=='clock'
assert x.step(13,(23.,110.,140),.27,.30)['state']=='cold'
assert x.step(14,(23.,110.,420),.30,.32)['state']=='association'
assert x.step(15,(24.,110.,420),.33,.43)['state']=='clock'
assert x.step(16,(350.,110.,420),.46,.48)['state']=='cold'
assert x.step(17,(381.,110.,420),.49,.51)['state']=='outside'
assert x.step(18,(350.,110.,420),.52,.55)['correction'][0]==-16.
Path(__file__).with_name('preflight.json').write_text(json.dumps(dict(cases=14,passed=True))+'\n')
