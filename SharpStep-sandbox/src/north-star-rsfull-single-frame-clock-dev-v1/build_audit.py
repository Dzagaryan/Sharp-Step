"""Дополнить независимую полную оптическую сверку ровно арбитражем и PC."""
from common_clock import ROOT,FULL
def replace(s,a,b):
    assert s.count(a)==1,a
    return s.replace(a,b)
p=(FULL/"audit_policy.py").read_text()
p=replace(p,"probability,models):","probability,models,suppress_from):")
p=replace(p,"for k,a in enumerate(acts):","last_rgb=-1\n    for k,a in enumerate(acts):")
p=replace(p,"assert i==(max(a['released']) if a['released'] else None)","""assert i==max((f for f in a['released'] if f>last_rgb),default=None)
        if i is not None:last_rgb=i""")
p=replace(p,"y=.25*yr-.525 if active else yr;","""suppressed=suppress_from is not None and suppress_from<=k<suppress_from+15
        assert a.get('suppressed',False)==suppressed
        y=.25*yr-.525 if active and not suppressed else yr;""")
(ROOT/"check_ingress.py").write_text(p)
a=(FULL/"audit_case.py").read_text()
a=replace(a,"from audit_policy import verify as verify_policy","from common_clock import schedule\nfrom check_ingress import verify as verify_policy")
a=replace(a,"triggers,decision_ms=verify_policy(path,samples,actors,acts,vis,frames,arm,D,marker,probability,read(RUNS/'north-star-full-proprioception-forecast-dev-v1/models.json'))","""suppress_from=None
    if arm!='anchor':
        sch,p,k0=schedule(rid,arm,D)
        assert all(sch[a['tick']]==a['released'] for a in acts)
        suppress_from=k0 if arm=='pc' else None
    triggers,decision_ms=verify_policy(path,samples,actors,acts,vis,frames,'RSfull',D,marker,probability,read(RUNS/'north-star-full-proprioception-forecast-dev-v1/models.json'),suppress_from)""")
a=replace(a,"met.append(dict(i=i,motor_tick=at_tick,","met.append(dict(i=i,motor_tick=at_tick,truth_x=float(pix.mean()) if area else None,truth_area=area,detected_x=u[0] if u else None,")
(ROOT/"check_case.py").write_text(a)
