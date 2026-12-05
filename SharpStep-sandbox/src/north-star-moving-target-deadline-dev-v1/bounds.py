"""Частичная идентификация и интервал по независимым стартовым состояниям."""
from collections import Counter
from pathlib import Path
import json
from scipy.stats import beta

ROOT=Path(__file__).resolve().parent
def envelope(yes,no,unknown):
    n=yes+no+unknown;klo=yes;khi=yes+unknown
    lo=0. if klo==0 else float(beta.ppf(.025,klo,n-klo+1))
    hi=1. if khi==n else float(beta.ppf(.975,khi+1,n-khi))
    return dict(n=n,yes=yes,no=no,unknown=unknown,sample_bounds=[klo/n,khi/n],population_95_conservative=[lo,hi])
def build(result):
    cases=result['cases'];report={}
    for arm in ('base','lag1','lag2','omit'):
        labels=[]
        for c in cases.values():
            a=c['conditions'][arm]
            m=a['meas']
            if a['actual_tick'] is None or a['admission'] in ('superseded','withheld','unrecognized'):value='no'
            elif a['admission']!='applied_correct':value='unknown'
            elif m['peak_px'] is not None and m['peak_px']>4:value='no'
            elif m['support']!=10:value='unknown'
            else:value='yes'
            labels.append(value)
        q=Counter(labels);report[arm]=envelope(q['yes'],q['no'],q['unknown'])
    outcomes=[r['outcome'] for r in cases.values()]
    positive=sum(t in ('finite_applied','supersession_bound') for t in outcomes)
    no=sum(t=='not_identified_omission_passes' for t in outcomes)
    uncertain=len(cases)-positive-no
    report['nominal_with_finite_operational_opportunity']=envelope(positive,no,uncertain)
    # Без отдельного D_i отсутствие локального эффекта изъятия не определяет неограниченный индивидуальный срок.
    report['nominal_by_operational_deadline_including_unknowns']=envelope(positive,0,len(cases)-positive)
    direct=outcomes.count('finite_applied')
    report['nominal_by_unobserved_intrinsic_deadline']=envelope(direct,0,len(cases)-direct)
    labels=[]
    for case in cases.values():
        qs=[case['conditions'][a] for a in ('lag1','lag2') if case['conditions'][a]['actual_tick'] is not None]
        if any(q['admission']=='applied_correct' and q['meas']['support']==10 and q['meas']['decision']=='fail' for q in qs):
            labs='yes' if case['conditions']['base']['admission']=='applied_correct' and case['conditions']['base']['meas']['support']==10 else 'unknown'
        elif any(q['admission']!='applied_correct' or q['meas']['support']<10 for q in qs):labs='unknown'
        else:labs='no'
        labels.append(labs)
    ct=Counter(labels)
    report['finite_directly_late_applied_proven']=envelope(ct['yes'],ct['no'],ct['unknown'])
    return report
def main():
    old=json.loads((ROOT.parent/'north-star-continuous-correction-dev-v1/results.json').read_text())
    earlier=build(old)
    newp=ROOT/'results.json'
    out=dict(previous=earlier)
    if newp.exists():out['moving']=build(json.loads(newp.read_text()))
    (ROOT/'bounds.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
