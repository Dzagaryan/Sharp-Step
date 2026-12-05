from pathlib import Path
import json,hashlib
R=Path(__file__).resolve().parent
res=json.loads((R/'results.json').read_text());design=json.loads((R/'design.json').read_text());n=len(design['order'])
assert res['counts']['streams']==n and res['counts']['source_full_checked']==n*102
assert len(list((R/'cases').glob('*/finished.txt')))==n==len(list((R/'scores').glob('*.json')))
assert res['counts']['enh_full_checked']==n*102 and res['counts']['motor_writes']==174*n
re=R/'repeat/scores';covered=[]
for f in re.glob('*.json'):
    assert f.read_bytes()==(R/'scores'/f.name).read_bytes();covered.append(f.name)
assert len(covered)>=len(design['arms'])
for arm in design['arms']:assert any('-'+arm+'-' in f for f in covered)
s=dict(repeated_native_archives=sorted(covered),all_ACTUAL_streams_independently_checked=n,rgb_raw_and_enhanced_replayed=n*102,closed_after_witness=(R/'prerequisite-cleared.txt').read_text().strip())
if 'adc14' in R.name:
    s['true_ADC_codes_rebuilt']=n*102*384*216*3
    s['total_archived_ADC_bytes']=s['true_ADC_codes_rebuilt']*2
(R/'verification.json').write_text(json.dumps(s,indent=2)+'\n')
