import json
from register import HERE,PRE
from modules import write
def main():
    files=sorted((HERE/'results/calibration/calibration').glob('*.json'));assert len(files)==42
    checks=[];calls=[]
    for p in files:
        z=json.loads(p.read_text());old=json.loads((PRE/'results/calibration'/p.name).read_text())
        a=z['raw'];b=old['light']['1000']['raw']['strong']
        assert a['ok']==b['ok'] and abs(a['errors']['0.0']-b['errors']['0.0'])<1e-8,(p,a,b)
        checks.append(p.name)
        if not a['ok']:
            c=z['non_neural']['result'];d=z['neural']['result']
            calls.append(dict(window=p.name,frames=len(z['ids']),true_rotation=a['errors']['0.0'],
                   classic=c['ok'],classic_error=c['errors']['0.0'],neural=d['ok'],neural_error=d['errors']['0.0']))
    write(HERE/'gate.json',dict(matched_original_raw=len(checks),train_calls=calls,
          gate='activate third stage solely after raw-standard and raw-ORB/half-scale both fail',
          neural='task seed 841135, 1000, 8ms Go2 / 11ms ANYmal',
          no_ref_in_decision=True,selected_before_confirmation=True))
if __name__=='__main__':main()
