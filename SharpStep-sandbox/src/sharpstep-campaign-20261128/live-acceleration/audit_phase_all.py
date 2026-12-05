"""Rescore all split trials and verify every selected buffer and host/native actuator clock."""
import json
from phase_report import HERE,phase
def run():
    arms={'phase-a':['Photon','Always','Phase'],'phase-b':['Photon','Always','Phase'],
          'new-wave':['Phase','Photon'],'new-uneven':['Phase','Photon'],'safe-normal':['Phase'],
          'safe-exit':['Phase'],'safe-start-exit':['Phase']}
    tables={}
    for fd,methods in arms.items():
        result={m:phase(fd,m) for m in methods}
        assert all(r['applied']==36 for r in result.values())
        (HERE/fd/'phase-summary.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
        tables[fd]={m:{k:r[k] for k in ['applied','within','all_application_p95_ms','host_all_p95_ms','foreground_p95_ms',
              'selected','actual_change_in_yaw_vs_same_photon','mean_gain_vs_paired_photon_applied_db','submissions','choices']}
             for m,r in result.items()}
    (HERE/'arbitration-results.json').write_text(json.dumps(tables,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':run()
