from pathlib import Path
import json
HERE=Path(__file__).resolve().parent
def main():
    report=json.loads((HERE/'results.json').read_text());cpu=json.loads((HERE/'cpu.json').read_text())
    levels={}
    for b in report['hdr']:
        row={}
        for group in ('hdr','photographs'):
            stats=report[group][b]['candidate_minus']
            row[group]={m:stats[m]['psnr'] for m in ('photon','fixed','light_only','wave_exact','nlm_ab_exact')}
        if b in cpu: row['cpu_p95_ms']=cpu[b]['p95']
        row['exact_bright_bypass']=int(b)>=10000
        levels[b]=row
    data=dict(domain='static source, calibrated Poisson photons plus 3-electron Gaussian read, quantized linear RGB; measured vs 10 HDR scenes and 5 LDR photographs',
        input='white_electrons is expected electrons at white in this exposure, not scene illuminance or an ISO number',
        levels=levels)
    (HERE/'portable/applicability.json').write_text(json.dumps(data,indent=1)+'\n')
if __name__=='__main__':main()
