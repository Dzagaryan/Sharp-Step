import csv,json
from register import HERE
def main():
    src=json.loads((HERE/'summary.json').read_text());out=[]
    for stage,r in src.items():
        for budget,group in r['outcomes'].items():
            for policy,v in group.items():
                g=v['gain_vs_classic'];raw=v['gain_vs_raw']
                out.append(dict(stage=stage,extra_budget=budget,policy=policy,windows=v['n'],raw_failures=r['raw_failed'],
                    valid=v['valid'],added_accepted=v['added_accepted'],added_useful=v['added']['good'],
                    added_worse_than_zero=v['added']['worse'],added_wrong_sign=v['added']['wrong'],added_over5deg=v['added']['bad5'],
                    mean_error_deg=v['mean_error_equal_cluster'],median_error_deg=v['median'],p95_error_deg=v['p95'],
                    gain_vs_raw=raw['mean'],raw_ci_low=raw['ci95'][0],raw_ci_high=raw['ci95'][1],gain_vs_classic=g['mean'],
                    classic_ci_low=g['ci95'][0],classic_ci_high=g['ci95'][1],p50_total_ms=v['post_window_total_wall_ms'][1],
                    p95_total_ms=v['post_window_total_wall_ms'][2]))
    with (HERE/'comparisons.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,list(out[0]));w.writeheader();w.writerows(out)
if __name__=='__main__':main()
