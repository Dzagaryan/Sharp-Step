import csv,json
from common import HERE

def write_csv(name,rows):
    with (HERE/name).open('w',newline='') as f:
        writer=csv.DictWriter(f,list(rows[0]));writer.writeheader();writer.writerows(rows)

def unpack(kind,mode,chunk,arm,phase,s):
    row=dict(series=kind,mode=mode,chunk=chunk,method=arm,phase=phase,assigned=s['assigned'],sent=s['sent'],
             received_before_deadline=s['ontime'],last_early=s['effective_early'],last_updated=s['effective_update'],
             image_age_p95=(s['image_age_ms'] or [None]*4)[2])
    for name in ['direct','lidar','center']:
        v=s[name]
        for k in ['with_reference_ontime','timely_1','timely_2','chunks_with_truth','chunks_with_useful_1','source_frames']:
            row[name+'_'+k]=v[k]
        row[name+'_mean_px192']=v['mean']
        row[name+'_p95_px192']=(v['error_px192'] or [None]*4)[2]
        row[name+'_p95_yaw_error_rad_s']=(v['yaw_abs_rad_s'] or [None]*4)[2]
    return row

def main():
    endpoints=[];chunks=[];timing=[]
    for k in ['runs','isolated']:
        s=json.loads((HERE/(k+'-summary.json')).read_text())
        for mode,g in s.items():
            for arm,r in g['policy'].items():
                for phase,v in r.items():
                    endpoints.append(unpack(k,mode,'all',arm,phase,v))
            for chunk,a in g['chunks'].items():
                for arm,v in a.items():chunks.append(unpack(k,mode,chunk,arm,'effective',v))
            for field,qs in g['front'].items():
                if qs:timing.append(dict(series=k,mode=mode,field=field,min=qs[0],median=qs[1],p95=qs[2],max=qs[3]))
    write_csv('endpoints.csv',endpoints);write_csv('chunks.csv',chunks);write_csv('timing.csv',timing)
if __name__=='__main__':main()
