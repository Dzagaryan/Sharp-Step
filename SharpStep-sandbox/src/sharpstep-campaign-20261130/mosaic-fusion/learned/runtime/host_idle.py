from pathlib import Path
import time,os,json,datetime
def sample():
    out={}
    for line in Path('/proc/stat').read_text().splitlines():
        p=line.split()
        if p[0].startswith('cpu') and p[0][3:].isdigit():out[p[0]]=list(map(int,p[1:9]))
    return out
if __name__=='__main__':
    a=sample();start=time.time();time.sleep(5);b=sample()
    out={k:round(100*(1-(b[k][3]-v[3])/max(1,sum(b[k])-sum(v))),1) for k,v in a.items()}
    f=Path(__file__).with_name('idle-'+str(int(start))+'.json')
    f.write_text(json.dumps(dict(utc=datetime.datetime.fromtimestamp(start,datetime.timezone.utc).isoformat(),duration_s=time.time()-start,host_1_5_15=os.getloadavg(),busy_pct=out),indent=1)+'\n');print(out)
