import time
from pathlib import Path
def snapshot():
    stats={}
    for row in Path('/proc/stat').read_text().splitlines():
        key,*v=row.split()
        if key.startswith('cpu') and key!='cpu':stats[key]=list(map(int,v))
    pressure=Path('/proc/pressure/cpu')
    return dict(monotonic_s=time.monotonic(),cpus=stats,loadavg=Path('/proc/loadavg').read_text().strip(),cpu_pressure=pressure.read_text().strip() if pressure.exists() else None)
