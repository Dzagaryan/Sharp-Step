"""Recompute the independent surface reference after removing all returns within 0.30 m of the LiDAR."""
from pathlib import Path
src=Path(__file__).with_name('lidar_depth.py')
s=src.read_text().replace("raw=raw[(raw!=0).any(1)]","raw=raw[np.linalg.norm(raw,axis=1)>.30]").replace("'lidar-results.json'","'lidar-range-results.json'")
exec(compile(s,str(src),'exec'),{'__name__':'__main__','__file__':str(src)})
