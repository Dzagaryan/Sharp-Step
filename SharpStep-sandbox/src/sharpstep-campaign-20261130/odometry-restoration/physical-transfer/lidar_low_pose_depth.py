from pathlib import Path
src=Path(__file__).with_name('lidar_depth.py')
s=src.read_text().replace('from physical_prior import *','from physical_prior import *\nfrom lidar_clock_audit import low_pose as lidar_world').replace("raw=raw[(raw!=0).any(1)]","raw=raw[np.linalg.norm(raw,axis=1)>.30]").replace("'lidar-results.json'","'lidar-low-pose-results.json'")
exec(compile(s,str(src),'exec'),{'__file__':str(src),'__name__':'__main__'})
