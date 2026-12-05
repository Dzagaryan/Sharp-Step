import subprocess
from paths import H,RUN
p=RUN/'north-star-fast-turn-preview-optics-dev-v1/weighted_kernel.cpp'
s=p.read_text();f=(H/'marker_fragment.cpp').read_text()
assert s.count('static inline void add_pose')==1 and s.count(' double screen[3][4];')==1 and s.count('   int index=y*width+x;')==1
s=s.replace('static inline void add_pose',f+'\nstatic inline void add_pose').replace(' double screen[3][4];',' double board_screen[6][4];board_bounds(intrinsics,pos,rot,board_screen);\n double screen[3][4];').replace('   int index=y*width+x;','   paint_markers(x,y,pos,ray,best,board_screen,channels);\n   int index=y*width+x;')
(H/'native_marker.cpp').write_text(s)
subprocess.run(['c++','-O3','-mavx2','-ffp-contract=off','-shared','-fPIC','-std=c++17',str(H/'native_marker.cpp'),'-o',str(H/'native_marker.so')],check=True)
