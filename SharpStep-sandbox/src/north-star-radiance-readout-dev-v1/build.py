"""Compile the sealed production AVX2 painter with a row range and additive output."""
import hashlib
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
original = HERE.parent / "north-star-wall-clock-v1/scene_avx2_gather.cpp"
text = original.read_bytes()
assert hashlib.sha256(text).hexdigest() == "91fe4b19f74c305c5ff88ca1efc8bc41f3d2fd404a0c05e2af1b5e7d3a30a8e7"
code = text.decode()
old = '''extern "C" void scene_image(int height,int width,const double* intrinsics,const double* pos,const double* rot,
 const double* bounds,const double* boxes,const unsigned char* texture,int tile,float* rgb,float* depth,unsigned char* ids){'''
new = '''static inline void add_pose(int first,int end,int height,int width,const double* intrinsics,const double* pos,const double* rot,
 const double* bounds,const double* boxes,const unsigned char* texture,int tile,double* summed){'''
old_output = '''   for(int j=0;j<4;j++)for(int k=0;k<3;k++)rgb[(index+j)*3+k]=channels[k][j];
   _mm_storeu_ps(depth+index,_mm256_cvtpd_ps(best));
   alignas(16) int obj[4];_mm_store_si128(reinterpret_cast<__m128i*>(obj),objects);
   for(int j=0;j<4;j++)ids[index+j]=static_cast<unsigned char>(obj[j]);'''
for a,b in [(old,new),('for(int y=0;y<height;y++){','for(int y=first;y<end;y++){'),
            (old_output,'''   for(int j=0;j<4;j++)for(int k=0;k<3;k++)summed[(index+j)*3+k]+=static_cast<double>(channels[k][j]);''')]:
    assert code.count(a)==1
    code=code.replace(a,b)
code += '''
extern "C" void add_group(int first, int end, int height, int width,
                         int n, int tile, const double* intrinsics,
                         const double* positions, const double* rotations,
                         const double* bounds, const double* boxes,
                         const unsigned char* go, const unsigned char* stop,
                         const unsigned char* material, double* summed) {
    for (int i=0; i<n; ++i) {
        add_pose(first, end, height, width, intrinsics, positions+3*i,
                 rotations+9*i, bounds, boxes, material[i]?stop:go, tile, summed);
    }
}
'''
src = HERE / "strip_kernel.cpp"
src.write_text(code)
subprocess.run(["g++","-O3","-mavx2","-ffp-contract=off","-std=c++17","-shared","-fPIC",
                str(src),"-o",str(HERE/"libslice.so")],check=True)
