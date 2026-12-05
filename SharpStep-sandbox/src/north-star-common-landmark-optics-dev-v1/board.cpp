#include <algorithm>
#include <cmath>
#include <cstdint>

// Input scene carries optical-axis Z. Surface IDs and linear RGB are updated at the same hit.
extern "C" int intersect_board(int height, int width, const double *K, const double *position,
    const double *rotation, const double *center, const double *right, const double *up,
    const double *normal, double hw, double hh, const uint8_t *texture, int tw, int th,
    float *image, float *depth, uint8_t *ids) {
    double dn=0, du=0, dv=0, n[3]={}, u[3]={}, v[3]={};
    for (int k=0;k<3;k++) {
        double offset=center[k]-position[k];
        dn+=normal[k]*offset;du-=right[k]*offset;dv-=up[k]*offset;
        for (int j=0;j<3;j++) {
            n[j]+=normal[k]*rotation[3*k+j];
            u[j]+=right[k]*rotation[3*k+j];
            v[j]+=up[k]*rotation[3*k+j];
        }
    }
    int count=0;
    for (int y=0;y<height;y++) {
        double zz=(K[3]-y)/K[1];
        for (int x=0;x<width;x++) {
            double yy=(K[2]-x)/K[0],den=n[0]+n[1]*yy+n[2]*zz;
            if (std::abs(den)<1e-12) continue;
            double z=dn/den;int i=width*y+x;
            if (z<=0 || z>=depth[i]) continue;
            double local_u=du+z*(u[0]+u[1]*yy+u[2]*zz);
            double local_v=dv+z*(v[0]+v[1]*yy+v[2]*zz);
            if (std::abs(local_u)>hw || std::abs(local_v)>hh) continue;
            double tx=(local_u/(2*hw)+.5)*(tw-1),ty=(.5-local_v/(2*hh))*(th-1);
            int x0=std::clamp((int)std::floor(tx),0,tw-1),y0=std::clamp((int)std::floor(ty),0,th-1);
            int x1=std::min(x0+1,tw-1),y1=std::min(y0+1,th-1);
            double fx=tx-x0,fy=ty-y0;
            for (int c=0;c<3;c++) {
                double a=texture[(y0*tw+x0)*3+c],b=texture[(y0*tw+x1)*3+c];
                double e=texture[(y1*tw+x0)*3+c],f=texture[(y1*tw+x1)*3+c];
                double upper=a+fx*(b-a),lower=e+fx*(f-e);
                image[i*3+c]=(upper+fy*(lower-upper))/255.;
            }
            depth[i]=z;ids[i]=7;count++;
        }
    }
    return count;
}
