#include "../north-star-wide-adc-servo-integration-dev-v1/moving.cpp"
// A separate camera pose and collider pose for every row and exposure quadrature point.
extern "C" void rows(int lo,int hi,int h,int w,int n,int tile,const double* lens,
 const double* p,const double* r,const double* bounds,const double* boxes,const unsigned char* atlas,double* sum){
 for(int y=lo;y<hi;y++)for(int j=0;j<n;j++){
   int i=y*n+j;
   add_pose(y,y+1,h,w,lens,p+3*i,r+9*i,bounds,boxes+18*i,atlas,tile,sum,1.);
 }
}
