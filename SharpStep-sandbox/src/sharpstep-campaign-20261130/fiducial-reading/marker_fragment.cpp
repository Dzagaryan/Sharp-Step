// Static opaque matte planar printing in the native scene's local coordinates.
// params for each board: center, right, down, normal, measured physical side, black, white.
static thread_local int num_boards=0;
static thread_local const double* boards=nullptr;
static thread_local const uint8_t* art=nullptr;
extern "C" void set_boards(int n,const double* b,const uint8_t* p){num_boards=n;boards=b;art=p;}
static inline double dot3(const double*a,const double*b){return a[0]*b[0]+a[1]*b[1]+a[2]*b[2];}
static inline void board_bounds(const double* lens,const double* pos,const double* rot,double box[6][4]){
 for(int i=0;i<num_boards;i++){
  const double*b=boards+15*i;double *o=box[i];o[0]=1e8;o[1]=-1e8;o[2]=1e8;o[3]=-1e8;
  for(int x:{-1,1})for(int y:{-1,1}){double d[3];for(int k=0;k<3;k++)d[k]=b[k]-pos[k]+b[12]*.625*(x*b[3+k]+y*b[6+k]);
   double f=d[0]*rot[0]+d[1]*rot[3]+d[2]*rot[6];if(f<=.01){o[0]=-1e6;o[1]=1e6;o[2]=-1e6;o[3]=1e6;continue;}
   double u=lens[2]-lens[0]*(d[0]*rot[1]+d[1]*rot[4]+d[2]*rot[7])/f;
   double v=lens[3]-lens[1]*(d[0]*rot[2]+d[1]*rot[5]+d[2]*rot[8])/f;
   o[0]=std::min(o[0],u-1);o[1]=std::max(o[1],u+1);o[2]=std::min(o[2],v-1);o[3]=std::max(o[3],v+1);
  }
 }
}
static inline void paint_markers(int x,int y,const double* pos,Vec ray[3],Vec best,double bounds[6][4],float channels[3][4]){
 for(int i=0;i<num_boards;i++){
  const double *edge=bounds[i];if(x+3<edge[0]||x>edge[1]||y<edge[2]||y>edge[3])continue;
  const double*b=boards+15*i,*normal=b+9;double d[3]={b[0]-pos[0],b[1]-pos[1],b[2]-pos[2]};
  alignas(32) double rays[3][4],depth[4];for(int k=0;k<3;k++)_mm256_store_pd(rays[k],ray[k]);_mm256_store_pd(depth,best);
  for(int j=0;j<4;j++){
   double r[3]={rays[0][j],rays[1][j],rays[2][j]};double den=dot3(r,normal);if(den<=1e-10)continue;
   double t=dot3(d,normal)/den;if(t<=0||t>=depth[j])continue;
   double v[3];for(int k=0;k<3;k++)v[k]=t*r[k]-d[k];
   int a=int(std::floor(5.+8*dot3(v,b+3)/b[12])),c=int(std::floor(5.+8*dot3(v,b+6)/b[12]));if(a<0||c<0||a>=10||c>=10)continue;
   float shade=art[100*i+10*c+a]?b[14]:b[13];for(int k=0;k<3;k++)channels[k][j]=shade;
   depth[j]=t;
  }
  best=_mm256_load_pd(depth);
 }
}
