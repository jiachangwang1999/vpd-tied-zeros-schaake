// 50 members. Sort ascending, assign the common calibrated sample, accumulate block sums and wet bitsets.
#include <stdint.h>
#include <math.h>
#ifdef _WIN32
#define EXPORT __declspec(dllexport)
#else
#define EXPORT __attribute__((visibility("default")))
#endif
static void ranks(double *key,int *idx,int n){
 for(int j=1;j<n;j++){
  int v=idx[j],l=j;double x=key[v];
  while(l>0 && key[idx[l-1]]>x){idx[l]=idx[l-1];l--;}
  idx[l]=v;
 }
}
EXPORT void shuf(int N,int B,int *nb,int *bid,float*T,float*V,double*noise,float*Y,double*out,uint64_t*masks,double*obs,double*scores){
 for(int i=0;i<N;i++){
  int ix[50],nt=0,ww[4]={0};
  double key[50],u[50],rnd[50];uint64_t dry=0;
  float a[4][50];
  int b=bid[i];
  for(int j=0;j<50;j++){
   int l=N*j+i;
   double r=noise[l];rnd[j]=r;key[j]=T[l]>0?(double)T[l]+r*1e-9:r*1e-9;
   ix[j]=j;
   if(T[l]==0){dry|=1ULL<<j;nt++;}
   for(int d=0;d<4;d++){
    float v=Y[d*N*50+l];if(v<=0)continue;
    int z=ww[d]++;
    while(z && a[d][z-1]>v){a[d][z]=a[d][z-1];z--;}a[d][z]=v;
   }
  }
  masks[6*N+i]=dry;
  if(!(ww[0]+ww[1]+ww[2]+ww[3]))continue;
  ranks(key,ix,50);
  for(int d=0;d<6;d++){
   int id=d<4?d:3,w=ww[id];
   if(!w)continue;
   if(d>=4&&nt>50-w){
    for(int l=0;l<nt;l++){
     int j=ix[l];double q=0;
     if(d==4){for(int v=0;v<8;v++){int cell=nb[i*8+v];if(cell>=0)q+=T[j*N+cell];}}
     else q=-V[j*N+i];
     u[j]=q+1e-9*rnd[j];
    }
    ranks(u,ix,nt);
   }
   uint64_t mask=0;
   for(int l=0;l<w;l++){
    int j=ix[50-w+l];mask|=1ULL<<j;
    if(b>=0)out[(d*B+b)*50+j]+=a[id][l];
   }
   masks[d*N+i]=mask;
   if(d<4){
    double sc=(50-w)*obs[i]/50.;
    for(int l=0;l<w;l++){double x=a[id][l];sc+=fabs(x-obs[i])/50.-x*(2*(50-w+l)-49)/2450.;}
    scores[d*N+i]=sc;
   }
  }
 }
}
EXPORT void iso(int N,int *nb,uint64_t*masks,uint64_t*alone){
 for(int i=0;i<N;i++){
  uint64_t v=masks[i];if(!v)continue;
  for(int j=0;j<8;j++){int k=nb[i*8+j];if(k>=0)v&=~masks[k];}
  alone[i]=v;
 }
}
