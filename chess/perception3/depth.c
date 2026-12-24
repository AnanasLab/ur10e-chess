#include <math.h>
void raster(int w,int h,int n,double *p,float *depth,int *face){
 for(int t=0;t<n;t++,p+=9){
  double a=p[0],b=p[1],c=p[3],d=p[4],e=p[6],f=p[7];
  double det=(d-f)*(a-e)+(e-c)*(b-f);
  if(fabs(det)<1e-10)continue;
  int x0=fmax(0,ceil(fmin(a,fmin(c,e)))),x1=fmin(w-1,floor(fmax(a,fmax(c,e))));
  int y0=fmax(0,ceil(fmin(b,fmin(d,f)))),y1=fmin(h-1,floor(fmax(b,fmax(d,f))));
  for(int y=y0;y<=y1;y++)for(int x=x0;x<=x1;x++){
   double u=((d-f)*(x-e)+(e-c)*(y-f))/det,v=((f-b)*(x-e)+(a-e)*(y-f))/det,s=1-u-v;
   if(fmin(u,fmin(v,s)) < -1e-8)continue;
   float z=1/(u/p[2]+v/p[5]+s/p[8]);
   int i=y*w+x;
   if(z<depth[i]){depth[i]=z;face[i]=t;}
  }
 }
}
