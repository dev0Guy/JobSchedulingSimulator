/* Finish many schedules with one rule: start the waiting job with the highest
   priority that fits, on the fullest machine where it fits; if none fits, move
   one tick. Writes the final makespan of each schedule to out.
   L [n,J] lengths, U [n,J,R] and use [n,M,R,T] in percent, pri [n,J]. */
#include <stdlib.h>
void finish(int n,int J,int R,int M,int T,const long*L,const long*U,const long*use,const unsigned char*placed,
            const long*now,const long*end,const double*pri,long*out){
  int*w=malloc(J*sizeof*w); double*key=malloc(J*sizeof*key); long*load=malloc((size_t)M*R*T*sizeof*load);
  for(int s=0;s<n;s++){
    const long*l=L+(size_t)s*J,*u=U+(size_t)s*J*R; long t=now[s],e=end[s]; int left=0,h=0;
    for(int k=0;k<M*R*T;k++) load[k]=use[(size_t)s*M*R*T+k];
    for(int j=0;j<J;j++) if(!placed[(size_t)s*J+j]){                  /* insertion sort, highest first */
      double k=pri[(size_t)s*J+j]; int i=left++;
      while(i>0&&key[i-1]<k){key[i]=key[i-1];w[i]=w[i-1];i--;}
      key[i]=k;w[i]=j;
    }
    while(left){
      int kept=0;
      for(int i=0;i<left;i++){
        int j=w[i],best=-1; long most=-1;
        for(int m=0;m<M;m++){
          long sum=0; int ok=1;
          for(int r=0;r<R;r++){long x=load[(m*R+r)*T+h]; if(x+u[j*R+r]>100){ok=0;break;} sum+=x;}
          if(ok&&sum>most){most=sum;best=m;}
        }
        if(best<0){w[kept++]=j;continue;}
        for(int k=0;k<l[j];k++) for(int r=0;r<R;r++) load[(best*R+r)*T+(h+k)%T]+=u[j*R+r];
        if(t+l[j]>e) e=t+l[j];
      }
      left=kept;
      if(left){for(int k=0;k<M*R;k++) load[k*T+h]=0; h=(h+1)%T; t++;}
    }
    out[s]=e;
  }
  free(w);free(key);free(load);
}
