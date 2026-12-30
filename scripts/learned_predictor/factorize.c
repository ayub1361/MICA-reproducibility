/* Matrix factorisation by SGD on the training split. usage: fact mode k lr reg epochs frac out
   mode mf : biased MF, squared loss.  mode bpr : BPR-Opt, uniform negatives, item bias.
   frac < 1: train on the first frac of the rows (date order) and validate on the rest. */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <stdint.h>
static uint64_t s=88172645463325252ULL; static inline uint64_t rn(){s^=s<<13;s^=s>>7;s^=s<<17;return s;}
static void*rd(const char*f,long*n){FILE*p=fopen(f,"rb");fseek(p,0,2);long b=ftell(p);rewind(p);void*x=malloc(b);if(fread(x,1,b,p)!=b)exit(1);fclose(p);*n=b/4;return x;}
int main(int c,char**v){int bpr=!strcmp(v[1],"bpr");int k=atoi(v[2]);float lr=atof(v[3]),reg=atof(v[4]);int E=atoi(v[5]);double fr=atof(v[6]);
long n;int*u=rd("u.bin",&n),*it=rd("i.bin",&n);float*r=rd("r.bin",&n);int U=0,I=0;for(long j=0;j<n;j++){if(u[j]>=U)U=u[j]+1;if(it[j]>=I)I=it[j]+1;}
long N=fr*n;float*P=malloc(4L*U*k),*Q=malloc(4L*I*k),*bu=calloc(U,4),*bi=calloc(I,4);
for(long j=0;j<(long)U*k;j++)P[j]=((rn()%20001)/10000.0-1)*0.1/sqrt(k)*3;for(long j=0;j<(long)I*k;j++)Q[j]=((rn()%20001)/10000.0-1)*0.1/sqrt(k)*3;
double mu=0;for(long j=0;j<N;j++)mu+=r[j];mu/=N;int*perm=malloc(4*N);for(long j=0;j<N;j++)perm[j]=j;
char*su=calloc(U,1),*si=calloc(I,1);for(long j=0;j<N;j++){su[u[j]]=1;si[it[j]]=1;}
for(int e=0;e<E;e++){for(long j=N-1;j>0;j--){long q=rn()%(j+1);int t=perm[j];perm[j]=perm[q];perm[q]=t;}
 float l=lr*(1-0.9*e/(E>1?E-1:1));
 for(long a=0;a<N;a++){long j=perm[a];float*p=P+(long)u[j]*k,*q=Q+(long)it[j]*k;
  if(!bpr){float x=mu+bu[u[j]]+bi[it[j]];for(int d=0;d<k;d++)x+=p[d]*q[d];float g=r[j]-x;bu[u[j]]+=l*(g-reg*bu[u[j]]);bi[it[j]]+=l*(g-reg*bi[it[j]]);
   for(int d=0;d<k;d++){float pd=p[d];p[d]+=l*(g*q[d]-reg*pd);q[d]+=l*(g*pd-reg*q[d]);}}
  else{int m=rn()%I;if(m==it[j])continue;float*w=Q+(long)m*k;float x=bi[it[j]]-bi[m];for(int d=0;d<k;d++)x+=p[d]*(q[d]-w[d]);float g=1/(1+expf(x));
   bi[it[j]]+=l*(g-reg*bi[it[j]]);bi[m]+=l*(-g-reg*bi[m]);for(int d=0;d<k;d++){float pd=p[d],df=q[d]-w[d];p[d]+=l*(g*df-reg*pd);q[d]+=l*(g*pd-reg*q[d]);w[d]+=l*(-g*pd-reg*w[d]);}}}
 if(fr<1&&(e==E-1||e%5==4)){double S=0,B=0;long M=0;for(long j=N;j<n;j++){if(!su[u[j]]||!si[it[j]])continue;float*p=P+(long)u[j]*k,*q=Q+(long)it[j]*k;double x=bi[it[j]];for(int d=0;d<k;d++)x+=p[d]*q[d];
   if(!bpr){x+=mu+bu[u[j]];x=x<1?1:x>5?5:x;S+=(x-r[j])*(x-r[j]);double y=mu+bu[u[j]]+bi[it[j]];y=y>5?5:y<1?1:y;B+=(y-r[j])*(y-r[j]);}
   else{int m=rn()%I;float*w=Q+(long)m*k;double y=bi[m];for(int d=0;d<k;d++)y+=p[d]*w[d];S+=x>y;}M++;}
  if(bpr)printf("%s k%d lr%g reg%g ep%d val AUC %.4f (n=%ld)\n",v[1],k,lr,reg,e+1,S/M,M);else printf("%s k%d lr%g reg%g ep%d val RMSE %.4f (biases inside the model only %.4f) n=%ld\n",v[1],k,lr,reg,e+1,sqrt(S/M),sqrt(B/M),M);fflush(stdout);}}
if(c>7){FILE*f=fopen(v[7],"wb");float h[4]={U,I,k,mu};fwrite(h,4,4,f);fwrite(bu,4,U,f);fwrite(bi,4,I,f);fwrite(P,4,(long)U*k,f);fwrite(Q,4,(long)I*k,f);fclose(f);}
return 0;}
