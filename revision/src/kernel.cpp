// Revision: controlled layout/SIMD comparison with identical arithmetic.
// Reuse the submitted generator and TopK; keep archived evidence unchanged.
#define main archived_part2_main
#include "../../experiment_mac/src/parallel_search.cpp"
#undef main
#include <cstring>
#include <array>
using V4 = float __attribute__((vector_size(16)));
struct Revised {
 size_t n,d,q,b,k,blocks; int threads,layout,simd,division,metric,actual=1;
 std::vector<float> x,z,query,scores;
 std::vector<TopK> out,part;
 double construction=0; std::array<double,4> phase{};
 Revised(size_t N,size_t D,size_t Q,size_t B,size_t K,int T,int L,int S,int A,int M,const float* X,const float* Y):
 n(N),d(D),q(Q),b(B),k(std::min(N,K)),blocks((N+B-1)/B),threads(T),layout(L),simd(S),division(A),metric(M),x(X,X+N*D),query(Y,Y+Q*D),scores(N*Q) {
  if(!d||!q||!b||T<1||!K)throw std::runtime_error("invalid kernel arguments");
  for(size_t i=0;i<q;i++)out.emplace_back(k);
  for(size_t i=0;i<q*size_t(T);i++)part.emplace_back(k);
  omp_set_dynamic(0);
  auto st=Clock::now();
  if(layout){z.assign(blocks*b*d,0);for(size_t bb=0;bb<blocks;bb++)for(size_t j=0;j<d;j++)for(size_t i=0;i<std::min(b,n-bb*b);i++)z[(bb*d+j)*b+i]=x[(bb*b+i)*d+j];}
  construction=elapsed(st);
 }
 inline float value(size_t bb,size_t j,size_t i)const{return layout?z[(bb*d+j)*b+i]:x[(bb*b+i)*d+j];}
 void block(size_t qi,size_t bb){
  const size_t base=bb*b,len=std::min(b,n-base);float* dst=scores.data()+qi*n+base;
  const float* y=query.data()+qi*d;
  if(!layout&&!simd){
   for(size_t i=0;i<len;i++){float s=0;for(size_t j=0;j<d;j++){float a=x[(base+i)*d+j];if(metric){float t=a-y[j];s-=t*t;}else s+=a*y[j];}dst[i]=s;}return;
  }
  std::fill(dst,dst+len,0.0f);
  if(simd){
   size_t i=0;for(;i+4<=len;i+=4){V4 s={0,0,0,0};for(size_t j=0;j<d;j++){
    V4 a;if(layout)std::memcpy(&a,z.data()+(bb*d+j)*b+i,16);else a=V4{value(bb,j,i),value(bb,j,i+1),value(bb,j,i+2),value(bb,j,i+3)};
    V4 yv={y[j],y[j],y[j],y[j]};if(metric){V4 t=a-yv;s-=t*t;}else s+=a*yv;
   }std::memcpy(dst+i,&s,16);}
   for(;i<len;i++){float s=0;for(size_t j=0;j<d;j++){float a=value(bb,j,i);if(metric){float t=a-y[j];s-=t*t;}else s+=a*y[j];}dst[i]=s;}
  }else{
   for(size_t j=0;j<d;j++)for(size_t i=0;i<len;i++){float a=value(bb,j,i);if(metric){float t=a-y[j];dst[i]-=t*t;}else dst[i]+=a*y[j];}
  }
 }
 void run(){
  phase.fill(0);std::vector<double> work(threads,0);
  auto start=Clock::now();
  // Mamun reused - comment: the original project used the course parallel-work-sharing pattern.
  // This revision partitions ranges explicitly and records active work separately from team overhead.
  #pragma omp parallel num_threads(threads)
  {
   int tid=omp_get_thread_num(),nt=omp_get_num_threads();
   if(tid==0)actual=nt;
   auto t=Clock::now();
   if(division==0){for(size_t qi=tid;qi<q;qi+=nt)for(size_t bb=0;bb<blocks;bb++)block(qi,bb);}
   else {size_t lo=blocks*tid/nt,hi=blocks*(tid+1)/nt;for(size_t qi=0;qi<q;qi++)for(size_t bb=lo;bb<hi;bb++)block(qi,bb);}
   work[tid]=elapsed(t);
  }
  phase[0]=*std::max_element(work.begin(),work.end());phase[2]+=std::max(0.0,elapsed(start)-phase[0]);
  std::fill(work.begin(),work.end(),0);start=Clock::now();
  #pragma omp parallel num_threads(threads)
  {
   int tid=omp_get_thread_num(),nt=omp_get_num_threads();auto t=Clock::now();
   if(division==0){for(size_t qi=tid;qi<q;qi+=nt){auto& h=out[qi];h.clear();for(size_t i=0;i<n;i++)h.add(scores[qi*n+i],i);h.finish();}}
   else {size_t lo=n*tid/nt,hi=n*(tid+1)/nt;for(size_t qi=0;qi<q;qi++){auto& h=part[qi*threads+tid];h.clear();for(size_t i=lo;i<hi;i++)h.add(scores[qi*n+i],i);h.finish();}}
   work[tid]=elapsed(t);
  }
  phase[1]=*std::max_element(work.begin(),work.end());phase[2]+=std::max(0.0,elapsed(start)-phase[1]);
  start=Clock::now();if(division){for(size_t qi=0;qi<q;qi++){auto& h=out[qi];h.clear();for(int t=0;t<actual;t++)for(auto a:part[qi*threads+t].h)h.add(a.score,a.id);h.finish();}}
  phase[3]=elapsed(start);
 }
};
extern "C" {
void rv_generate(float* out,size_t n,size_t d,uint64_t seed,int fixture,int query){std::vector<float> a(n*d);make_vectors(a,n,d,seed,fixture==1?"ties":fixture==2?"signed":"random",query);std::copy(a.begin(),a.end(),out);}
void* rv_create(size_t n,size_t d,size_t q,size_t b,size_t k,int t,int l,int s,int a,int m,const float* x,const float* y){try{return new Revised(n,d,q,b,k,t,l,s,a,m,x,y);}catch(...){return nullptr;}}
void rv_query(void* p,const float* y){auto& r=*static_cast<Revised*>(p);std::copy(y,y+r.q*r.d,r.query.begin());}
void rv_run(void* p){static_cast<Revised*>(p)->run();}
void rv_phases(void* p,double* a){auto& r=*static_cast<Revised*>(p);std::copy(r.phase.begin(),r.phase.end(),a);}
double rv_layout(void* p){return static_cast<Revised*>(p)->construction;}
int rv_threads(void* p){return static_cast<Revised*>(p)->actual;}
void rv_answers(void* p,float* scores,uint64_t* ids,size_t K,uint64_t offset){auto& r=*static_cast<Revised*>(p);std::fill(scores,scores+r.q*K,-std::numeric_limits<float>::infinity());std::fill(ids,ids+r.q*K,UINT64_MAX);for(size_t q=0;q<r.q;q++)for(size_t j=0;j<r.out[q].h.size();j++){auto a=r.out[q].h[j];scores[q*K+j]=a.score;ids[q*K+j]=a.id+offset;}}
void rv_destroy(void* p){delete static_cast<Revised*>(p);}
}
