// Reuse the archived Part 2 kernels without editing their arithmetic or top-k rule.
#define main archived_part2_main
#include "../../experiment_mac/src/parallel_search.cpp"
#undef main
#include <memory>
#include <cstring>
struct Kernel {
    Options o;
    std::unique_ptr<Search> search;
    Kernel(size_t n,size_t d,size_t q,size_t b,size_t k,int t,const char* method,const float* x,const float* qs) {
        o.n=n;o.d=d;o.q=q;o.b=b;o.k=std::min(n,k);o.threads=t;o.method=method;
        omp_set_dynamic(0);omp_set_num_threads(t);
        search=std::make_unique<Search>(o,std::vector<float>(x,x+n*d),std::vector<float>(qs,qs+q*d));
    }
};
extern "C" {
void hoc_generate(float* out,size_t n,size_t d,uint64_t seed,int fixture,int is_query){
    std::vector<float> v(n*d);std::string f=fixture==1?"ties":fixture==2?"signed":"random";
    make_vectors(v,n,d,seed,f,is_query);std::copy(v.begin(),v.end(),out);
}
void* hoc_create(size_t n,size_t d,size_t q,size_t b,size_t k,int t,const char* method,const float* x,const float* qs) {
    try{return new Kernel(n,d,q,b,k,t,method,x,qs);}catch(...){return nullptr;}
}
void hoc_queries(void* ptr,const float* qs){auto& s=*static_cast<Kernel*>(ptr)->search;std::copy(qs,qs+s.queries.size(),s.queries.begin());}
void hoc_run(void* ptr){static_cast<Kernel*>(ptr)->search->run();}
double hoc_conversion(void* ptr){return static_cast<Kernel*>(ptr)->search->conversion_ms;}
int hoc_threads(void* ptr){return static_cast<Kernel*>(ptr)->search->actual_threads;}
void hoc_answers(void* ptr,float* scores,uint64_t* ids,size_t global_k,uint64_t offset){
    auto& s=*static_cast<Kernel*>(ptr)->search;
    std::fill(scores,scores+s.o.q*global_k,-std::numeric_limits<float>::infinity());std::fill(ids,ids+s.o.q*global_k,UINT64_MAX);
    for(size_t q=0;q<s.o.q;q++)for(size_t j=0;j<s.answer[q].h.size();j++){scores[q*global_k+j]=s.answer[q].h[j].score;ids[q*global_k+j]=s.answer[q].h[j].id+offset;}
}
void hoc_destroy(void* ptr){delete static_cast<Kernel*>(ptr);}
}
