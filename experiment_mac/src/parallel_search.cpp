// Part 2: exact vector search with OpenMP and OpenMP SIMD.
// The serial row scan and dimension-tiled layout follow the submitted Part 1 code.
// No approximation, pruning, quantization, or changed top-10 rule is used.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>
#include <omp.h>

#ifndef SEARCH_ENABLE_SIMD
#define SEARCH_ENABLE_SIMD 0
#endif

using Clock = std::chrono::steady_clock;
static double elapsed(Clock::time_point t) {
    return std::chrono::duration<double>(Clock::now() - t).count();
}

struct Options {
    std::size_t n=16384, d=384, q=8, b=64, k=10;
    std::uint64_t seed=42;
    int threads=1, reps=7;
    double min_ms=50.0;
    std::string method="row", fixture="random";
};

static std::size_t parse_size(const std::string& s) {
    if (s.empty() || s[0]=='-') throw std::runtime_error("expected nonnegative integer");
    std::size_t used=0;
    const auto x=std::stoull(s,&used);
    if (used!=s.size()) throw std::runtime_error("invalid integer: "+s);
    return static_cast<std::size_t>(x);
}

static Options parse(int argc, char** argv) {
    Options o;
    for (int i=1;i<argc;i++) {
        const std::string key=argv[i];
        if (key=="--help") {
            std::cout << "--method row|dim_tile|omp_query|omp_database|simd_tile|omp_query_simd|omp_database_simd\n"
                         "--n N --d D --q Q --b B --k K --seed S --threads T\n"
                         "--reps R --min-ms MS --fixture random|ties|signed\n";
            std::exit(0);
        }
        if (i+1==argc) throw std::runtime_error("missing value after "+key);
        const std::string v=argv[++i];
        if (key=="--method") o.method=v;
        else if (key=="--fixture") o.fixture=v;
        else if (key=="--n") o.n=parse_size(v);
        else if (key=="--d") o.d=parse_size(v);
        else if (key=="--q") o.q=parse_size(v);
        else if (key=="--b") o.b=parse_size(v);
        else if (key=="--k") o.k=parse_size(v);
        else if (key=="--seed") o.seed=std::stoull(v);
        else if (key=="--threads") o.threads=static_cast<int>(parse_size(v));
        else if (key=="--reps") o.reps=static_cast<int>(parse_size(v));
        else if (key=="--min-ms") o.min_ms=std::stod(v);
        else throw std::runtime_error("unknown option: "+key);
    }
    const std::vector<std::string> methods={"row","dim_tile","omp_query","omp_database","simd_tile","omp_query_simd","omp_database_simd"};
    if (std::find(methods.begin(),methods.end(),o.method)==methods.end()) throw std::runtime_error("unknown method: "+o.method);
    if (!o.n||!o.d||!o.q||!o.b||!o.k||o.k>o.n||o.threads<1||o.threads>256||o.reps<3||!std::isfinite(o.min_ms)||o.min_ms<1.0)
        throw std::runtime_error("invalid size, thread count, repetition count, or timing window");
    if (o.fixture!="random"&&o.fixture!="ties"&&o.fixture!="signed") throw std::runtime_error("unknown fixture");
#if !SEARCH_ENABLE_SIMD
    if (o.method=="simd_tile"||o.method=="omp_query_simd"||o.method=="omp_database_simd")
        throw std::runtime_error("SIMD method requires the SIMD-enabled executable");
#endif
    return o;
}

static std::uint64_t splitmix64(std::uint64_t& x) {
    std::uint64_t z=(x+=0x9e3779b97f4a7c15ULL);
    z=(z^(z>>30))*0xbf58476d1ce4e5b9ULL;
    z=(z^(z>>27))*0x94d049bb133111ebULL;
    return z^(z>>31);
}

static void make_vectors(std::vector<float>& out, std::size_t rows, std::size_t d,
                         std::uint64_t& state, const std::string& fixture, bool is_query) {
    for (std::size_t i=0;i<rows;i++) {
        double norm=0.0;
        for (std::size_t j=0;j<d;j++) {
            float v=static_cast<float>(splitmix64(state)>>40)*(1.0f/8388608.0f)-1.0f;
            if (fixture=="ties") v=(j==0?1.0f:0.0f);
            if (fixture=="signed") v=(j==0?(is_query?1.0f:(i%2?1.0f:-1.0f)):0.0f);
            out[i*d+j]=v;
            norm+=static_cast<double>(v)*v;
        }
        const double scale=1.0/std::sqrt(norm);
        for (std::size_t j=0;j<d;j++) out[i*d+j]=static_cast<float>(out[i*d+j]*scale);
    }
}

struct Item { float score; std::size_t id; };
static bool better(const Item& a,const Item& b) {
    return a.score>b.score || (a.score==b.score && a.id<b.id);
}

struct TopK {
    std::size_t k;
    std::vector<Item> h;
    explicit TopK(std::size_t count):k(count) { h.reserve(k); }
    void clear() { h.clear(); }
    void add(float score,std::size_t id) {
        const Item a{score,id};
        if (h.size()<k) { h.push_back(a); std::push_heap(h.begin(),h.end(),better); }
        else if (better(a,h.front())) { std::pop_heap(h.begin(),h.end(),better); h.back()=a; std::push_heap(h.begin(),h.end(),better); }
    }
    void finish() { std::sort(h.begin(),h.end(),better); }
};

struct Search {
    const Options& o;
    std::vector<float> x, queries, tile, scratch;
    std::vector<TopK> answer, partial;
    double conversion_ms=0.0;
    int actual_threads=1;
    std::size_t blocks;

    Search(const Options& opt,const std::vector<float>& db,const std::vector<float>& qs)
      :o(opt),x(db),queries(qs),blocks((o.n+o.b-1)/o.b) {
        for (std::size_t i=0;i<o.q;i++) answer.emplace_back(o.k);
        for (int t=0;t<o.threads;t++) partial.emplace_back(o.k);
        const bool needs_tile=(o.method=="dim_tile"||o.method=="simd_tile"||o.method=="omp_query_simd"||o.method=="omp_database_simd");
        if (needs_tile) {
            const auto t=Clock::now();
            tile.assign(blocks*o.b*o.d,0.0f);
            for (std::size_t base=0;base<o.n;base+=o.b) {
                const std::size_t len=std::min(o.b,o.n-base);
                for (std::size_t j=0;j<o.d;j++) for (std::size_t i=0;i<len;i++)
                    tile[(base/o.b)*o.b*o.d+j*o.b+i]=x[(base+i)*o.d+j];
            }
            conversion_ms=1000.0*elapsed(t);
        }
        scratch.assign(static_cast<std::size_t>(o.threads)*o.b,0.0f);
    }

    float dot_row(std::size_t qi,std::size_t vi) const {
        float s=0.0f;
        for (std::size_t j=0;j<o.d;j++) s+=queries[qi*o.d+j]*x[vi*o.d+j];
        return s;
    }

    void row_query(std::size_t qi,TopK& out) const {
        out.clear();
        for (std::size_t i=0;i<o.n;i++) out.add(dot_row(qi,i),i);
        out.finish();
    }

    void tile_query(std::size_t qi,TopK& out,float* score,bool use_simd) const {
        out.clear();
        for (std::size_t block=0;block<blocks;block++) {
            const std::size_t base=block*o.b, len=std::min(o.b,o.n-base);
            std::fill(score,score+len,0.0f);
            for (std::size_t j=0;j<o.d;j++) {
                const float qv=queries[qi*o.d+j];
                const float* column=tile.data()+block*o.b*o.d+j*o.b;
#if SEARCH_ENABLE_SIMD
                if (use_simd) {
                    // Explicit SIMD over independent candidates. Each candidate still accumulates dimensions in order.
                    #pragma omp simd
                    for (std::size_t i=0;i<len;i++) score[i]+=qv*column[i];
                } else
#else
                (void)use_simd;
#endif
                {
                    for (std::size_t i=0;i<len;i++) score[i]+=qv*column[i];
                }
            }
            for (std::size_t i=0;i<len;i++) out.add(score[i],base+i);
        }
        out.finish();
    }

    void merge_partials(TopK& out,std::vector<TopK>& partial) const {
        out.clear();
        for (auto& h:partial) for (const auto& item:h.h) out.add(item.score,item.id);
        out.finish();
    }

    void database_query(std::size_t qi,TopK& out,bool use_tile,bool use_simd) {
        for (auto& h:partial) h.clear();
        const std::size_t nblocks=use_tile?blocks:o.n;
        int team=1;
        // Mamun reused - comment: work is shared with an OpenMP parallel-for pattern from Week 5 Part 2 demos.
        // For this exact top-k task, each thread keeps a private top-k list; the lists are merged after the loop.
        #pragma omp parallel num_threads(o.threads) shared(team,partial)
        {
            const int tid=omp_get_thread_num();
            #pragma omp single
            team=omp_get_num_threads();
            if (use_tile) {
                #pragma omp for schedule(static)
                for (long long bb=0;bb<static_cast<long long>(nblocks);bb++) {
                    const std::size_t block=static_cast<std::size_t>(bb), base=block*o.b;
                    const std::size_t len=std::min(o.b,o.n-base);
                    float* score=scratch.data()+static_cast<std::size_t>(tid)*o.b;
                    std::fill(score,score+len,0.0f);
                    for (std::size_t j=0;j<o.d;j++) {
                        const float qv=queries[qi*o.d+j];
                        const float* column=tile.data()+block*o.b*o.d+j*o.b;
#if SEARCH_ENABLE_SIMD
                        if (use_simd) {
                            #pragma omp simd
                            for (std::size_t i=0;i<len;i++) score[i]+=qv*column[i];
                        } else
#else
                        (void)use_simd;
#endif
                        {
                            for (std::size_t i=0;i<len;i++) score[i]+=qv*column[i];
                        }
                    }
                    for (std::size_t i=0;i<len;i++) partial[tid].add(score[i],base+i);
                }
            } else {
                #pragma omp for schedule(static)
                for (long long ii=0;ii<static_cast<long long>(o.n);ii++) {
                    const auto i=static_cast<std::size_t>(ii);
                    partial[tid].add(dot_row(qi,i),i);
                }
            }
        }
        actual_threads=team;
        merge_partials(out,partial);
    }

    void run() {
        for (auto& h:answer) h.clear();
        actual_threads=1;
        if (o.method=="row") {
            for (std::size_t qi=0;qi<o.q;qi++) row_query(qi,answer[qi]);
        } else if (o.method=="dim_tile"||o.method=="simd_tile") {
            for (std::size_t qi=0;qi<o.q;qi++) tile_query(qi,answer[qi],scratch.data(),o.method=="simd_tile");
        } else if (o.method=="omp_query"||o.method=="omp_query_simd") {
            int team=1;
            const bool use_simd=(o.method=="omp_query_simd");
            // Mamun reused - comment: the parallel-for work-sharing form follows the Week 5 Part 2 loop demos.
            // Here each query is independent, so each worker writes only its own answer list.
            #pragma omp parallel num_threads(o.threads) shared(team)
            {
                const int tid=omp_get_thread_num();
                #pragma omp single
                team=omp_get_num_threads();
                #pragma omp for schedule(static)
                for (long long qq=0;qq<static_cast<long long>(o.q);qq++) {
                    const auto qi=static_cast<std::size_t>(qq);
                    float* score=scratch.data()+static_cast<std::size_t>(tid)*o.b;
                    if (use_simd) tile_query(qi,answer[qi],score,true);
                    else row_query(qi,answer[qi]);
                }
            }
            actual_threads=team;
        } else if (o.method=="omp_database"||o.method=="omp_database_simd") {
            const bool use_tile=(o.method=="omp_database_simd");
            const bool use_simd=use_tile;
            for (std::size_t qi=0;qi<o.q;qi++) database_query(qi,answer[qi],use_tile,use_simd);
        } else throw std::runtime_error("internal method dispatch error");
    }

    bool validate() const {
        for (std::size_t qi=0;qi<o.q;qi++) {
            TopK ref(o.k);
            for (std::size_t i=0;i<o.n;i++) ref.add(dot_row(qi,i),i);
            ref.finish();
            if (ref.h.size()!=answer[qi].h.size()) return false;
            for (std::size_t j=0;j<o.k;j++)
                if (ref.h[j].id!=answer[qi].h[j].id||ref.h[j].score!=answer[qi].h[j].score) return false;
        }
        return true;
    }
};

static double quantile(std::vector<double> v,double p) {
    std::sort(v.begin(),v.end());
    if (v.size()==1) return v[0];
    const double x=(v.size()-1)*p;
    const std::size_t i=static_cast<std::size_t>(x);
    return v[i]+(v[std::min(i+1,v.size()-1)]-v[i])*(x-i);
}

int main(int argc,char** argv) {
    try {
        const Options o=parse(argc,argv);
        omp_set_dynamic(0);
        omp_set_num_threads(o.threads);
        std::vector<float> x(o.n*o.d), q(o.q*o.d);
        std::uint64_t state=o.seed;
        make_vectors(x,o.n,o.d,state,o.fixture,false);
        make_vectors(q,o.q,o.d,state,o.fixture,true);
        Search s(o,x,q);
        s.run();
        if (!s.validate()) throw std::runtime_error("exact top-10 validation failed");
        s.run();
        // Calibrate window work using one completed run; keep setup and conversion outside timed windows.
        const auto t0=Clock::now(); s.run(); const double one=elapsed(t0);
        const int loops=std::max(1,static_cast<int>(std::ceil((o.min_ms/1000.0)/std::max(one,1e-9))));
        std::vector<double> samples;
        for (int rep=0;rep<o.reps;rep++) {
            const auto start=Clock::now();
            for (int i=0;i<loops;i++) s.run();
            samples.push_back(1000.0*elapsed(start)/loops);
        }
        s.run();
        if (!s.validate()) throw std::runtime_error("post-timing exact top-10 validation failed");
        const double med=quantile(samples,0.5);
        const double qps=1000.0*o.q/med;
        std::cout<<std::setprecision(10)
          <<"{\"status\":\"PASS\",\"method\":\""<<o.method
          <<"\",\"n\":"<<o.n<<",\"d\":"<<o.d<<",\"q\":"<<o.q<<",\"b\":"<<o.b
          <<",\"seed\":"<<o.seed<<",\"threads_requested\":"<<o.threads<<",\"threads_actual\":"<<s.actual_threads
          <<",\"reps\":"<<o.reps<<",\"loops_per_window\":"<<loops<<",\"median_ms\":"<<med
          <<",\"p25_ms\":"<<quantile(samples,0.25)<<",\"p75_ms\":"<<quantile(samples,0.75)
          <<",\"min_ms\":"<<*std::min_element(samples.begin(),samples.end())<<",\"max_ms\":"<<*std::max_element(samples.begin(),samples.end())
          <<",\"qps\":"<<qps<<",\"conversion_ms\":"<<s.conversion_ms
          <<",\"simd_build\":"<<(SEARCH_ENABLE_SIMD?"true":"false")<<",\"fixture\":\""<<o.fixture<<"\"}\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr<<"ERROR: "<<e.what()<<"\n";
        return 2;
    }
}
