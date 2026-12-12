// Sparse interaction history on a shared directed node space. No feature uses the
// numerical ID, candidate position, current edge weight, or current bucket contents.
#include <pybind11/numpy.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <random>
#include <stdexcept>
#include <unordered_map>
#include <vector>
#include <immintrin.h>

namespace py = pybind11;
using namespace std;
template <typename T> using Input = py::array_t<T, py::array::c_style>;
using I = Input<int>;
using Rows = Input<int64_t>;
using W = Input<float>;

enum Task { Review, Coin, Flight };
inline uint64_t key(int u, int v) { return uint64_t(u)<<32 | unsigned(v); }
inline float L(int n) { return log1pf(float(max(n,0))); }
inline float age(int t, int s) { return s < 0 ? 0.f : L(t-s); }
inline float frac(int n, int d) { return float(n)/max(1,d); }
inline int day(int t) { return (t+43200)/86400; }

// Fixed earlier prefix acts as the training-neighbor pool. Exclude every current
// positive, even if it is not one of the sampled training queries.
void sample(I events, Rows rows, int cut, int n, int lo, int hi, I ids) {
    auto e=events.unchecked<2>();
    auto r=rows.unchecked<1>();
    auto y=ids.mutable_unchecked<2>();
    int k=int(y.shape(1))-1;
    if(e.shape(1)!=3 || y.shape(0)!=r.shape(0) || k<1 || cut<1 || cut>=e.shape(0) ||
       n<1 || lo<0 || hi>=n || hi-lo<k) throw invalid_argument("bad sampling arguments");
    vector<vector<int>> pool(n);
    for(int i=0; i<cut; ++i) pool.at(e(i,0)).push_back(e(i,1));
    for(auto &p:pool) {
        sort(p.begin(),p.end());
        p.erase(unique(p.begin(),p.end()),p.end());
    }
    mt19937 rng(914);
    vector<int> used(n,-1), avail;
    uniform_int_distribution<int> draw(lo,hi);
    unordered_map<int,vector<int>> block;
    int prev=-1;
    for(int i=0;i<r.shape(0);++i) {
        int a=r(i);
        if(a<cut || a>=e.shape(0) || e(a,2)<=e(cut-1,2) || e(a,2)<prev)
            throw invalid_argument("training query before reference cut");
        int u=e(a,0), t=e(a,2), d=e(a,1);
        if(t!=prev) {
            int j=a;
            while(j>0 && e(j-1,2)==t) --j;
            block.clear();
            while(j<e.shape(0) && e(j,2)==t) {
                block[e(j,0)].push_back(e(j,1));
                ++j;
            }
            prev=t;
        }
        for(int v:block.at(u)) used.at(v)=i;
        y(i,0)=d;
        int count=0;
        const auto &hist=pool.at(u);
        if(hist.size()>size_t(4*k)) {
            uniform_int_distribution<int> index(0,int(hist.size())-1);
            for(int j=0;j<4*k && count<k/2;++j) {
                int v=hist[index(rng)];
                if(used.at(v)!=i) { used[v]=i; y(i,++count)=v; }
            }
        }
        if(count<k/2) {
            avail.clear();
            for(int v:hist) if(used.at(v)!=i) avail.push_back(v);
            shuffle(avail.begin(),avail.end(),rng);
            for(int v:avail) {
                if(count==k/2) break;
                y(i,++count)=v;
            }
        }
        for(int tries=0;count<k;++tries) {
            if(tries>10000) throw runtime_error("insufficient random support");
            int v=draw(rng);
            if(used[v]==i || binary_search(hist.begin(),hist.end(),v)) continue;
            used[v]=i; y(i,++count)=v;
        }
    }
}

struct Clock {
    int first=-1, last=-1, prev=-1, count=0;
    array<float,4> mass{};
    void add(int t, const array<float,4> &rate) {
        if(!count) first=t;
        for(int i=0;i<4;++i) mass[i]=last==t ? mass[i]+1 : 1+mass[i]*expf((last-t)*rate[i]);
        if(t!=last) prev=last;
        last=t;
        ++count;
    }
    float value(int t, int i, const array<float,4> &rate) const {
        return count ? log1pf(mass[i]*expf((last-t)*rate[i])) : 0;
    }
};
struct Node {
    Clock in, out;
    int distinct_in=0, distinct_out=0;
    float incoming=0, outgoing=0;
    array<int,8> recent{-1,-1,-1,-1,-1,-1,-1,-1};
    void touch(int d) {
        int k=0;
        while(k<7 && recent[k]!=d && recent[k]!=-1) ++k;
        for(int l=k;l>0;--l) recent[l]=recent[l-1];
        recent[0]=d;
    }
};
struct Pair {
    Clock visits;
    int prefix=0, position=0;
    float weight=0;
    array<uint16_t,29> daily{};
    void advance(int t) {
        int gap=visits.last<0 ? 29 : day(t)-day(visits.last);
        if(gap>0) {
            int g=min(gap,29);
            move_backward(daily.begin(),daily.end()-g,daily.end());
            fill_n(daily.begin(),g,0);
        }
        if(daily[0]<65535) ++daily[0];
    }
    int ago(int t,int days) const {
        int index=days-(day(t)-day(visits.last));
        return visits.count && index>=0 && index<29 ? daily[index] : 0;
    }
};

struct Stream {
    int task;
    vector<Node> nodes;
    unordered_map<uint64_t, Pair> pairs;
    unordered_map<uint64_t, int> co;
    array<float,4> rates;
    const Pair empty{};
    Stream(int n,int task_,int events) : task(task_), nodes(n) {
        array<float,4> spans{86400,604800,2592000,31536000};
        if(task==Coin) spans={300,7200,86400,2592000};
        if(task==Flight) spans={86400,259200,1209600,7776000};
        for(int k=0;k<4;++k) rates[k]=1.f/spans[k];
        pairs.reserve(min(events,10000000));
        if(task==Review) co.reserve(25000000);
    }
    const Pair &get(int u,int v) const {
        auto it=pairs.find(key(u,v));
        return it==pairs.end()?empty:it->second;
    }
    static uint64_t products(int u, int v) { return key(min(u,v),max(u,v)); }
    void add(int u,int v,int t,float w,bool prefix) {
        auto &p=pairs[key(u,v)];
        auto &a=nodes[u], &b=nodes[v];
        if(task==Flight) p.advance(t);
        if(!p.visits.count) { ++a.distinct_out; ++b.distinct_in; }
        if(task==Review) for(int other:a.recent) {
            if(other<0) break;
            if(other!=v) ++co[products(other,v)];
        }
        a.touch(v);
        p.visits.add(t,rates);
        a.out.add(t,rates);
        b.in.add(t,rates);
        p.prefix+=prefix;
        p.position=a.out.count;
        p.weight=w;
        a.outgoing+=w; b.incoming+=w;
    }
    void review(int u,int v,int t,float *f) const {
        const auto &a=nodes[u], &b=nodes[v];
        float common=0, best=0, recent=0, norm=0, norm_max=0;
        int support=0;
        if(b.in.count) for(int h:a.recent) {
            if(h<0) break;
            auto it=co.find(products(h,v));
            if(it==co.end()) continue;
            float c=it->second;
            ++support;
            common+=c;
            best=max(best,c);
            recent+=c*(h==a.recent[0]);
            float value=c/sqrtf(float(nodes[h].in.count)*b.in.count);
            norm+=value; norm_max=max(norm_max,value);
        }
        f[48]=log1pf(common); f[49]=log1pf(best); f[50]=log1pf(recent);
        f[51]=L(support); f[52]=log1pf(1000*norm); f[53]=log1pf(1000*norm_max);
        f[54]=a.outgoing/max(a.out.count,1); f[55]=b.incoming/max(b.in.count,1);
        f[56]=fabsf(f[54]-f[55]);
        for(int k=0;k<3;++k) f[57+k]=f[32+k]-f[33+k];
        f[60]=f[35]-f[3]; f[61]=f[33]-f[3];
        f[62]=b.in.count ? L(b.in.count)-age(t,b.in.first) : 0;
        f[63]=b.in.last>=0 && a.out.last>=0 ? L(abs(b.in.last-a.out.last)):0;
    }
    void coin(int u,int v,int t,const Pair &p,const Pair &q,float *f) const {
        const auto &a=nodes[u], &b=nodes[v];
        int hops=0,back=0,latest=-1,common=0;
        float strength=0;
        for(int h:a.recent) {
            if(h<0) break;
            if(h==v || h==u) continue;
            const auto &next=get(h,v).visits, &rev=get(v,h).visits;
            hops+=next.count; back+=rev.count;
            common+=next.count>0 || rev.count>0;
            latest=max({latest,next.last,rev.last});
            strength+=(next.count+rev.count)/sqrtf(1.f+nodes[h].out.count+nodes[h].in.count);
        }
        f[48]=L(hops); f[49]=L(back); f[50]=L(common); f[51]=age(t,latest);
        f[52]=log1pf(strength);
        f[53]=a.outgoing/max(a.out.count,1); f[54]=b.incoming/max(b.in.count,1);
        f[55]=fabsf(f[53]-f[54]); f[56]=p.weight; f[57]=q.weight;
        f[58]=q.visits.last>p.visits.last;
        f[59]=a.in.last>b.in.last && b.in.last>=0;
        f[60]=b.in.last>=0 && a.out.last>=0 ? L(abs(b.in.last-a.out.last)):0;
        f[61]=a.out.count==0; f[62]=!b.in.count && b.out.count;
        f[63]=p.visits.count ? L(a.out.count-p.position) : 0;
    }
    void score(int u,int v,int t,float *f) const {
        const auto &a=nodes[u], &b=nodes[v];
        auto &p=get(u,v), &q=get(v,u);
        f[0]=L(a.out.count); f[1]=L(a.in.count); f[2]=L(b.out.count); f[3]=L(b.in.count);
        f[4]=L(p.visits.count); f[5]=L(q.visits.count);
        f[6]=age(t,p.visits.last); f[7]=age(t,q.visits.last); f[8]=u==v;
        f[9]=age(t,a.out.last); f[10]=age(t,a.in.last);
        f[11]=age(t,b.out.last); f[12]=age(t,b.in.last);
        f[13]=age(t,b.in.first); f[14]=age(t,b.out.first);
        f[15]=age(b.in.last,b.in.prev);
        f[16]=L(a.distinct_out); f[17]=L(b.distinct_in); f[18]=L(b.distinct_out);
        f[19]=frac(b.distinct_in,b.in.count); f[20]=frac(b.distinct_out,b.out.count);
        f[21]=p.visits.count>0; f[22]=q.visits.count>0;
        f[23]=L(p.prefix); f[24]=p.prefix>0; f[25]=L(q.prefix);
        f[26]=age(t,p.visits.first); f[27]=age(p.visits.last,p.visits.prev);
        f[28]=frac(p.visits.count,a.out.count); f[29]=frac(p.visits.count,b.in.count);
        f[30]=a.recent[0]==v; f[31]=b.recent[0]==u;
        for(int k=0;k<4;++k) {
            f[32+k]=b.in.value(t,k,rates);
            f[36+k]=b.out.value(t,k,rates);
            f[40+k]=p.visits.value(t,k,rates);
            f[44+k]=q.visits.value(t,k,rates);
        }
        if(task==Review) review(u,v,t,f);
        else if(task==Coin) coin(u,v,t,p,q,f);
        else {
            constexpr int lag[8]={1,2,3,6,7,14,21,28};
            for(int j=0;j<8;++j) {
                f[48+j]=L(p.ago(t,lag[j]));
                f[56+j]=L(q.ago(t,lag[j]));
            }
        }
    }
};

void replay(I events, W weights, Rows rows, int cut, int n, int mode, I ids, Input<uint16_t> out) {
    auto e=events.unchecked<2>();
    auto w=weights.unchecked<1>();
    auto r=rows.unchecked<1>();
    auto y=ids.unchecked<2>();
    auto z=out.mutable_unchecked<3>();
    if(e.shape(1)!=3 || w.shape(0)!=e.shape(0) || r.shape(0)!=y.shape(0) ||
       z.shape(0)!=r.shape(0) || z.shape(1)!=y.shape(1) || z.shape(2)!=64 ||
       n<1 || cut<1 || cut>=e.shape(0) || mode<0 || mode>2)
        throw invalid_argument("invalid replay arguments");
    int last=-1;
    for(int i=0;i<r.shape(0);++i) {
        if(r(i)<0 || r(i)>=e.shape(0) || e(r(i),2)<last)
            throw invalid_argument("queries not chronological");
        last=e(r(i),2);
        for(int j=0;j<y.shape(1);++j)
            if(y(i,j)<0 || y(i,j)>=n) throw invalid_argument("candidate out of bounds");
    }
    py::gil_scoped_release unlock;
    Stream model(n,mode,e.shape(0));
    int prev=0;
    for(int i=0;i<r.shape(0);) {
        const int t=e(r(i),2);
        while(prev<e.shape(0) && e(prev,2)<t) {
            int u=e(prev,0),v=e(prev,1);
            if(u<0 || u>=n || v<0 || v>=n) throw invalid_argument("bad ID");
            model.add(u,v,e(prev,2),w(prev),prev<cut);
            ++prev;
        }
        int end=i+1;
        while(end<r.shape(0) && e(r(end),2)==t) ++end;
        #pragma omp parallel for schedule(dynamic,16) num_threads(10) if(end-i>=128)
        for(int row=i;row<end;++row) {
            int u=e(r(row),0);
            for(int j=0;j<y.shape(1);++j) {
                alignas(32) float f[64];
                model.score(u,y(row,j),t,f);
                auto dst=&z(row,j,0);
                for(int k=0;k<64;k+=8) {
                    __m128i half=_mm256_cvtps_ph(_mm256_load_ps(f+k),0);
                    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst+k),half);
                }
            }
        }
        i=end;
    }
}

PYBIND11_MODULE(sparse, mod) {
    mod.def("sample", &::sample, py::arg("events"), py::arg("rows"), py::arg("cut"),
            py::arg("n"), py::arg("lo"), py::arg("hi"), py::arg("ids").noconvert());
    mod.def("replay", &replay, py::arg("events"), py::arg("weights"), py::arg("rows"),
            py::arg("cut"), py::arg("n"), py::arg("mode"), py::arg("ids"),
            py::arg("out").noconvert());
}
