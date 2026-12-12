// A graph-independent causal memory. Only the past stream changes its contents.
#include <pybind11/numpy.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <deque>
#include <immintrin.h>
#include <stdexcept>
#include <vector>

namespace py = pybind11;
using namespace std;
template <typename T> using Input = py::array_t<T, py::array::c_style>;
constexpr int LEN = 8;
constexpr int SPAN[LEN] = {300,7200,86400,259200,604800,1209600,2592000,31536000};
constexpr int LAG[LEN] = {1,2,3,6,7,14,21,28};

inline float ln(int n) { return log1pf(float(max(0,n))); }
inline float age(int t,int prev) { return prev<0 ? 0 : ln(t-prev); }
inline int day(int t) { return int((int64_t(t)+43200)/86400); }
inline uint64_t key(int u,int v) { return 1+(uint64_t(u)<<32)+unsigned(v); }
inline uint64_t unordered_key(int u,int v) { return key(min(u,v),max(u,v)); }

// Exact sparse keys, with open addressing and no approximate sketch collisions.
struct Entry { uint64_t id=0; int value=0; int stamp=-1; };
struct Index {
    vector<Entry> slots;
    size_t filled=0;
    explicit Index(size_t size) : slots(size) {}
    size_t locate(uint64_t k) const {
        uint64_t h=k;
        h^=h>>30; h*=0xbf58476d1ce4e5b9ULL;
        h^=h>>27; h*=0x94d049bb133111ebULL;
        h^=h>>31;
        size_t mask=slots.size()-1, i=h&mask;
        while(slots[i].id && slots[i].id!=k) i=(i+1)&mask;
        return i;
    }
    Entry &insert(uint64_t k) {
        if(10*filled>7*slots.size()) {
            auto old=move(slots);
            slots=vector<Entry>(2*old.size());
            for(auto &s:old) if(s.id) slots[locate(s.id)]=s;
        }
        Entry &s=slots[locate(k)];
        if(!s.id) { s.id=k; ++filled; }
        return s;
    }
    const Entry &at(uint64_t k) const { return slots[locate(k)]; }
};

struct Clock {
    int t=-1, count=0;
    array<float,LEN> mass{};
    void push(int now) {
        if(t==now) {
            for(float &z:mass) ++z;
        } else {
            for(int i=0;i<LEN;++i)
                mass[i]=1+mass[i]*expf(float(t-now)/SPAN[i]);
        }
        t=now; ++count;
    }
    void read(int now, float *f) const {
        if(!count) { fill_n(f,LEN,0.f); return; }
        for(int i=0;i<LEN;++i) f[i]=log1pf(mass[i]*expf(float(t-now)/SPAN[i]));
    }
};

struct Node {
    Clock in, out;
    int distinct=0, changes=0, streak=0, prev=-1;
    double total_in=0, total_out=0, sq_in=0, sq_out=0;
    array<int,8> last{-1,-1,-1,-1,-1,-1,-1,-1};
    void update(int dst,int t,float weight,bool fresh) {
        if(out.t!=t) prev=out.t;
        out.push(t);
        total_out+=weight; sq_out+=weight*weight;
        distinct+=fresh;
        changes+=last[0]>=0 && last[0]!=dst;
        streak=last[0]==dst ? streak+1 : 1;
        int j=0;
        while(j<7 && last[j]!=dst && last[j]>=0) ++j;
        while(j>0) { last[j]=last[j-1]; --j; }
        last[0]=dst;
    }
};

struct Link {
    Clock visits;
    array<uint16_t,29> history{};
    float last_value=0;
    int pos=0;
    void update(int now,float value,int step) {
        int gap=visits.t<0?29:min(29,day(now)-day(visits.t));
        if(gap>0) {
            move_backward(history.begin(),history.end()-gap,history.end());
            fill_n(history.begin(),gap,0);
        }
        if(history[0]<65535) ++history[0];
        visits.push(now); last_value=value; pos=step;
    }
    void read(int now,float *f) const {
        visits.read(now,f);
        int gap=day(now)-day(visits.t);
        for(int i=0;i<LEN;++i)
            f[16+i]=gap<=LAG[i] && visits.count ? ln(history[LAG[i]-gap]) : 0;
    }
};

struct Memory {
    vector<Node> nodes;
    Index edges, together;
    deque<Link> links;
    Memory(int n,int rows) : nodes(n), edges(rows>=1000000 ? 1<<22 : 1024),
        together(rows>=1000000 ? 1<<24 : 2048), links(1) {}
    void add(int u,int v,int t,float value) {
        auto &a=nodes[u], &b=nodes[v];
        auto &slot=edges.insert(key(u,v));
        bool fresh=!slot.value;
        if(fresh) {
            slot.value=int(links.size());
            links.emplace_back();
            // Record a first contact's preceding distinct targets once.
            for(int h:a.last) {
                if(h<0) break;
                auto &p=together.insert(unordered_key(h,v));
                ++p.value; p.stamp=t;
            }
        }
        links[slot.value].update(t,value,a.out.count+1);
        slot.stamp=t;
        a.update(v,t,value,fresh);
        b.in.push(t); b.total_in+=value; b.sq_in+=value*value;
    }
    const Link &edge(int u,int v) const {
        return links[edges.at(key(u,v)).value];
    }
    void source(int u,int t,float *context) const {
        const Node &a=nodes[u];
        a.out.read(t,context);
        context[8]=ln(a.out.count); context[9]=ln(a.in.count);
        context[10]=ln(a.distinct); context[11]=ln(a.streak);
        context[12]=age(t,a.out.t); context[13]=age(t,a.in.t);
        context[14]=age(a.out.t,a.prev);
        context[15]=float(a.changes)/max(1,a.out.count);
    }
    void score(int u,int v,int t,float *f) const {
        const Node &a=nodes[u], &b=nodes[v];
        const Link &forward=edge(u,v), &reverse=edge(v,u);
        b.in.read(t,f+64); b.out.read(t,f+72);
        forward.read(t,f+80); reverse.read(t,f+88);
        float su=a.total_out/max(1,a.out.count), sv=b.total_in/max(1,b.in.count);
        f[32]=su; f[33]=sv; f[34]=fabsf(su-sv);
        f[35]=sqrtf(max(0.,a.sq_out/max(1,a.out.count)-su*su));
        f[36]=sqrtf(max(0.,b.sq_in/max(1,b.in.count)-sv*sv));
        f[37]=forward.last_value; f[38]=reverse.last_value;
        f[39]=forward.visits.count ? ln(a.out.count-forward.pos) : 0;
        f[40]=reverse.visits.t>forward.visits.t;
        f[41]=a.out.t>=0 && b.in.t>=0 ? ln(abs(a.out.t-b.in.t)) : 0;
        f[42]=b.in.count ? ln(b.in.count)-age(t,b.in.t) : 0;
        f[43]=b.in.count ? ln(b.in.count)-ln(b.out.count) : 0;
        f[44]=a.last[1]==v; f[45]=b.last[1]==u;
        f[46]=ln(b.streak); f[47]=ln(b.changes);
        int co=0, best=0, support=0, latest=-1, direct=0, backward=0, active=-1;
        int immediate=0, mutual=0, newest=0;
        float norm=0, maxnorm=0, two=0;
        for(int j=0;j<8;++j) {
            int h=a.last[j];
            if(h<0) break;
            if(h==v || h==u) continue;
            if(b.in.count) {
                auto &s=together.at(unordered_key(h,v));
                if(s.value) {
                    co+=s.value; best=max(best,s.value); ++support;
                    latest=max(latest,s.stamp);
                    if(!j) immediate=s.value;
                    float value=s.value/sqrtf(float(nodes[h].in.count)*b.in.count);
                    norm+=value; maxnorm=max(maxnorm,value);
                }
            }
            if(j>=4) continue;
            auto &p=edges.at(key(h,v)), &q=edges.at(key(v,h));
            if(p.value || q.value) {
                int d=links[p.value].visits.count, r=links[q.value].visits.count;
                direct+=d; backward+=r; ++mutual;
                active=max({active,p.stamp,q.stamp});
                two+=(d+r)/sqrtf(1.f+nodes[h].out.count+nodes[h].in.count);
                if(!j) newest=d+r;
            }
        }
        f[48]=ln(co); f[49]=ln(best); f[50]=ln(immediate); f[51]=ln(support);
        f[52]=log1pf(1000*norm); f[53]=log1pf(1000*maxnorm); f[54]=age(t,latest);
        f[55]=latest>=0 && latest>a.out.t;
        f[56]=ln(direct); f[57]=ln(backward); f[58]=ln(mutual);
        f[59]=age(t,active); f[60]=log1pf(two); f[61]=ln(newest);
        f[62]=a.in.t>b.in.t && b.in.t>=0; f[63]=a.out.count==0;
    }
};

void replay(Input<int> events, Input<float> weights, Input<int64_t> rows, int n,
            Input<int> ids, Input<uint16_t> base, Input<uint16_t> out) {
    auto e=events.unchecked<2>();
    auto w=weights.unchecked<1>();
    auto r=rows.unchecked<1>();
    auto d=ids.unchecked<2>();
    auto b=base.unchecked<3>();
    auto z=out.mutable_unchecked<3>();
    if(n<1 || e.shape(1)!=3 || w.shape(0)!=e.shape(0) || r.shape(0)!=d.shape(0) ||
       z.shape(0)!=r.shape(0) || d.shape(1)!=z.shape(1) || z.shape(2)!=128 ||
       b.shape(0)!=z.shape(0) || b.shape(1)!=z.shape(1) || b.shape(2)!=64)
        throw invalid_argument("Invalid input shape");
    int last=-1;
    for(int i=0;i<r.shape(0);++i) {
        if(r(i)<0 || r(i)>=e.shape(0) || e(r(i),2)<last || e(r(i),0)<0 || e(r(i),0)>=n)
            throw invalid_argument("Bad query row");
        last=e(r(i),2);
        for(int j=0;j<d.shape(1);++j)
            if(d(i,j)<0 || d(i,j)>=n) throw invalid_argument("Candidate out of bounds");
    }
    py::gil_scoped_release unlock;
    Memory model(n,e.shape(0));
    int prev=0;
    for(int i=0;i<r.shape(0);) {
        int t=e(r(i),2);
        while(prev<e.shape(0) && e(prev,2)<t) {
            int u=e(prev,0), v=e(prev,1);
            if(u<0 || u>=n || v<0 || v>=n || (prev>0 && e(prev,2)<e(prev-1,2)))
                throw invalid_argument("Invalid stream");
            model.add(u,v,e(prev,2),w(prev));
            ++prev;
        }
        int end=i+1;
        while(end<r.shape(0) && e(r(end),2)==t) ++end;
        #pragma omp parallel for schedule(dynamic,8) num_threads(12) if(end-i>=128)
        for(int row=i;row<end;++row) {
            int u=e(r(row),0);
            alignas(32) float f[128];
            model.source(u,t,f+112);
            for(int j=0;j<d.shape(1);++j) {
                model.score(u,d(row,j),t,f);
                auto dst=&z(row,j,0);
                copy_n(&b(row,j,0),32,dst);
                for(int k=32;k<128;k+=8) {
                    __m128i half=_mm256_cvtps_ph(_mm256_load_ps(f+k),0);
                    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst+k),half);
                }
            }
        }
        i=end;
    }
}

PYBIND11_MODULE(memory, mod) {
    mod.def("replay", &replay, py::arg("events"), py::arg("weights"), py::arg("rows"),
            py::arg("n"), py::arg("ids"), py::arg("base"), py::arg("out").noconvert());
}
