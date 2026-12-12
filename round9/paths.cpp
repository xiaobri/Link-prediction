// Sparse two-hop links and directed transitions, replayed in strict event time.
#include <pybind11/numpy.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace py = pybind11;
using namespace std;
template <class T> using Array = py::array_t<T, py::array::c_style>;
constexpr int HISTORY=16, WINDOW=8, DEFAULT_LIMIT=4, WIDTH=16;

struct Counter {
    int count=0, stamp=-1;
    void add(int t) { ++count; stamp=t; }
    int age(int t) const { return count ? t-stamp : 0; }
};
struct Record {
    uint64_t id=0;
    Counter edge[2], transition[2];
};
inline uint64_t pair_id(int a,int b) {
    return 1+((uint64_t(min(a,b))<<32)|unsigned(max(a,b)));
}
struct Relations {
    // Exact unordered keys, retaining both directions. Zero is reserved for empty slots.
    vector<Record> table;
    size_t used=0;
    explicit Relations(size_t n):table(n) {}
    size_t bucket(uint64_t key) const {
        key^=key>>30; key*=0xbf58476d1ce4e5b9ULL;
        key^=key>>27; key*=0x94d049bb133111ebULL;
        return (key^(key>>31))&(table.size()-1);
    }
    size_t find(uint64_t key) const {
        size_t i=bucket(key);
        while(table[i].id && table[i].id!=key) i=(i+1)&(table.size()-1);
        return i;
    }
    Record &insert(int a,int b) {
        if(10*used>7*table.size()) {
            auto old=move(table);
            table=vector<Record>(2*old.size());
            for(auto &r:old) if(r.id) table[find(r.id)]=r;
        }
        uint64_t key=pair_id(a,b);
        Record &r=table[find(key)];
        if(!r.id) { r.id=key; ++used; }
        return r;
    }
};
struct Visit { int h=-1; Counter hits; };
struct Node {
    int incoming=0, outgoing=0;
    array<Visit,HISTORY> recent{};
};

inline uint8_t encode(double v) { return uint8_t(min(255L, lround(12.*log1p(v)))); }

struct Stream {
    vector<Node> nodes;
    Relations links;
    Stream(int n,int length):nodes(n), links(length<1000000 ? 1024 : 1<<24) {}
    void push(int u,int v,int t) {
        ++nodes[v].incoming;
        ++nodes[u].outgoing;
        auto &visits=nodes[u].recent;
        auto &edge=links.insert(u,v).edge[u>v];
        edge.add(t);
        Visit current{v,edge};  // copy before subsequent insertions can resize the table
        for(int j=0;j<WINDOW && visits[j].h>=0;++j) {
            int h=visits[j].h;
            if(h!=v) links.insert(h,v).transition[h>v].add(t);
        }
        int pos=0;
        while(pos<HISTORY-1 && visits[pos].h>=0 && visits[pos].h!=v) ++pos;
        move_backward(visits.begin(),visits.begin()+pos,visits.begin()+pos+1);
        visits[0]=current;
    }
    void read(int u,int v,int t,uint8_t *out,int limit) const {
        fill_n(out,limit*WIDTH,0);
        const auto &visits=nodes[u].recent;
        if(!nodes[v].incoming && !nodes[v].outgoing) return;
        uint64_t keys[HISTORY];
        int len=0;
        for(;len<HISTORY && visits[len].h>=0;++len) {
            keys[len]=pair_id(visits[len].h,v);
            __builtin_prefetch(&links.table[links.bucket(keys[len])],0,1);
        }
        int kept=0;
        for(int j=0;j<len && kept<limit;++j) {
            int h=visits[j].h;
            if(h==u || h==v) continue;
            const Record &p=links.table[links.find(keys[j])];
            if(!p.id) continue;
            const auto &a=p.edge[h>v], &b=p.edge[h<v];
            const auto &c=p.transition[h>v], &d=p.transition[h<v];
            int latest=max({a.stamp,b.stamp,c.stamp,d.stamp});
            const auto &first=visits[j].hits;
            double mass=double(nodes[h].incoming)*nodes[v].incoming;
            auto f=out+WIDTH*kept++;
            f[0]=255; f[1]=encode(j+1); f[2]=encode(first.count); f[3]=encode(first.age(t));
            f[4]=encode(nodes[h].incoming); f[5]=encode(nodes[h].outgoing);
            f[6]=encode(a.count); f[7]=encode(a.age(t));
            f[8]=encode(b.count); f[9]=encode(b.age(t));
            f[10]=encode(c.count); f[11]=encode(c.age(t));
            f[12]=encode(d.count); f[13]=encode(d.age(t));
            f[14]=encode(mass>0 ? 1000.*(c.count+d.count)/sqrt(mass) : 0.);
            f[15]=encode(abs(first.stamp-latest));
        }
    }
};

void replay(Array<int> events,Array<int64_t> rows,int n,Array<int> ids,Array<uint8_t> out,
            int limit) {
    auto e=events.unchecked<2>();
    auto r=rows.unchecked<1>();
    auto d=ids.unchecked<2>();
    auto y=out.mutable_unchecked<4>();
    if(n<=0 || limit<1 || limit>HISTORY || e.shape(1)!=3 || d.shape(0)!=r.shape(0) ||
       d.shape(1)<1 || y.shape(0)!=r.shape(0) || y.shape(1)!=d.shape(1) || y.shape(2)!=limit ||
       y.shape(3)!=WIDTH) throw invalid_argument("Invalid shape");
    py::gil_scoped_release release;
    int last=-1;
    for(int i=0;i<e.shape(0);++i) {
        if(e(i,0)<0 || e(i,0)>=n || e(i,1)<0 || e(i,1)>=n || e(i,2)<0 || e(i,2)<last)
            throw invalid_argument("Invalid or unsorted stream");
        last=e(i,2);
    }
    last=-1;
    for(int i=0;i<r.shape(0);++i) {
        if(r(i)<0 || r(i)>=e.shape(0) || e(r(i),2)<last)
            throw invalid_argument("Bad query order or index");
        last=e(r(i),2);
        for(int j=0;j<d.shape(1);++j)
            if(d(i,j)<0 || d(i,j)>=n) throw invalid_argument("Candidate out of range");
    }
    Stream stream(n,e.shape(0));
    int next=0;
    for(int i=0;i<r.shape(0);) {
        int t=e(r(i),2);
        while(next<e.shape(0) && e(next,2)<t) {
            stream.push(e(next,0),e(next,1),e(next,2));
            ++next;
        }
        int end=i+1;
        while(end<r.shape(0) && e(r(end),2)==t) ++end;
        #pragma omp parallel for schedule(dynamic,8) num_threads(10) if(end-i>=128)
        for(int row=i;row<end;++row) {
            int u=e(r(row),0);
            for(int k=0;k<d.shape(1);++k) stream.read(u,d(row,k),t,&y(row,k,0,0),limit);
        }
        i=end;
    }
}

PYBIND11_MODULE(paths,m) {
    m.def("replay",&replay,py::arg("events"),py::arg("rows"),py::arg("n"),
          py::arg("ids"),py::arg("out").noconvert(),py::arg("limit")=DEFAULT_LIMIT);
}
