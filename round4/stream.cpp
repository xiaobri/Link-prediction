// Read-only scoring followed by strictly chronological updates. All node/edge state is local to a replay.
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <memory>
#include <stdexcept>
#include <unordered_map>
#include <vector>
namespace py = pybind11;
using namespace std;
constexpr int D=384, F=54;
using Vec=array<float,D>;
using I=py::array_t<int,py::array::c_style>;
using O=py::array_t<float,py::array::c_style>;
struct Edge {
    int count=0, last=-1, prev=-1, position=0, first=-1;
    float quick=0, steady=0;
};
struct Step { int dst=0, time=-1; };
struct Transition { int total=0, last=-1; };
struct Sequence {
    // The previous distinct time is retained when multiple events arrive together.
    array<Step, 5> history{};
    int order=0, unique=0, previous=0, streak=0;
};
struct Node {
    int out=0, in=0, first=-1, last=-1, prev=-1;
    array<int,4> nbr{};
    array<int,3> recent{};
    float inv=0, inv_id=0, id2=0;
    float fast=0, slow=0;
    vector<int> rel;
};
static inline uint64_t key(int a, int b) {
    return (uint64_t(uint32_t(a))<<32) | uint32_t(b);
}
static inline float dot(const Vec &a,const Vec &b) {
    float val=0;
    #pragma omp simd reduction(+:val)
    for(int j=0;j<D;++j) val+=a[j]*b[j];
    return val;
}
template<size_t Size>
static inline void recent(array<int,Size> &q,int id) {
    int i=0;
    while(i<(int)Size-1 && q[i]!=id) ++i;
    for(;i>0;--i) q[i]=q[i-1];
    q[0]=id;
}
static inline int lag(int now, int last){return last<0?0:now-last;}
static inline float time_decay(int gap,float scale){return exp2f(-gap/scale);}
struct Replay {
    vector<Sequence> seq;
    unordered_map<uint64_t,Transition> jumps;
    unordered_map<uint64_t,int> near;
    vector<int> next_total;
    vector<Node> nodes;
    vector<Vec> sums;
    unordered_map<uint64_t,Edge> edges;
    unordered_map<uint64_t,int> freq;
    vector<float> norm;
    py::array docs;
    bool contextual;
    float unit;
    int last_time=-1;
    Replay(int n,py::array docs_,int reserve,float half_life):
        seq(n),next_total(n),nodes(n),sums(n),docs(docs_),unit(half_life) {
        if(n<=0 || docs.ndim()!=2 || docs.shape(1)!=D || !(docs.flags() & py::array::c_style) ||
           (!docs.dtype().is(py::dtype::of<int8_t>()) && !docs.dtype().is(py::dtype::of<float>())) ||
           half_life<=0) throw invalid_argument("invalid replay shape or dtype");
        contextual=docs.dtype().is(py::dtype::of<float>());
        norm.resize(docs.shape(0),-1);
        edges.reserve(reserve);
        freq.reserve(min(int64_t(2)*reserve,int64_t(n)*int64_t(norm.size())));
    }
    void read_doc(int r,Vec &msg) const {
        if(contextual) copy_n(static_cast<const float*>(docs.data())+size_t(r)*D,D,msg.data());
        else {
            auto p=static_cast<const int8_t*>(docs.data())+size_t(r)*D;
            for(int k=0;k<D;++k) msg[k]=float(p[k]);
        }
    }
    void add(int a,int b,int t,int r,const Vec &msg,bool outgoing) {
        auto &s=nodes[a];
        if(outgoing) ++s.out; else ++s.in;
        if(s.first<0) s.first=t;
        if(t>s.last) s.prev=s.last;
        s.fast=s.fast*time_decay(t-s.last,unit)+1;
        s.slow=s.slow*time_decay(t-s.last,unit*12)+1;
        s.last=t;
        recent(s.nbr,b);
        recent(s.recent,r);
        int &f=freq[key(a,r)];
        if(!f) s.rel.push_back(r);
        s.id2+=2*f+1; ++f;
        s.inv_id=1/sqrtf(s.id2);
        Vec &h=sums[a];
        for(int i=0;i<D;++i) h[i]+=msg[i];
        s.inv=1/sqrtf(max(1.e-10f,dot(h,h)));
    }
    void update(I events) {
        auto e=events.unchecked<2>();
        if(e.shape(1)!=4) throw invalid_argument("expected u,v,t,r");
        for(int i=0;i<e.shape(0);++i) {
            int a=e(i,0),b=e(i,1),t=e(i,2),r=e(i,3);
            if(a<=0 || a>=int(nodes.size()) || b<=0 || b>=int(nodes.size()) ||
               r<=0 || r>=int(norm.size()) || t<last_time) throw invalid_argument("event index/time");
            last_time=t;
            auto &p=edges[key(a,b)];
            Sequence& hist=seq[a];
            // Only count transitions between strictly different timestamps.
            // For a tied source bucket its last row represents that bucket later.
            auto& h=hist.history;
            if(h[0].time<t) {
                for(int l=4;l>0;--l) h[l]=h[l-1];
            }
            if(h[1].dst) {
                auto& step=jumps[key(h[1].dst,b)];
                ++step.total; step.last=t; ++next_total[h[1].dst];
            }
            for(int l=1;l<=4 && h[l].dst;++l) ++near[key(h[l].dst,b)];
            h[0]={b,t};
            hist.streak=(hist.previous==b)?hist.streak+1:1;
            hist.previous=b;
            if(!p.count) { ++hist.unique; p.first=t; }
            int gap=hist.order+1-p.position;
            p.quick=1+p.quick*time_decay(gap,3);
            p.steady=1+p.steady*time_decay(gap,32);
            p.position=++hist.order;
            if(t>p.last) p.prev=p.last;
            p.last=t; ++p.count;
            Vec msg;
            read_doc(r,msg);
            if(norm[r]<0){
                float mag=dot(msg,msg);
                norm[r]=mag>0?1/sqrtf(mag):0;
            }
            for(auto &z:msg) z*=norm[r];
            add(a,b,t,r,msg,true); add(b,a,t,r,msg,false);
        }
    }
    Edge edge(int a,int b) const {
        auto it=edges.find(key(a,b));
        return it==edges.end()?Edge{}:it->second;
    }
    void features(int a,int b,int t,float* out) const {
        const Node &x=nodes[a], &y=nodes[b];
        Edge ab=edge(a,b), ba=edge(b,a);
        int cn=0, bridge=0;
        for(int i:x.nbr) {
            if(!i) break;
            for(int j:y.nbr) {
                if(!j) break;
                cn+=i==j;
                if(i!=b && j!=a && i!=j)
                    bridge+=edges.count(key(i,j)) || edges.count(key(j,i));
            }
        }
        out[0]=log1pf(ab.count); out[1]=log1pf(ba.count);
        out[2]=log1pf(lag(t,ab.last)); out[3]=log1pf(lag(t,ba.last));
        out[4]=cn; out[5]=log1pf(bridge);
        out[6]=float(ab.count)/max(x.out,1);
        out[7]=float(ab.count)/max(y.in,1);
        out[8]=log1pf(abs(lag(t,x.last)-lag(t,y.last)));
        out[9]=(x.last>=0 && x.last==y.last);
        int k=10;
        for(const Node* h:{&x,&y}) {
            int g=lag(t,h->last);
            out[k++]=log1pf(h->out); out[k++]=log1pf(h->in);
            out[k++]=log1pf(g); out[k++]=log1pf(lag(t,h->first));
            out[k++]=log1pf(lag(h->last,h->prev));
            out[k++]=log1pf(h->fast*time_decay(g,unit));
            out[k++]=log1pf(h->slow*time_decay(g,12*unit));
        }
        // 34 and 35 are filled with the two log sampling densities in Python.
        out[34]=out[35]=0;
        const Sequence& s=seq[a];
        const auto& h=s.history;
        int gap=s.order-ab.position;
        out[36]=log1pf(s.unique);
        out[37]=log1pf(s.streak);
        out[38]=h[0].dst==b;
        out[39]=h[1].dst==b;
        out[40]=ab.count?log1pf(gap):0;
        out[41]=log1pf(ab.quick*time_decay(gap,3));
        out[42]=log1pf(ab.steady*time_decay(gap,32));
        out[43]=log1pf(lag(t,ab.first));
        out[44]=log1pf(lag(ab.last,ab.prev));
        out[45]=ab.count?log1pf(lag(h[0].time,ab.last)):0;
        out[46]=ab.count?log1pf(float(lag(t,ab.last))/(1+lag(t,h[0].time))):0;
        Transition step;
        int co=0, reverse=0;
        float normalized=0;
        if(h[0].dst) {
            auto it=jumps.find(key(h[0].dst,b));
            if(it!=jumps.end()) step=it->second;
            for(int l=0;l<4 && h[l].dst;++l) {
                int d=h[l].dst;
                auto f=near.find(key(d,b)), r=near.find(key(b,d));
                int c=(f!=near.end()?f->second:0), rev=(r!=near.end()?r->second:0);
                co+=c; reverse+=rev;
                normalized+=(c+rev)/sqrtf((1.f+nodes[d].in)*(1.f+y.in));
            }
        }
        out[47]=log1pf(step.total);
        out[48]=log1pf(lag(t,step.last));
        out[49]=log1pf(1000.f*step.total/(1.f+next_total[h[0].dst]));
        out[50]=log1pf(1000.f*step.total/(1.f+y.in));
        out[51]=log1pf(co);
        out[52]=log1pf(reverse);
        out[53]=log1pf(1000.f*normalized);
        // Exact frequency dot product over relation IDs; the smaller history drives lookups.
        int left=a,right=b;
        if(x.rel.size()>y.rel.size()) swap(left,right);
        float equal=0, shared=0, shared_nonempty=0;
        for(int r:nodes[left].rel) {
            auto it=freq.find(key(right,r));
            if(it==freq.end()) continue;
            float w=float(it->second)*freq.at(key(left,r));
            equal+=w;
            shared+=1;
            if(norm[r]>0) shared_nonempty+=w;
        }
        int matches=0;
        for(int i:x.recent) for(int j:y.recent) matches+=i!=0 && i==j;
        out[24]=log1pf(shared); out[25]=log1pf(equal);
        out[26]=equal*x.inv_id*y.inv_id; out[27]=matches;
        out[28]=x.recent[0]!=0 && x.recent[0]==y.recent[0];
        float prod=dot(sums[a],sums[b]);
        out[29]=prod*x.inv*y.inv;
        // Unit vectors from the same document contribute exactly 1 unless empty.
        out[30]=(prod-shared_nonempty)*x.inv*y.inv;
        out[31]=shared_nonempty*x.inv*y.inv;
        out[32]=0; out[33]=0;
        if(x.recent[0] && y.recent[0]) {
            int i=x.recent[0],j=y.recent[0];
            Vec m,n; read_doc(i,m); read_doc(j,n);
            out[32]=dot(m,n)*norm[i]*norm[j];
            out[33]=(i==j)?0:out[32];
        }
    }
    void score(I src, I dst, int time, O buffer) const {
        auto s=src.unchecked<1>(); auto v=dst.unchecked<2>();
        if(time<=last_time || v.shape(0)!=s.shape(0) || buffer.ndim()!=3 ||
           buffer.shape(0)!=s.shape(0) || buffer.shape(1)!=v.shape(1) ||
           buffer.shape(2)!=F) throw invalid_argument("time/shape failure");
        auto z=buffer.mutable_unchecked<3>();
        for(int i=0;i<s.shape(0);i++){
            if(s(i)<=0 || s(i)>=int(nodes.size())) throw invalid_argument("source id");
            for(int j=0;j<v.shape(1);++j)
                if(v(i,j)<=0 || v(i,j)>=int(nodes.size())) throw invalid_argument("destination id");
        }
        int width=v.shape(1), count=v.shape(0)*width;
        py::gil_scoped_release unlock;
        #pragma omp parallel for schedule(dynamic,64) num_threads(6) if(count>=512)
        for(int r=0;r<count;++r) {
            int i=r/width,j=r%width;
            features(s(i),v(i,j),time,&z(i,j,0));
        }
    }
};
PYBIND11_MODULE(stream,m) {
    py::class_<Replay>(m,"Replay")
        .def(py::init<int,py::array,int,float>())
        .def("update",&Replay::update)
        .def("score",&Replay::score,py::arg("src"),py::arg("dst"),py::arg("time"),py::arg("buffer").noconvert());
}
