// Exact K=5 bipartite propagation. A pair of accumulators shares the traversal
// between the timestamp and batch cutoffs. Times on historical edges stay intact.
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <omp.h>
#include <unordered_map>
#include <vector>

namespace {
constexpr double beta = 0.90;
constexpr double alpha = 0.10;
struct Pair {
    double strict, paper;
    Pair operator*(double weight) const {return {strict*weight, paper*weight};}
    Pair operator*(Pair w) const {return {strict*w.strict, paper*w.paper};}
    void operator+=(Pair w) {strict += w.strict; paper += w.paper;}
};
struct Edge { int v, time; double weight; };
struct Row { int begin=0, end=0; double deg=0.; };
struct Graph {
    std::vector<Row> row;
    std::vector<Edge> edges;
    std::vector<double> delta;
    const int* e;
    int cursor;
    Graph(const int* e, int nodes, int first, int n)
        : row(nodes), delta(n), e(e), cursor(0) {
        // Collapse the static prefix to its last occurrence per ordered pair.
        // In the mutable suffix keep telescoping increments for repeated edges.
        std::unordered_map<uint64_t,int> last;
        last.reserve(n);
        for (int i=0; i<n; ++i) {
            const int u=e[3*i], v=e[3*i+1];
            const uint64_t key=(uint64_t(u)<<32) | unsigned(v);
            auto [pos, fresh]=last.emplace(key, i);
            const double w=std::exp2((e[3*i+2]-double(e[2]))/86400.);
            delta[i]=w;
            if (!fresh) {
                int prev=pos->second;
                if (i<first) delta[prev]=0.;
                else delta[i]-=std::exp2((e[3*prev+2]-double(e[2]))/86400.);
                pos->second=i;
            }
        }
        for (int i=0; i<n; ++i) if (delta[i]>0) {
            ++row[e[3*i]].begin;
            ++row[e[3*i+1]].begin;
        }
        int offset=0;
        for (auto& r: row) {
            const int degree=r.begin;
            r.begin=r.end=offset;
            offset+=degree;
        }
        edges.resize(offset);
        int stop=first;
        while (stop>0 && e[3*(stop-1)+2]==e[3*first+2]) --stop;
        advance(stop);
    }
    void advance(int stop) {
        for (;cursor<stop;++cursor) {
            int i=cursor, u=e[3*i],v=e[3*i+1],t=e[3*i+2];
            if (delta[i]<=0) continue;
            edges[row[u].end++]={v,t,delta[i]};
            edges[row[v].end++]={u,t,delta[i]};
            row[u].deg+=delta[i];
            row[v].deg+=delta[i];
        }
    }
};
struct State {
    const Row* base;
    const Row* after;
    const Edge* edges;
    std::vector<Pair> p2,p3,memo,delivered;
    std::vector<int> touched, cached, used;
    int dst, t;
    State(int nodes, int dst): p2(nodes-dst),p3(dst),memo(nodes-dst,{-1.,-1.}),
                               delivered(nodes-dst),dst(dst) {}
    // All additions after the batch cutoff are strictly for the timestamp arm.
    inline Row view(int u) const {
        Row r=base[u];
        const int end=after[u].end;
        while (r.end<end && edges[r.end].time<t) {
            r.deg+=edges[r.end++].weight;
        }
        return r;
    }
    inline Pair scale(int u, Row r) const {
        return {r.deg>0 ? beta/r.deg : 0., base[u].deg>0 ? beta/base[u].deg : 0.};
    }
    template<class F> inline void visit(int u, Row r, Pair mass, F fn) {
        int j=r.begin;
        for (;j<base[u].end;++j) fn(edges[j].v,mass*edges[j].weight);
        mass.paper=0.;
        for (;j<r.end;++j) fn(edges[j].v,mass*edges[j].weight);
    }
    void score(int s, const int* ids, int width, int old, double* out, double* batch) {
        // Every path from a source to an item has odd length. Retain just the
        // source-side mass at steps 2 and 4, and the item-side mass at step 3.
        p2[s-dst]={alpha,alpha};
        touched.push_back(s);
        Row src=view(s);
        visit(s,src,scale(s,src),[&](int v,Pair m){
            Row r=view(v);
            visit(v,r,m*scale(v,r),[&](int x, Pair b) {
                if (p2[x-dst].strict==0.) touched.push_back(x);
                p2[x-dst]+=b;
            });
        });
        for (int u: touched) {
            Row r=view(u);
            visit(u,r,p2[u-dst]*scale(u,r),[&](int v, Pair m){p3[v]+=m;});
        }
        for (int col=0;col<width;++col) {
            int v=ids[col];
            Row r=view(v);
            Pair total{};
            for (int j=r.begin; j<r.end; ++j) {
                auto e=edges[j];
                const int h=e.v;
                Pair& value=memo[h-dst];
                if (value.strict<0.) {
                    Row q=view(h);
                    Pair sum = h==s ? Pair{alpha,alpha} : Pair{};
                    int k=q.begin;
                    for (;k<base[h].end;++k) {
                        auto a=edges[k];
                        const Pair mass=p3[a.v];
                        if (mass.strict>0.) sum+=(mass*scale(a.v,view(a.v)))*a.weight;
                    }
                    for (;k<q.end;++k) {
                        auto a=edges[k];
                        sum.strict+=p3[a.v].strict*scale(a.v,view(a.v)).strict*a.weight;
                    }
                    value=sum*scale(h,q);
                    cached.push_back(h);
                }
                Pair add=value*e.weight;
                if (j>=base[v].end) add.paper=0.;
                total+=add;
                Pair& c=delivered[h-dst];
                if (c.strict==0. && add.strict>0.) used.push_back(h);
                c+=add;
            }
            Pair peak{}, squares{};
            for (int h: used) {
                Pair& c=delivered[h-dst];
                peak.strict=std::max(peak.strict,c.strict);
                peak.paper=std::max(peak.paper,c.paper);
                squares+=c*c;
                c={};
            }
            used.clear();
            out[3*col]=total.strict;
            out[3*col+1]=peak.strict;
            out[3*col+2]=squares.strict;
            if (col<old) {
                batch[3*col]=total.paper;
                batch[3*col+1]=peak.paper;
                batch[3*col+2]=squares.paper;
            }
        }
        for (int h: cached) memo[h-dst]={-1.,-1.};
        cached.clear();
        for (int u: touched) {
            Row r=view(u);
            for (int j=r.begin;j<r.end;++j) p3[edges[j].v]={};
            p2[u-dst]={};
        }
        touched.clear();
    }
};
} // namespace

extern "C" int score(const int* e, const int* ids, int width, int old, int nodes, int dst,
                     int first, int stop, const int* boundaries, int blocks, int threads,
                     double* out, double* batch) {
    const double start=omp_get_wtime();
    Graph g(e,nodes,first,stop);
    auto base=g.row;
    std::vector<int> changed;
    #pragma omp parallel num_threads(threads)
    {
        State state(nodes,dst);
        for (int k=0;k<blocks;k++) {
            int begin=boundaries[k], end=boundaries[k+1];
            #pragma omp single
            {
                for (int h: changed) base[h]=g.row[h];
                changed.clear();
                for (int i=g.cursor;i<end;++i) {
                    changed.push_back(e[3*i]);
                    changed.push_back(e[3*i+1]);
                }
                g.advance(end);
                if (k%10==0) std::fprintf(stderr,"Block %d/%d rows %d elapsed %.2fs\n",
                                          k,blocks,begin-first,omp_get_wtime()-start);
            }
            state.base=base.data();
            state.after=g.row.data();
            state.edges=g.edges.data();
            #pragma omp for schedule(dynamic,1)
            for (int i=begin;i<end;i++) {
                const int64_t q=i-first;
                state.t=e[3*i+2];
                state.score(e[3*i],ids+q*width,width,old,out+3*q*width,batch+3*q*old);
            }
        }
    }
    return 0;
}
