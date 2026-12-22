// Batched, bidirectional finite-step walks. One query per source and cutoff.
// Each edge stores the complete history of its undirected pair, so the last
// hop contributes exactly once per neighbor even for repeated interactions.
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <numeric>
#include <stdexcept>
#include <vector>
#include <memory>

namespace {
constexpr int batch = 128;
constexpr int chunk = 256;

void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

template<class T> struct Device {
    T* data = nullptr;
    void allocate(size_t n, const T* src=nullptr) {
        check(cudaMalloc(&data, sizeof(T)*std::max<size_t>(n,1)));
        if (src && n) check(cudaMemcpy(data, src, sizeof(T)*n, cudaMemcpyHostToDevice));
    }
    Device() = default;
    explicit Device(size_t n, const T* src=nullptr) { allocate(n,src); }
    ~Device() { cudaFree(data); }
};

struct __align__(16) Record {
    int id, changes;
    double base;
};

struct Data {
    const Record *vertex, *edge, *updates;
    const int2* tasks;
    int nodes, count;
    const int* sources;
    const int* times;
    double alpha;
    __device__ inline double get(Record v, int t) const {
        if (v.changes < 0) return v.base;
        int k = v.changes;
        Record z = updates[k];
        if (t <= z.id) return v.base;
        int end = z.changes;
        while (k+1 < end) {
            int mid=(k+end)/2;
            if (updates[mid].id < t) k=mid;
            else end=mid;
        }
        return updates[k].base;
    }
    __device__ inline double scale(int u, int t) const {
        double degree = get(vertex[u],t);
        return degree == 0. ? 0. : (1.-alpha)/degree;
    }
};

// The earliest query determines which edge and degree values are constant.
class History {
    Device<Record> vertex, edge, updates;
    Device<int2> tasks;
public:
    Device<double> a,b;
    Device<unsigned char> needed;
    Data data{};
    History(const int* e, int n, int nodes, const int* order, int t0, double alpha, double half) {
        std::vector<Record> v(nodes+1, Record{0,-1,0.});
        std::vector<Record> changes;
        std::vector<double> delta(n);
        std::vector<int> lengths(nodes,0);
        const auto u = [&](int k) {return std::min(e[3*k],e[3*k+1]);};
        const auto w = [&](int k) {return std::max(e[3*k],e[3*k+1]);};
        for (int j=0; j<n; ++j) {
            int k=order[j], x=u(k), y=w(k);
            if (x==y) continue;
            if (j==0 || x!=u(order[j-1]) || y!=w(order[j-1])) {
                ++v[x+1].id;
                ++v[y+1].id;
            }
            if (e[3*k+2]>=t0) {
                ++lengths[x];
                ++lengths[y];
            }
        }
        int offset=0;
        for (int x=0;x<nodes;++x) {
            v[x+1].id+=v[x].id;
            if (lengths[x]) {
                v[x].changes=offset;
                offset+=lengths[x];
            }
        }
        changes.resize(offset);
        std::vector<Record> edges(v[nodes].id);
        std::vector<int> next(nodes);
        for (int x=0;x<nodes;++x) next[x]=v[x].id;
        for (int j=0; j<n;) {
            int k=order[j], x=u(k), y=w(k);
            if (x==y) { ++j; continue; }
            Record val{0,-1,0.};
            double cur=0.;
            do {
                k=order[j];
                int t=e[3*k+2];
                double prev=cur;
                cur = half>0. ? std::exp2((double(t)-e[2])/half) : prev+1.;
                delta[k]=cur-prev;
                if (t<t0) val.base=cur;
                else {
                    if (val.changes<0) val.changes=int(changes.size());
                    changes.push_back(Record{t,0,cur});
                }
                ++j;
            } while (j<n && x==u(order[j]) && y==w(order[j]));
            if (val.changes>=0) changes[val.changes].changes=int(changes.size());
            val.id=y; edges[next[x]++]=val;
            val.id=x; edges[next[y]++]=val;
        }
        for (int x=0;x<nodes;++x) next[x]=v[x].changes;
        std::vector<double> d(nodes,0.);
        for (int k=0;k<n;++k) {
            if (e[3*k]==e[3*k+1]) continue;
            int t=e[3*k+2];
            for (int x : {e[3*k],e[3*k+1]}) {
                d[x]+=delta[k];
                if (t<t0) v[x].base=d[x];
                else changes[next[x]++]={t,v[x].changes+lengths[x],d[x]};
            }
        }
        std::vector<int2> chunks;
        for (int x=0;x<nodes;++x)
            for (int j=v[x].id;j<v[x+1].id;j+=chunk)
                chunks.push_back({x,j});
        vertex.allocate(v.size(),v.data());
        edge.allocate(edges.size(),edges.data());
        updates.allocate(changes.size(),changes.data());
        tasks.allocate(chunks.size(),chunks.data());
        data={vertex.data,edge.data,updates.data,tasks.data,nodes,int(chunks.size()),nullptr,nullptr,alpha};
        a.allocate(size_t(nodes)*batch);
        b.allocate(size_t(nodes)*batch);
        needed.allocate(size_t(nodes)*batch);
    }
};

__global__ void seed(Data g, double* p) {
    int q=blockIdx.x;
    int u=g.sources[q];
    p[q*g.nodes+u]=1.;
}

// Lanes probe adjacent vertices. Only active rows generate a warp's worth
// of edge visits, with long rows decomposed into independent bounded tasks.
template<bool pull>
__global__ void propagate(Data g, const double* p, double* next, const unsigned char* mask) {
    int q=blockIdx.y, t=g.times[q], lane=threadIdx.x&31;
    int tid=blockIdx.x*blockDim.x+threadIdx.x;
    int2 task=tid<g.count ? g.tasks[tid] : make_int2(0,0);
    int u=task.x;
    int pos=q*g.nodes+u;
    bool active=tid<g.count && (pull ? mask[pos]!=0 : (p[pos]>0. || u==g.sources[q]));
    unsigned bits=__ballot_sync(0xffffffff,active);
    double raw=0.;
    if (!pull && active) raw=p[pos]*g.scale(u,t);
    while (bits) {
        int i=__ffs(bits)-1;
        bits &= bits-1;
        int v=__shfl_sync(0xffffffff,u,i);
        int first=__shfl_sync(0xffffffff,task.y,i);
        int end=min(first+chunk,g.vertex[v+1].id);
        double value=__shfl_sync(0xffffffff,raw,i);
        double sum=0.;
        for (int j=first+lane;j<end;j+=32) {
            Record e=g.edge[j];
            double w=g.get(e,t);
            int idx=q*g.nodes+e.id;
            if constexpr (pull) sum += p[idx]*w;
            else if (w>0.) atomicAdd(next+idx,value*w);
        }
        if constexpr (pull) {
            for (int k=16;k;k/=2) sum+=__shfl_down_sync(0xffffffff,sum,k);
            if (lane==0) atomicAdd(next+q*g.nodes+v,sum);
        }
    }
}

__global__ void restart(Data g,double* p) {
    int q=blockIdx.x;
    p[q*g.nodes+g.sources[q]]+=g.alpha;
}

__global__ void normalize(Data g,double* p) {
    int q=blockIdx.y,u=blockIdx.x*blockDim.x+threadIdx.x;
    if (u>=g.nodes) return;
    int j=q*g.nodes+u;
    double value=p[j];
    if (value>0.) p[j]=value*g.scale(u,g.times[q]);
}

template<bool output>
__global__ void measure(Data g,int n,int width,int base,const int* mapping,const int* ids,
                        unsigned char* mask,const double* p,double* out) {
    int j=blockIdx.x*(blockDim.x/32)+threadIdx.x/32;
    if (j>=n) return;
    int q=mapping[j/width]-base, u=ids[j], lane=threadIdx.x&31;
    double sum=0., peak=0., sq=0.;
    for (int k=g.vertex[u].id+lane;k<g.vertex[u+1].id;k+=32) {
        Record e=g.edge[k];
        int x=q*g.nodes+e.id;
        if constexpr (output) {
            double add=p[x]*g.get(e,g.times[q]);
            sum+=add;
            peak=fmax(peak,add);
            sq+=add*add;
        } else mask[x]=1;
    }
    if constexpr (output) {
        for (int k=16;k;k/=2) {
            sum+=__shfl_down_sync(0xffffffff,sum,k);
            peak=fmax(peak,__shfl_down_sync(0xffffffff,peak,k));
            sq+=__shfl_down_sync(0xffffffff,sq,k);
        }
        if (lane==0) {
            out[3*j]=sum+(u==g.sources[q]?g.alpha:0.);
            out[3*j+1]=peak;
            out[3*j+2]=sq;
        }
    }
}
} // namespace

extern "C" void* medium_init(const int* e,int n,int nodes,const int* order,int t0,
                              double alpha,double half) {
    try {
        return new History(e,n,nodes,order,t0,alpha,half);
    } catch (const std::exception& exc) {
        std::fprintf(stderr,"medium_init failed %s\n",exc.what());
        return nullptr;
    }
}
extern "C" void medium_free(History* h) { delete h; }

extern "C" int medium_run(History* h, int groups, int width, int steps, int bipartite, const int* sources,
                           const int* times, const int* bounds, const int* mapping, const int* ids,
                           double* output) {
    try {
        Data g=h->data;
        int n=bounds[groups];
        Device<int> src(groups,sources), ts(groups,times), idx(n,mapping), cand(n*width,ids);
        Device<double> out(size_t(n)*width*3);
        g.sources=src.data;
        g.times=ts.data;
        for(int base=0;base<groups;base+=batch) {
            int b=std::min(groups-base,batch);
            g.sources=src.data+base;
            g.times=ts.data+base;
            int first=bounds[base], count=width*(bounds[base+b]-first);
            const int *lists=idx.data+first, *targets=cand.data+size_t(width)*first;
            double* results=out.data+size_t(width)*first*3;
            size_t entries=size_t(g.nodes)*b;
            double *p=h->a.data,*next=h->b.data;
            check(cudaMemset(p,0,entries*sizeof(double)));
            check(cudaMemset(h->needed.data,0,entries));
            seed<<<b,1>>>(g,p);
            measure<false><<<(count+3)/4,128>>>(g,count,width,base,lists,targets,h->needed.data,p,results);
            if (g.count) {
                for(int k=1;k<steps-1;++k) {
                    check(cudaMemset(next,0,entries*sizeof(double)));
                    propagate<false><<<dim3((g.count+127)/128,b),128>>>(g,p,next,nullptr);
                    // Odd-length walks to the opposite side never include
                    // a restart on an odd step in a bipartite graph.
                    if (!bipartite || k%2==0) restart<<<b,1>>>(g,next);
                    std::swap(p,next);
                }
                normalize<<<dim3((g.nodes+255)/256,b),256>>>(g,p);
                check(cudaMemset(next,0,entries*sizeof(double)));
                propagate<true><<<dim3((g.count+127)/128,b),128>>>(g,p,next,h->needed.data);
            } else check(cudaMemset(next,0,entries*sizeof(double)));
            restart<<<b,1>>>(g,next);
            normalize<<<dim3((g.nodes+255)/256,b),256>>>(g,next);
            measure<true><<<(count+3)/4,128>>>(g,count,width,base,lists,targets,h->needed.data,next,results);
            check(cudaGetLastError());
        }
        check(cudaMemcpy(output,out.data,size_t(n)*width*3*sizeof(double),cudaMemcpyDeviceToHost));
        return 0;
    } catch (const std::exception& exc) {
        std::fprintf(stderr,"medium_run failed %s\n",exc.what());
        return 1;
    }
}
