// Exact per-query histories. Each warp processes adjacent queries for one CSR segment.
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <stdexcept>

namespace {
constexpr int B = 128;

void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

template<class T> struct Buffer {
    T* ptr = nullptr;
    explicit Buffer(size_t count, const T* src = nullptr) {
        check(cudaMalloc(&ptr, sizeof(T) * std::max<size_t>(1, count)));
        if (src && count) check(cudaMemcpy(ptr, src, sizeof(T) * count, cudaMemcpyHostToDevice));
    }
    ~Buffer() { cudaFree(ptr); }
};

struct __align__(16) Edge {
    int neighbor, varying;
    double fixed;
};

// Chronologically sorted parallel events in the same undirected pair.
__global__ void prefix(int m, const int* offsets, double* weights) {
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= m) return;
    double s = 0.;
    for (int j = offsets[e]; j < offsets[e+1]; ++j) {
        s += weights[j];
        weights[j] = s;
    }
}

// An event's activation is the first query with strictly later timestamp.
// Constant weights are shared by all columns. Only changed pairs use a vector.
__global__ void history(int m, int first, const int* offsets, const int* active,
                        const double* weights, Edge* summary, double* varying) {
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= m) return;
    const int begin = offsets[e], end = offsets[e+1];
    int lo = begin, hi = end;
    while (lo < hi) {
        int mid = (lo + hi) / 2;
        if (active[mid] <= first) lo = mid + 1;
        else hi = mid;
    }
    double s = lo > begin ? weights[lo-1] : 0.;
    if (lo == end || active[lo] >= first + B) {
        summary[e] = Edge{0, -1, s};
        return;
    }
    summary[e] = Edge{0, e, 0.};
    for (int q = 0; q < B; ++q) {
        while (lo < end && active[lo] <= first + q) s = weights[lo++];
        varying[size_t(e)*B + q] = s;
    }
}

__global__ void orient(int count, const int2* neighbors, const Edge* summary, Edge* edges) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const int2 item = neighbors[i];
    Edge edge = summary[item.y];
    edge.neighbor = item.x;
    edges[i] = edge;
}

__device__ double weight(Edge e, int q, const double* varying) {
    return e.varying < 0 ? e.fixed : varying[size_t(e.varying)*B + q];
}

// Split high-degree vertices into short segments to bound warp imbalance.
template<bool degree>
__global__ void gather(const int2* segments, const Edge* edges, const double* varying,
                       const double* p, double* parts) {
    const int q = threadIdx.x;
    const int2 range = segments[blockIdx.x];
    double value = 0.;
    for (int i = range.x; i < range.y; ++i) {
        const Edge e = edges[i];
        const double w = weight(e, q, varying);
        if constexpr (degree) value += w;
        else value += w * p[size_t(e.neighbor)*B + q];
    }
    parts[size_t(blockIdx.x)*B + q] = value;
}

// p[u,q] stores (1-alpha) * probability[u,q] / degree[u,q].
template<bool degree>
__global__ void merge(const int* starts, const int* sources, double alpha, const double* parts,
                      double* scale, double* p) {
    const int u = blockIdx.x, q = threadIdx.x;
    const size_t j = size_t(u)*B + q;
    double s = 0.;
    for (int i = starts[u]; i < starts[u+1]; ++i) s += parts[size_t(i)*B + q];
    if constexpr (degree) {
        scale[j] = s ? (1.-alpha)/s : 0.;
        p[j] = u == sources[q] ? scale[j] : 0.;
    } else {
        p[j] = (s + (u == sources[q] ? alpha : 0.)) * scale[j];
    }
}

__global__ void measure(int size, int width, const int* ids, const int* sources,
                        const int* rows, const Edge* edges, const double* varying,
                        double alpha, const double* p, double* out) {
    int k = (blockIdx.x*blockDim.x + threadIdx.x) / 32;
    if (k >= size) return;
    const int q = k/width, target = ids[k], lane = threadIdx.x % 32;
    double score = 0., peak = 0., sq = 0.;
    for (int i = rows[target]+lane; i < rows[target+1]; i += 32) {
        const Edge e = edges[i];
        const double x = weight(e, q, varying) * p[size_t(e.neighbor)*B + q];
        score += x;
        peak = fmax(peak, x);
        sq += x*x;
    }
    for (int d = 16; d; d /= 2) {
        score += __shfl_down_sync(0xffffffff, score, d);
        peak = fmax(peak, __shfl_down_sync(0xffffffff, peak, d));
        sq += __shfl_down_sync(0xffffffff, sq, d);
    }
    if (lane == 0) {
        out[3*k] = score + (target == sources[q] ? alpha : 0.);
        out[3*k+1] = peak;
        out[3*k+2] = sq;
    }
}
}  // namespace

extern "C" int long_run(int device, int nodes, int pairs, int events, int chunks,
                        int queries, int width, int steps, double alpha,
                        const int* ptr, const int* active, const double* weights,
                        const int2* neighbors, const int* rows, const int2* segments,
                        const int* starts, const int* sources, const int* ids, double* output) {
    try {
        check(cudaSetDevice(device));
        const auto start = std::chrono::steady_clock::now();
        Buffer<int> off(pairs+1, ptr), act(events, active), row(nodes+1, rows);
        Buffer<int> begins(nodes+1, starts), src(queries+B), cand(queries*width, ids);
        check(cudaMemcpy(src.ptr, sources, queries*sizeof(int), cudaMemcpyHostToDevice));
        check(cudaMemset(src.ptr+queries, 0xff, B*sizeof(int)));
        Buffer<int2> adj(2*pairs, neighbors), seg(chunks, segments);
        Buffer<double> w(events, weights), varying(size_t(pairs)*B), parts(size_t(chunks)*B);
        Buffer<double> scale(size_t(nodes)*B), p(size_t(nodes)*B), out(size_t(queries)*width*3);
        Buffer<Edge> summary(pairs), edges(2*pairs);
        const int blocks = std::max(1, (pairs + 255)/256);
        prefix<<<blocks,256>>>(pairs, off.ptr, w.ptr);
        for (int b = 0; b < queries; b += B) {
            history<<<blocks,256>>>(pairs, b, off.ptr, act.ptr, w.ptr, summary.ptr, varying.ptr);
            orient<<<2*blocks,256>>>(2*pairs, adj.ptr, summary.ptr, edges.ptr);
            gather<true><<<chunks,B>>>(seg.ptr, edges.ptr, varying.ptr, nullptr, parts.ptr);
            merge<true><<<nodes,B>>>(begins.ptr, src.ptr+b, alpha, parts.ptr, scale.ptr, p.ptr);
            for (int step = 1; step < steps; ++step) {
                gather<false><<<chunks,B>>>(seg.ptr, edges.ptr, varying.ptr, p.ptr, parts.ptr);
                merge<false><<<nodes,B>>>(begins.ptr, src.ptr+b, alpha, parts.ptr, scale.ptr, p.ptr);
            }
            int n = std::min(B, queries-b) * width;
            measure<<<(n+3)/4,128>>>(n, width, cand.ptr+b*width, src.ptr+b, row.ptr,
                                     edges.ptr, varying.ptr, alpha, p.ptr, out.ptr+3*b*width);
            check(cudaGetLastError());
            if (b == 0 || (b+B) % 1024 == 0 || b+B >= queries) {
                check(cudaDeviceSynchronize());
                const auto elapsed = std::chrono::steady_clock::now() - start;
                std::fprintf(stderr, "Strict flow %d/%d, %.3f s\n", std::min(b+B, queries),
                             queries, std::chrono::duration<double>(elapsed).count());
            }
        }
        check(cudaMemcpy(output, out.ptr, size_t(queries)*width*3*sizeof(double),
                         cudaMemcpyDeviceToHost));
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "long_run failed: %s\n", e.what());
        return 1;
    }
}
