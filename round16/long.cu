// Share Round 15's chronological pair prefixes and deterministic reductions.
#include "../round15/long.cu"

namespace {
// At step one p is supported on the source and its direct neighbors only.
// The index has no loops and one entry per pair, hence no write conflicts.
__global__ void first_hop(int n, const int* sources, const int* rows, const Edge* edges,
                          const double* varying, double alpha, const double* scale, double* p) {
    int q = blockIdx.x;
    if (q >= n) return;
    int src = sources[q];
    size_t pos = size_t(src)*B+q;
    double multiplier = scale[pos];
    if (threadIdx.x == 0) p[pos] = alpha * multiplier;
    for (int i = rows[src]+threadIdx.x; i < rows[src+1]; i += blockDim.x) {
        Edge e = edges[i];
        size_t dst = size_t(e.neighbor)*B+q;
        p[dst] = (weight(e, q, varying) * multiplier) * scale[dst];
    }
}

// Consecutive lists may share a source at the same snapshot. Preserve all
// candidate positions and the warp reduction order used for the sampled run.
__global__ void measure_lists(int size, int width, int first, const int* group, const int* ids,
                              const int* sources, const int* rows, const Edge* edges,
                              const double* varying, double alpha, const double* p, double* out) {
    int k = (blockIdx.x*blockDim.x + threadIdx.x) / 32;
    if (k >= size) return;
    int q = group[k/width] - first, target = ids[k], lane = threadIdx.x % 32;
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

extern "C" int grouped_run(int device, int nodes, int pairs, int events, int chunks,
                           int offset, int queries, int width, int steps, int split, double alpha,
                           const int* ptr, const int* active, const double* weights,
                           const int2* neighbors, const int* rows, const int2* segments,
                           const int* starts, const int* sources, const int* bounds,
                           const int* groups, const int* ids, double* output) {
    try {
        check(cudaSetDevice(device));
        int lists = bounds[queries];
        Buffer<int> off(pairs+1, ptr), act(events, active), row(nodes+1, rows);
        Buffer<int> begins(nodes+1, starts), src(queries+B), cand(size_t(lists)*width, ids);
        Buffer<int> group(lists, groups);
        check(cudaMemcpy(src.ptr, sources, queries*sizeof(int), cudaMemcpyHostToDevice));
        check(cudaMemset(src.ptr+queries, 0xff, B*sizeof(int)));
        Buffer<int2> adj(2*pairs, neighbors), seg(chunks, segments);
        Buffer<double> w(events, weights), varying(size_t(pairs)*B), parts(size_t(chunks)*B);
        Buffer<double> scale(size_t(nodes)*B), p(size_t(nodes)*B), out(size_t(lists)*width*3);
        Buffer<Edge> summary(pairs), edges(2*pairs);
        const int blocks = std::max(1, (pairs + 255)/256);
        prefix<<<blocks,256>>>(pairs, off.ptr, w.ptr);
        for (int b = 0; b < queries; b += B) {
            int end = std::min(queries, b+B);
            history<<<blocks,256>>>(pairs, offset+b, off.ptr, act.ptr, w.ptr, summary.ptr, varying.ptr);
            orient<<<2*blocks,256>>>(2*pairs, adj.ptr, summary.ptr, edges.ptr);
            gather<true><<<chunks,B>>>(seg.ptr, edges.ptr, varying.ptr, nullptr, parts.ptr);
            merge<true><<<nodes,B>>>(begins.ptr, src.ptr+b, alpha, parts.ptr, scale.ptr, p.ptr);
            if (steps > 1) {
                first_hop<<<B,256>>>(end-b, src.ptr+b, row.ptr, edges.ptr, varying.ptr,
                                     alpha, scale.ptr, p.ptr);
            }
            for (int step = 2; step < steps; ++step) {
                // With disjoint roles and zero restart, odd and even steps
                // have disjoint support. Overwrite only the receiving side.
                const int lo = split && step%2 ? split : 0;
                const int hi = split && !(step%2) ? split : nodes;
                const int begin = starts[lo], count = starts[hi] - begin;
                gather<false><<<count,B>>>(seg.ptr+begin, edges.ptr, varying.ptr, p.ptr,
                                            parts.ptr+size_t(begin)*B);
                merge<false><<<hi-lo,B>>>(begins.ptr+lo, src.ptr+b, alpha, parts.ptr,
                                           scale.ptr+size_t(lo)*B, p.ptr+size_t(lo)*B);
            }
            int n = (bounds[end] - bounds[b]) * width;
            size_t start = size_t(bounds[b]) * width;
            measure_lists<<<(n+3)/4,128>>>(n, width, b, group.ptr+bounds[b], cand.ptr+start,
                                           src.ptr+b, row.ptr, edges.ptr, varying.ptr,
                                           alpha, p.ptr, out.ptr+3*start);
            check(cudaGetLastError());
        }
        check(cudaMemcpy(output, out.ptr, size_t(lists)*width*3*sizeof(double),
                         cudaMemcpyDeviceToHost));
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "grouped_run failed: %s\n", e.what());
        return 1;
    }
}
