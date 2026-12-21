// Time-decay PPR, Fei et al. (arXiv:2610.38385), Eq. 2. CPU, float64 scores.
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <numeric>
#include <stdexcept>
#include <unordered_map>
#include <vector>
#include <omp.h>

namespace {
template<class Real>
struct Edge {
    int node;
    Real weight;
};

// CSR storage is shared. A thread may visit only the chronological prefix of
// each row exposed by its private cursor. Later edge data never enter a score.
template<class Real>
struct Graph {
    std::vector<int> start;
    std::vector<Edge<Real>> edges;
    std::vector<Real> delta;
    const int* events;

    Graph(const int* e, int nodes, int64_t n, double half_life, bool sum)
        : start(nodes + 1), delta(n), events(e) {
        std::unordered_map<uint64_t, Real> latest;
        if (!sum) latest.reserve(n);
        for (int64_t i = 0; i < n; ++i) {
            const int u = e[3*i], v = e[3*i+1];
            if (u == v) continue;
            // Cancel a common time factor under row normalization. For last,
            // successive increments telescope to the latest edge weight.
            const Real w = std::exp2((Real(e[3*i+2]) - e[2]) / half_life);
            delta[i] = w;
            if (!sum) {
                const auto key = (uint64_t(std::min(u, v)) << 32) + std::max(u, v);
                auto& prev = latest[key];
                delta[i] -= prev;
                prev = w;
            }
            if (delta[i] > 0.) {
                ++start[u+1];
                ++start[v+1];
            }
        }
        std::partial_sum(start.begin(), start.end(), start.begin());
        edges.resize(start.back());
        auto pos = start;
        for (int64_t i = 0; i < n; ++i) {
            if (delta[i] == 0.) continue;
            const int u = e[3*i], v = e[3*i+1];
            edges[pos[u]++] = {v, delta[i]};
            edges[pos[v]++] = {u, delta[i]};
        }
    }
};

template<class Real>
struct Cursor {
    std::vector<int> end;
    std::vector<Real> degree;
    int64_t history = 0;

    explicit Cursor(const Graph<Real>& g) : end(g.start), degree(end.size()) {}

    void before(const Graph<Real>& g, int time) {
        for (; g.events[3*history+2] < time; ++history) {
            const Real w = g.delta[history];
            if (w == 0.) continue;
            const int u = g.events[3*history], v = g.events[3*history+1];
            ++end[u];
            ++end[v];
            degree[u] += w;
            degree[v] += w;
        }
    }
};

template<class Real>
struct Workspace {
    const Graph<Real>& g;
    Cursor<Real> cursor;
    std::vector<Real> p, q, memo;
    std::vector<int> active, touched, cached;
    const double alpha;

    Workspace(const Graph<Real>& graph, const Cursor<Real>& initial, double restart)
        : g(graph), cursor(initial), p(g.start.size()), q(p.size()),
          memo(p.size(), -1.), alpha(restart) {}

    // Sparse push for the first steps, resetting only visited nodes.
    void advance(int source) {
        if (alpha > 0) {
            q[source] = alpha;
            touched.push_back(source);
        }
        for (int u : active) {
            const Real deg = cursor.degree[u];
            if (deg > 0.) {
                const Real scaled = p[u] * (1. - alpha) / deg;
                for (int j = g.start[u]; j < cursor.end[u]; ++j) {
                    const auto& e = g.edges[j];
                    auto& cell = q[e.node];
                    const Real add = scaled * e.weight;
                    if (cell == 0. && add > 0.) touched.push_back(e.node);
                    cell += add;
                }
            }
            p[u] = 0.;
        }
        p.swap(q);
        active.swap(touched);
        touched.clear();
    }

    // At the meeting layer p[u] already includes (1-alpha) / degree[u].
    // Only pull the final steps needed by the candidate set. Cache repeated
    // one-step results across all candidates of this source and timestamp.
    template<int depth>
    Real pull(int target, int source) {
        Real z = target == source ? alpha : 0.;
        for (int j = g.start[target]; j < cursor.end[target]; ++j) {
            const auto& e = g.edges[j];
            if constexpr (depth == 1) {
                z += p[e.node] * e.weight;
            } else if constexpr (depth == 2) {
                Real& value = memo[e.node];
                if (value < 0.) {
                    value = pull<1>(e.node, source) * (1. - alpha) / cursor.degree[e.node];
                    cached.push_back(e.node);
                }
                z += value * e.weight;
            } else {
                z += (pull<depth-1>(e.node, source) * (1. - alpha) / cursor.degree[e.node]) * e.weight;
            }
        }
        return z;
    }

    void score(int source, int steps, const int* ids, const int* rows,
               int count, int width, double* out) {
        const int depth = steps >= 9 ? 3 : steps >= 5 ? 2 : 1;
        p[source] = 1.;
        active.push_back(source);
        for (int k = 0; k < steps - depth; ++k) advance(source);
        for (int u : active) {
            if (cursor.degree[u] > 0.) p[u] = p[u] * (1. - alpha) / cursor.degree[u];
        }
        for (int i = 0; i < count; ++i) {
            const int64_t offset = int64_t(rows[i]) * width;
            for (int j = 0; j < width; ++j) {
                const int target = ids[offset + j];
                out[offset + j] = depth == 1 ? pull<1>(target, source)
                                  : depth == 2 ? pull<2>(target, source) : pull<3>(target, source);
            }
        }
        for (int u : active) p[u] = 0.;
        active.clear();
        for (int v : cached) memo[v] = -1.;
        cached.clear();
    }
};

template<class Real>
int evaluate(const int* e, const int64_t* rows, const int* ids,
             int nodes, int n, int width, int steps, double alpha,
             double half_life, bool sum, int threads, bool verbose,
             double* scores, double* propagation_seconds) {
    try {
        const auto start = omp_get_wtime();
        const auto time = [&](int r) { return e[3 * rows[r] + 2]; };
        const auto source = [&](int r) { return e[3 * rows[r]]; };
        Graph<Real> g(e, nodes, rows[n-1], half_life, sum);
        Cursor<Real> initial(g);
        initial.before(g, time(0));
        std::vector<int> order(n);
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(), [&](int a, int b) {
            return time(a) == time(b) ? source(a) < source(b) : time(a) < time(b);
        });
        std::vector<int> offsets{0};
        for (int k = 1; k < n; ++k) {
            if (time(order[k]) != time(order[k-1]) || source(order[k]) != source(order[k-1]))
                offsets.push_back(k);
        }
        const int groups = int(offsets.size());
        offsets.push_back(n);
        std::atomic<int> next{0};
        double scoring_start = 0.;
        #pragma omp parallel num_threads(threads)
        {
            Workspace<Real> w(g, initial, alpha);
            #pragma omp barrier
            #pragma omp master
            scoring_start = omp_get_wtime();
            #pragma omp barrier
            while (true) {
                // Each worker receives increasing times even under load balancing.
                const int k = next.fetch_add(1, std::memory_order_relaxed);
                if (k >= groups) break;
                const int row = order[offsets[k]];
                w.cursor.before(g, time(row));
                w.score(source(row), steps, ids, order.data() + offsets[k],
                        offsets[k+1] - offsets[k], width, scores);
                if (verbose && k % 2000 == 0) {
                    std::fprintf(stderr, "PPR group %d/%d, time %d, history %lld, elapsed %.2fs\n",
                                 k, groups, time(row), static_cast<long long>(w.cursor.history),
                                 omp_get_wtime() - start);
                }
            }
            #pragma omp barrier
            #pragma omp master
            *propagation_seconds = omp_get_wtime() - scoring_start;
        }
        return 0;
    } catch (const std::exception& exc) {
        std::fprintf(stderr, "PPR error: %s\n", exc.what());
        return 1;
    }
}

}  // namespace

// Arguments and array shapes are validated before entering the native function.
extern "C" int ppr_run(const int* e, const int64_t* rows, const int* ids,
                       int nodes, int n, int width, int steps, double alpha,
                       double half_life, bool sum, int threads, bool verbose,
                       double* scores, double* propagation_seconds) {
    // Taobao uses a one-day half-life with widely separated timestamps.
    // Select the wider exponent range from the fixed setting alone.
    const auto run = half_life <= 86400. ? evaluate<long double> : evaluate<double>;
    return run(e, rows, ids, nodes, n, width, steps, alpha, half_life, sum,
               threads, verbose, scores, propagation_seconds);
}
