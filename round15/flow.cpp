// Reuse the frozen historical graph and exact partial propagations. No old
// file is modified. The last increment at each candidate is instrumented.
#include "../round13/ppr.cpp"

namespace {
#ifdef WIDE_EXPONENT
using Real = long double;
#else
using Real = double;
#endif
struct Flow : Workspace<Real> {
    std::vector<Real> contributions;
    std::vector<int> used;

    Flow(const Graph<Real>& graph, const Cursor<Real>& initial, double restart)
        : Workspace<Real>(graph, initial, restart), contributions(graph.start.size()) {}

    template<int depth>
    void measure(int target, int source, double* out) {
        Real value = target == source ? alpha : 0.;
        for (int i = g.start[target]; i < cursor.end[target]; ++i) {
            const auto& edge = g.edges[i];
            const int h = edge.node;
            Real incoming;
            if constexpr (depth == 1) {
                incoming = p[h];
            } else if constexpr (depth == 2) {
                if (memo[h] < 0.) {
                    memo[h] = pull<1>(h, source) * (1. - alpha) / cursor.degree[h];
                    cached.push_back(h);
                }
                incoming = memo[h];
            } else {
                incoming = pull<2>(h, source) * (1. - alpha) / cursor.degree[h];
            }
            const Real add = incoming * edge.weight;
            value += add;
            if (add > 0.) {
                if (contributions[h] == 0.) used.push_back(h);
                contributions[h] += add;
            }
        }
        Real peak = 0., squares = 0.;
        for (int h : used) {
            const Real mass = contributions[h];
            peak = std::max(peak, mass);
            squares += mass * mass;
            contributions[h] = 0.;
        }
        used.clear();
        out[0] = value;
        out[1] = peak;
        out[2] = squares;
    }

    void score_group(int source, int steps, const int* ids, const int* group,
                     int count, int width, double* out) {
        const int depth = steps >= 9 ? 3 : steps >= 5 ? 2 : 1;
        p[source] = 1.;
        active.push_back(source);
        for (int k = 0; k < steps - depth; ++k) advance(source);
        for (int u : active) {
            if (cursor.degree[u] > 0.) p[u] = p[u] * (1. - alpha) / cursor.degree[u];
        }
        for (int i = 0; i < count; ++i) {
            const int64_t offset = int64_t(group[i]) * width;
            for (int j = 0; j < width; ++j) {
                const int target = ids[offset + j];
                auto dst = out + 3 * (offset + j);
                if (depth == 1) measure<1>(target, source, dst);
                else if (depth == 2) measure<2>(target, source, dst);
                else measure<3>(target, source, dst);
            }
        }
        for (int u : active) p[u] = 0.;
        active.clear();
        for (int v : cached) memo[v] = -1.;
        cached.clear();
    }
};
} // namespace

extern "C" int flow_run(const int* e, const int64_t* rows, const int* ids,
                        int nodes, int n, int width, int steps, double alpha,
                        double half_life, bool sum, int threads, double* out) {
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
        #pragma omp parallel num_threads(threads)
        {
            Flow w(g, initial, alpha);
            while (true) {
                const int k = next.fetch_add(1, std::memory_order_relaxed);
                if (k >= groups) break;
                const int row = order[offsets[k]];
                w.cursor.before(g, time(row));
                w.score_group(source(row), steps, ids, order.data() + offsets[k],
                              offsets[k+1] - offsets[k], width, out);
                if (groups > 500 && k % std::max(100, groups / 15) == 0) {
                    std::fprintf(stderr, "Group %d/%d elapsed %.2fs\n", k, groups,
                                 omp_get_wtime() - start);
                }
            }
        }
        return 0;
    } catch (const std::exception& exc) {
        std::fprintf(stderr, "Flow error: %s\n", exc.what());
        return 1;
    }
}
