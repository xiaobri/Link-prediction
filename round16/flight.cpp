// One PPR step only. Reuse the chronological CSR and degree cursor from round 13.
#include "../round13/ppr.cpp"

extern "C" int flight_run(const int* e, const int64_t* rows, const int* ids,
                          int nodes, int n, int width, double alpha,
                          double half_life, int threads, double* out) {
    try {
        const auto time = [&](int i) { return e[3 * rows[i] + 2]; };
        const auto source = [&](int i) { return e[3 * rows[i]]; };
        Graph<double> g(e, nodes, rows[n-1], half_life, true);
        Cursor<double> initial(g);
        initial.before(g, time(0));
        // Round 7 stores consecutive lists for the same source and timestamp.
        std::vector<int> offsets{0};
        for (int i = 1; i < n; ++i) {
            if (source(i) != source(i-1) || time(i) != time(i-1)) offsets.push_back(i);
        }
        const int groups = int(offsets.size());
        offsets.push_back(n);
        #pragma omp parallel num_threads(threads)
        {
            Cursor<double> cursor(initial);
            std::vector<double> mass(nodes);
            #pragma omp for schedule(static)
            for (int i = 0; i < groups; ++i) {
                int first = offsets[i], u = source(first);
                cursor.before(g, time(first));
                std::fill(mass.begin(), mass.end(), 0.);
                if (cursor.degree[u] > 0.) {
                    const double scale = (1. - alpha) / cursor.degree[u];
                    // Each source-target pair appears in the same order on
                    // both sides of the undirected CSR. Scale *before* adding
                    // parallel events to preserve round 15's exact ties.
                    for (int j = g.start[u]; j < cursor.end[u]; ++j) {
                        const auto& edge = g.edges[j];
                        mass[edge.node] += scale * edge.weight;
                    }
                }
                // All non-restart mass arrives through one neighbor, u.
                const int64_t stop = int64_t(offsets[i+1]) * width;
                for (int64_t k = int64_t(first)*width; k < stop; ++k) {
                    const double value = mass[ids[k]];
                    out[3*k] = (ids[k] == u ? alpha : value);
                    out[3*k+1] = value;
                    out[3*k+2] = value * value;
                }
            }
        }
        return 0;
    } catch (const std::exception& exc) {
        std::fprintf(stderr, "Flight propagation error: %s\n", exc.what());
        return 1;
    }
}
