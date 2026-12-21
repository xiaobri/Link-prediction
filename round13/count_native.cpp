// Strict-timestamp implementation of Qarkaxhija & Scholtes, arXiv:2609.35364.
// Rolling counts are stored in double precision. Cached features use float32.
#include <pybind11/numpy.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <random>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace py = pybind11;
using namespace std;
template<class T> using Matrix = py::array_t<T, py::array::c_style>;
constexpr int K = 5, D = 12;
using Feature = array<float, D>;
using Weight = array<double, D>;

struct Cell {
    double mass = 0;
    int last = -1;

    double get(int t, double tau) const {
        return last < 0 ? 0 : mass * exp((last - t) / tau);
    }

    void add(int t, double tau) {
        mass = get(t, tau) + 1;
        last = t;
    }
};

struct Row {
    Cell total;
    unordered_map<int, Cell> cells;

    Cell at(int z) const {
        auto it = cells.find(z);
        return it == cells.end() ? Cell{} : it->second;
    }

    bool add(int z, int t, double tau) {
        total.add(t, tau);
        auto &cell = cells[z];
        bool novel = cell.last < 0;
        cell.add(t, tau);
        return novel;
    }
};

struct Node {
    array<int, K> recent{};
    int length = 0, predecessors = 0;
    Cell popularity;
    Row visits, transitions, co;
};

struct CountHistory {
    vector<Node> nodes;
    int vocabulary, latest = -1;
    double tau, recency;
    bool extended;
    int64_t distinct = 0;
    Cell population;

    CountHistory(int n, int v, double duration, double scale, bool all)
        : nodes(n), vocabulary(v), tau(duration), recency(scale), extended(all) {
        if (n <= 0 || v <= 0 || duration <= 0 || scale <= 0)
            throw invalid_argument("Invalid vocabulary or decay");
    }

    void add(int u, int z, int t) {
        Node &source = nodes[u];
        population.add(t, tau);
        nodes[z].popularity.add(t, tau);
        source.visits.add(z, t, tau);
        if (source.length) {
            if (nodes[source.recent[0]].transitions.add(z, t, tau)) {
                ++nodes[z].predecessors;
                ++distinct;
            }
            for (int k = 0; k < source.length; ++k)
                nodes[source.recent[k]].co.add(z, t, tau);
        }
        source.length = min(K, source.length + 1);
        for (int k = source.length - 1; k > 0; --k)
            source.recent[k] = source.recent[k - 1];
        source.recent[0] = z;
        latest = t;
    }

    // At most two variants per query. Reuse the lookups across backoffs.
    void encode(int u, int z, int t, int mode, Feature *out) const {
        const Node &source = nodes[u], &dest = nodes[z];
        const Cell visit = source.visits.at(z);
        const double marginal = (dest.popularity.get(t, tau) + 1)
                              / (population.get(t, tau) + vocabulary);
        const double continuation = (dest.predecessors + 1.) / (distinct + vocabulary);
        double co = 0, den = 1;
        double trans[K], totals[K];
        for (int k = 0; k < source.length; ++k) {
            const Node &last = nodes[source.recent[k]];
            trans[k] = last.transitions.at(z).get(t, tau);
            totals[k] = last.transitions.total.get(t, tau) + 1;
            co += last.co.at(z).get(t, tau);
            den += last.co.total.get(t, tau);
        }
        Feature common{};
        common[0] = log(marginal);
        if (visit.last >= 0) {
            double dt = (visit.last - t) / recency;
            common[8] = exp(dt);
            if (extended) {
                common[10] = exp(10 * dt);
                common[11] = exp(.1 * dt);
            }
        }
        if (extended && dest.popularity.last >= 0)
            common[9] = exp((dest.popularity.last - t) / recency);
        for (int m = 0; m < (mode == -1 ? 2 : 1); ++m) {
            double backoff = mode == 1 || m == 1 ? continuation : marginal;
            Feature &x = out[m];
            x = common;
            x[1] = log((visit.get(t, tau) + backoff) / (source.visits.total.get(t, tau) + 1));
            for (int k = 0; k < source.length; ++k)
                x[2+k] = log((trans[k] + backoff) / totals[k]);
            x[7] = log((co + backoff) / den);
        }
    }

    // Rows index the supplied event slice. Calls must end on timestamp boundaries.
    // When training, each nonpositive column corresponds to one independent fit.
    Matrix<float> replay(Matrix<int> events, Matrix<int64_t> rows, Matrix<int> candidates,
                         int mode, bool training) {
        auto e = events.unchecked<2>();
        auto r = rows.unchecked<1>();
        auto ids = candidates.unchecked<2>();
        int n = e.shape(0), q = r.shape(0), c = ids.shape(1);
        if (e.shape(1) != 3 || ids.shape(0) != q || c < 2 || mode < -1 || mode > 1)
            throw invalid_argument("Invalid count panel dimensions or backoff");
        for (int i = 0; i < n; ++i) {
            if (e(i,2) <= latest || (i && e(i,2) < e(i-1,2)) || e(i,0) < 0 ||
                e(i,1) < 0 || max(e(i,0), e(i,1)) >= int(nodes.size()))
                throw invalid_argument("Invalid node, partition or timestamp");
        }
        for (int i = 0; i < q; ++i) {
            if (r(i) < 0 || r(i) >= n || (i && r(i) <= r(i-1)) || ids(i,0) != e(r(i),1))
                throw invalid_argument("Invalid event index or positive");
            for (int j = 0; j < c; ++j)
                if (ids(i,j) < 0 || ids(i,j) >= int(nodes.size()))
                    throw invalid_argument("Candidate outside node space");
        }
        int modes = mode == -1 ? 2 : 1;
        Matrix<float> result({modes, training ? c-1 : q, training ? q : c, D});
        auto x = result.mutable_unchecked<4>();
        int pos = 0;
        for (int start = 0, end; start < n; start = end) {
            int t = e(start,2);
            end = start + 1;
            while (end < n && e(end,2) == t) ++end;
            int first = pos;
            while (pos < q && r(pos) < end) ++pos;
            #pragma omp parallel for schedule(static) if((pos-first)*c >= 16384)
            for (int i = first; i < pos; ++i) {
                Feature positive[2], cur[2];
                for (int j = 0; j < c; ++j) {
                    encode(e(r(i),0), ids(i,j), t, mode, cur);
                    for (int m = 0; m < modes; ++m) {
                        if (!training) {
                            copy(cur[m].begin(), cur[m].end(), &x(m,i,j,0));
                        } else if (!j) {
                            positive[m] = cur[m];
                        } else {
                            for (int k = 0; k < D; ++k)
                                x(m,j-1,i,k) = positive[m][k] - cur[m][k];
                        }
                    }
                }
            }
            // Update all events, including those that supplied no training query.
            for (int i = start; i < end; ++i) add(e(i,0), e(i,1), t);
        }
        return result;
    }
};

// Sample with replacement. Reject every positive destination of this source
// at the current timestamp. Validation and training draws are fixed across epochs.
Matrix<int> draws(Matrix<int> events, Matrix<int64_t> rows, int lo, int hi,
                  int count, int seed) {
    auto e = events.unchecked<2>();
    auto r = rows.unchecked<1>();
    if (e.shape(1) != 3 || count < 1 || hi <= lo || lo < 0)
        throw invalid_argument("Bad draw dimensions");
    Matrix<int> result({int(r.shape(0)), count + 1});
    auto ids = result.mutable_unchecked<2>();
    vector<mt19937> rng;
    for (int j = 0; j < count; ++j) rng.emplace_back(seed+j);
    uniform_int_distribution<int> dist(lo, hi);
    int end = 0;
    vector<uint64_t> positives;
    auto key = [](int u, int v) {return (uint64_t(u) << 32) | unsigned(v);};
    for (int i = 0; i < r.shape(0); ++i) {
        if (r(i) < 0 || r(i) >= e.shape(0) || (i && r(i) <= r(i-1)))
            throw invalid_argument("Invalid sample rows");
        if (r(i) >= end) {
            int t = e(r(i),2);
            int begin = r(i);
            while (begin > 0 && e(begin-1,2) == t) --begin;
            positives.clear();
            end = begin;
            while (end < e.shape(0) && e(end,2) == t) {
                positives.push_back(key(e(end,0), e(end,1)));
                ++end;
            }
            sort(positives.begin(), positives.end());
        }
        int u = e(r(i),0);
        ids(i,0) = e(r(i),1);
        auto lower = lower_bound(positives.begin(), positives.end(), key(u,0));
        auto upper = upper_bound(lower, positives.end(), key(u, INT32_MAX));
        for (int j = 0; j < count; ++j) {
            int z = dist(rng[j]), tries = 0;
            while (binary_search(lower, upper, key(u,z))) {
                if (++tries > 10000) throw runtime_error("Insufficient negative support");
                z = dist(rng[j]);
            }
            ids(i,1+j) = z;
        }
    }
    return result;
}

inline double score(const float *x, const Weight &w) {
    double z = 0;
    for (int k = 0; k < D; ++k) z += x[k] * w[k];
    return z;
}

double validation_mrr(const float *x, int n, int c, const Weight &w) {
    double sum = 0;
    for (int i = 0; i < n; ++i) {
        double positive = score(x, w);
        int twice = 2;
        for (int j = 1; j < c; ++j) {
            double negative = score(x + j*D, w);
            twice += (negative > positive) + (negative >= positive);
        }
        sum += 2. / twice;
        x += D*c;
    }
    return sum / n;
}

py::tuple fit(Matrix<float> train, Matrix<float> valid, int seed) {
    auto x = train.unchecked<2>();
    auto v = valid.unchecked<3>();
    if (x.shape(1) != D || v.shape(2) != D || !x.shape(0) || !v.shape(0) || v.shape(1) < 2)
        throw invalid_argument("Invalid fit panels");
    Weight w{}, first{}, second{}, best{};
    double p1 = 1, p2 = 1, top = -1;
    int picked = 0;
    vector<double> curve;
    {
        py::gil_scoped_release release;
        vector<int> order(x.shape(0));
        iota(order.begin(), order.end(), 0);
        mt19937 rng(seed);
        for (int epoch = 1; epoch <= 100 && epoch-picked <= 10; ++epoch) {
            shuffle(order.begin(), order.end(), rng);
            for (int a = 0; a < x.shape(0); a += 256) {
                int b = min(a+256, int(x.shape(0)));
                Weight grad{};
                for (int i = a; i < b; ++i) {
                    const float *row = &x(order[i],0);
                    // Derivative of log(1 + exp(-(s_pos - s_neg))).
                    double scale = -1 / (1 + exp(score(row, w)));
                    for (int k = 0; k < D; ++k) grad[k] += scale * row[k];
                }
                double norm = sqrt(inner_product(grad.begin(), grad.end(), grad.begin(), 0.));
                double div = max(double(b-a), norm);
                p1 *= .9;
                p2 *= .999;
                for (int k = 0; k < D; ++k) {
                    double g = grad[k] / div;
                    first[k] = .9 * first[k] + .1 * g;
                    second[k] = .999 * second[k] + .001 * g*g;
                    w[k] -= .01 * first[k] / (1-p1) / (sqrt(second[k]/(1-p2)) + 1e-8);
                }
            }
            double mrr = validation_mrr(&v(0,0,0), v.shape(0), v.shape(1), w);
            curve.push_back(mrr);
            if (mrr > top) {
                top = mrr;
                picked = epoch;
                best = w;
            }
        }
    }
    return py::make_tuple(py::array_t<double>(D, best.data()), picked,
                          py::array_t<double>(curve.size(), curve.data()));
}

PYBIND11_MODULE(count_native, m) {
    py::class_<CountHistory>(m, "CountHistory", py::module_local())
        .def(py::init<int,int,double,double,bool>())
        .def("replay", &CountHistory::replay);
    m.def("draws", &draws);
    m.def("fit", &fit);
}
