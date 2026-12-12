// Conditional next-target statistics. A move ends at a strictly earlier time than the query.
// A current query supplies only its user, timestamp, and the candidate IDs.
#include <pybind11/numpy.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace py = pybind11;
using I = py::array_t<int, py::array::c_style>;
using O = py::array_t<float, py::array::c_style>;

struct Context {
    int last = -1, second = -1, third = -1;
    int t = -1, previous_gap = -1;
};
struct Move {
    Context before;
    int dst, time;
};
struct Timeline {
    Context prior, current;
    std::vector<Move> moves;
};
struct Summary {
    int n = 0, exact = 0, close = 0, relative = 0, suffix2 = 0, suffix3 = 0;
    int timed2 = 0, timed3 = 0, double_gap = 0, recent = 0, last = -1, nearest = -1;
    int last_gap = -1, last_close = -1;
    void record(const Move &move, const Context &query, int t) {
        const auto &h = move.before;
        int dt = t-query.t, old = move.time-h.t;
        int diff = std::abs(dt-old);
        bool near = diff <= 2;
        bool two = h.second >= 0 && query.second == h.second;
        bool three = two && h.third >= 0 && query.third == h.third;
        ++n;
        exact += diff == 0;
        close += near;
        relative += diff <= std::max(5, dt/20);
        suffix2 += two;
        suffix3 += three;
        timed2 += near && two;
        timed3 += near && three;
        double_gap += near && query.previous_gap > 0 && h.previous_gap > 0 &&
                      std::abs(query.previous_gap-h.previous_gap) <= 2;
        recent += t-move.time <= 86400;
        if(nearest < 0 || diff < nearest) nearest = diff;
        if(near) last_close = move.time;
        last_gap = old;
        last = move.time;
    }
    void write(float *f, int dt, int t, int total, int matches) const {
        if(!n) {
            std::fill(f, f+16, 0.f);
            return;
        }
        const int values[] = {n, exact, close, relative, suffix2, suffix3, timed2, timed3,
                              double_gap, recent, t-last, nearest, std::abs(dt-last_gap)};
        for(int j=0; j<13; ++j) f[j] = std::log1p(float(values[j]));
        f[13] = last_close < 0 ? 0.f : std::log1p(float(t-last_close));
        f[14] = float(n) / total;
        f[15] = float(close) / std::max(1, matches);
    }
};
struct Patterns {
    int m;
    std::vector<Timeline> users;
    std::vector<std::vector<Move>> outgoing;
    int now = -1;
    Patterns(int nuser, int nitem) : m(nitem), users(nuser), outgoing(nitem) {}
    void check(int u, int d) const {
        if(u < 0 || u >= int(users.size()) || d < 0 || d >= m)
            throw std::invalid_argument("ID out of range");
    }
    void update(I rows) {
        auto e = rows.unchecked<2>();
        if(e.shape(1) != 3) throw std::invalid_argument("Expected three columns");
        for(int i=0; i<e.shape(0); ++i) {
            int u=e(i,0), d=e(i,1), t=e(i,2);
            check(u,d);
            if(t < now || t < 0) throw std::invalid_argument("Unsorted stream");
            now=t;
            Timeline &x = users[u];
            if(x.current.t < t) x.prior = x.current;
            const Context &old = x.prior;
            if(old.last >= 0) {
                Move move{old, d, t};
                x.moves.push_back(move);
                outgoing[old.last].push_back(move);
            }
            // A tied bucket can have several destinations, all reached from the prior bucket.
            x.current = {d, old.last, old.second, t, old.last < 0 ? -1 : t-old.t};
        }
    }
    void score(I src, I ids, int t, O out) const {
        auto a = src.unchecked<1>();
        auto b = ids.unchecked<2>();
        auto z = out.mutable_unchecked<3>();
        if(t <= now || a.shape(0) != b.shape(0) || z.shape(0) != b.shape(0) ||
           z.shape(1) != b.shape(1) || z.shape(2) != 40)
            throw std::invalid_argument("Bad time or shape");
        for(int i=0; i<a.shape(0); ++i) {
            check(a(i),0);
            const auto &x = users[a(i)];
            const Context &q = x.current;
            int dt = t-q.t;
            std::vector<Summary> global(m), personal(m);
            std::vector<std::array<int,4>> other(m);
            int all=0, matches=0, local=0, exact=0;
            if(q.last >= 0) {
                const auto &hist = outgoing[q.last];
                for(int k=std::max(0, int(hist.size())-4096); k<int(hist.size()); ++k) {
                    const Move &v=hist[k];
                    global[v.dst].record(v,q,t);
                    ++all;
                    matches += std::abs(dt-(v.time-v.before.t)) <= 2;
                }
                for(int k=std::max(0, int(x.moves.size())-1024); k<int(x.moves.size()); ++k) {
                    const Move &v=x.moves[k];
                    int diff = std::abs(dt-(v.time-v.before.t));
                    if(v.before.last == q.last) {
                        personal[v.dst].record(v,q,t);
                        ++local;
                        exact += diff <= 2;
                    }
                    auto &stats = other[v.dst];
                    ++stats[0];
                    stats[1] += diff <= 2;
                    stats[2] += diff <= std::max(5, dt/20);
                    stats[3] += std::abs((t-v.time+43200)%86400-43200) <= 1800;
                }
            }
            for(int j=0; j<b.shape(1); ++j) {
                int d=b(i,j);
                check(a(i),d);
                float *f = &z(i,j,0);
                global[d].write(f,dt,t,all,matches);
                personal[d].write(f+16,dt,t,local,exact);
                for(int k=0; k<4; ++k) f[32+k]=std::log1p(float(other[d][k]));
                f[36] = std::log1p(float(all));
                f[37] = std::log1p(float(matches));
                f[38] = std::log1p(float(local));
                f[39] = std::log1p(float(exact));
            }
        }
    }
};
PYBIND11_MODULE(patterns, mod) {
    py::class_<Patterns>(mod, "Patterns")
        .def(py::init<int,int>())
        .def("update", &Patterns::update)
        .def("score", &Patterns::score, py::arg("src"), py::arg("ids"), py::arg("t"),
             py::arg("out").noconvert());
}
