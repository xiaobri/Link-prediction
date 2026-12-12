// Streaming statistics for a bipartite graph. Input destination IDs are local to the catalog.
#include <pybind11/numpy.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <random>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace py = pybind11;
using namespace std;
using I = py::array_t<int, py::array::c_style>;
using O = py::array_t<float, py::array::c_style>;
constexpr int N = 128;
float L(int x) { return log1pf(float(max(0, x))); }
float age(int t, int s) { return s < 0 ? 0 : L(t - s); }
float share_of(int a, int b) { return float(a) / max(1, b); }
float fade(int dt, float tau) { return expf(-dt / tau); }

struct Visit {
    int t = -1, prev = -1, first = -1, n = 0, pos = 0, prior = 0;
    int returns = 0, switches = 0, last_switch = -1, consecutive = 0;
    float fast = 0, slow = 0;
    int replies = 0, immediate = 0, last_delay = -1, last_other = -1;
    float avg_delay = 0;
};
struct Page {
    int t = -1, prev = -1, first = -1, n = 0, distinct = 0;
    int editor = -1, other = -1, changes = 0, run = 0;
    int jumps = 0, revisits = 0, replies = 0, immediate = 0;
    vector<int> times;
    array<float, 4> mass{}, arrivals{};
};
struct Step { int n = 0, t = -1, near = 0; };
struct User {
    int t = -1, prev = -1, first = -1, n = 0, last = -1, run = 0;
    int changes = 0, repeats = 0, rapid = 0, alternations = 0, switches = 0;
    vector<int> order;
    array<int, 4> recent{-1,-1,-1,-1};
    unordered_map<int, Visit> visits;
    unordered_map<int, Step> hops, answers;
    int replies = 0, immediate = 0, unseen = 0;
    float avg_delay = 0, avg_gap = 0;
};
struct History {
    const int m;
    vector<User> users;
    vector<Page> pages;
    vector<Step> paths;
    int now = -1;
    vector<int> recent;
    mt19937 rng{7729};
    const array<float, 4> tau{120, 1800, 21600, 172800};

    History(int nuser, int nitem) : m(nitem), users(nuser), pages(m), paths(m*m) {}
    void check(int u, int d) const {
        if(u < 0 || u >= int(users.size()) || d < 0 || d >= m)
            throw invalid_argument("ID out of range");
    }
    static void touch(vector<int> &v, int d) {
        auto it = find(v.begin(), v.end(), d);
        if(it != v.end()) v.erase(it);
        v.insert(v.begin(), d);
    }
    void update(I events) {
        auto a = events.unchecked<2>();
        if(a.shape(1) != 3) throw invalid_argument("expected [user, page, time]");
        for(int i = 0; i < a.shape(0); ++i) {
            int u = a(i, 0), d = a(i, 1), t = a(i, 2);
            check(u, d);
            if(t < now) throw invalid_argument("out of order");
            now = t;
            User &x = users[u];
            Page &y = pages[d];
            Visit &v = x.visits[d];
            bool seen = v.n, same = d == x.last;
            if(x.t < t) {
                for(int j = 3; j > 0; --j) x.recent[j] = x.recent[j-1];
                x.prev = x.t;
            }
            if(x.recent[1] >= 0) {
                int k = x.recent[1] * m + d;
                for(Step *s : {&paths[k], &x.hops[k]}) {
                    ++s->n;
                    s->t = t;
                }
                ++pages[x.recent[1]].jumps;
            }
            for(int j = 1; j < 4 && x.recent[j] >= 0; ++j)
                ++paths[x.recent[j]*m + d].near;
            x.recent[0] = d;
            if(x.t >= 0) x.avg_gap += (L(t-x.t) - x.avg_gap) / x.n;
            if(y.editor >= 0 && y.editor != u && y.t < t) {
                auto &rel = x.answers[y.editor];
                ++rel.n;
                rel.t = t;
                if(seen) {
                    v.last_delay = t - y.t;
                    v.last_other = y.editor;
                    ++v.replies; ++x.replies; ++y.replies;
                    x.avg_delay += (L(v.last_delay)-x.avg_delay) / x.replies;
                    v.avg_delay += (L(v.last_delay)-v.avg_delay) / v.replies;
                    if(v.last_delay <= 300) {
                        ++x.immediate; ++y.immediate; ++v.immediate;
                    }
                } else ++x.unseen;
            }
            if(!same && x.last >= 0) {
                ++x.changes;
                ++x.visits.at(x.last).switches;
                x.visits.at(x.last).last_switch = t;
                x.alternations += x.order.size() > 1 && x.order[1] == d;
                x.switches += seen;
            }
            if(!x.n) x.first = t;
            if(!y.n) y.first = t;
            if(!seen) { v.first = t; ++y.distinct; }
            for(int j = 0; j < 4; ++j) {
                float w = fade(t - y.t, tau[j]);
                y.mass[j] = 1 + w*y.mass[j];
                y.arrivals[j] = int(!seen) + w*y.arrivals[j];
            }
            if(seen && !same) ++v.returns;
            v.fast = 1 + v.fast * fade(x.n+1-v.pos, 3);
            v.slow = 1 + v.slow * fade(x.n+1-v.pos, 32);
            v.prev = v.t; v.t = t; ++v.n;
            v.consecutive = same ? v.consecutive+1 : 1;
            v.pos = ++x.n; v.prior = ++y.n;
            x.repeats += same;
            x.rapid += x.t >= 0 && t - x.t <= 300;
            x.run = same ? x.run+1 : 1;
            x.last = d; x.t = t;
            y.times.push_back(t);
            y.revisits += seen && !same;
            if(y.editor != u) {
                y.other = y.t;
                y.changes += y.editor >= 0;
                y.run = 0;
            }
            ++y.run;
            y.editor = u; y.prev = y.t; y.t = t;
            touch(x.order, d);
            touch(recent, d);
            if(recent.size() > 32) recent.pop_back();
        }
    }

    // Retain the most recent personal and global targets; sample the rest uniformly.
    void sample(I events, I ids, O log_weight) {
        auto e = events.unchecked<2>();
        auto dst = ids.mutable_unchecked<2>();
        auto lw = log_weight.mutable_unchecked<2>();
        int k = dst.shape(1);
        if(e.shape(1) != 3 || e.shape(0) != dst.shape(0) || lw.shape(0) != e.shape(0)
           || lw.shape(1) != k || k < 100 || k > m) throw invalid_argument("bad sample shape");
        vector<bool> used(m);
        uniform_int_distribution<int> draw(0, m-1);
        for(int i = 0; i < e.shape(0); ++i) {
            int u = e(i, 0), pos = e(i, 1);
            check(u, pos);
            if(e(i, 2) <= now) throw invalid_argument("stale training time");
            fill(used.begin(), used.end(), false);
            int j = 0;
            auto add = [&](int d) {
                if(!used[d]) {
                    dst(i,j) = d; lw(i,j) = 0; used[d] = true; ++j;
                }
            };
            add(pos);
            for(int d : users[u].order) { if(j >= 65) break; add(d); }
            for(int d : recent) add(d);
            int start = j;
            while(j < k) add(draw(rng));
            float weight = logf(float(m-start)/(k-start));
            for(j = start; j < k; ++j) lw(i,j) = weight;
        }
    }

    void score(I src, I ids, int t, O out) const {
        auto a = src.unchecked<1>();
        auto b = ids.unchecked<2>();
        auto z = out.mutable_unchecked<3>();
        if(t <= now || a.shape(0) != b.shape(0) || z.shape(0) != b.shape(0)
           || z.shape(1) != b.shape(1) || (z.shape(2) != N && z.shape(2) != 88))
            throw invalid_argument("bad query time or shape");
        vector<int> rank(m), changed(m);
        for(int i = 0; i < a.shape(0); ++i) {
            int u = a(i);
            check(u, 0);
            const User &x = users[u];
            int last = x.last;
            int gap = t - x.t;
            fill(rank.begin(), rank.end(), 0);
            int active = 0, newest = -1, hottest = 0;
            for(int j = 0; j < int(x.order.size()); ++j) {
                int d = x.order[j];
                rank[d] = j+1;
                changed[d] = pages[d].n - x.visits.at(d).prior;
                if(changed[d]) {
                    ++active;
                    newest = max(newest, pages[d].t);
                    hottest = max(hottest, changed[d]);
                }
            }
            int after = 0, hottest_after = 0, last_first = -1;
            for(int d : x.order) if(changed[d]) {
                const Page &p = pages[d];
                int first = p.times[x.visits.at(d).prior];
                last_first = max(last_first, first);
                if(p.t > x.t) {
                    ++after;
                    hottest_after = max(hottest_after, changed[d]);
                }
            }
            for(int j = 0; j < b.shape(1); ++j) {
                int d = b(i,j);
                check(u, d);
                const Page &y = pages[d];
                const Visit v = rank[d] ? x.visits.at(d) : Visit{};
                int dt = t-y.t, count = x.n-v.pos;
                auto f = &z(i,j,0);
                f[0] = L(x.n); f[1] = age(t,x.t); f[2] = age(x.t,x.prev);
                f[3] = L(x.order.size()); f[4] = L(x.run);
                f[5] = share_of(x.repeats,x.n); f[6] = share_of(x.rapid,x.n);
                f[7] = share_of(x.switches,x.changes); f[8] = share_of(x.alternations,x.changes);
                f[9] = age(t,x.first); f[10] = L(y.n); f[11] = age(t,y.t);
                f[12] = age(y.t,y.prev); f[13] = age(t,y.first);
                f[14] = L(y.distinct); f[15] = L(y.run);
                f[16] = share_of(y.changes,y.n); f[17] = share_of(y.revisits,y.n);
                f[18] = share_of(y.distinct,y.n); f[19] = y.editor == u;
                f[20] = L(v.n); f[21] = age(t,v.t); f[22] = age(v.t,v.prev);
                f[23] = age(t,v.first); f[24] = share_of(v.n,x.n); f[25] = share_of(v.n,y.n);
                f[26] = v.n != 0; f[27] = last == d; f[28] = x.recent[1] == d;
                f[29] = rank[d] == 2; f[30] = L(rank[d]);
                f[31] = v.n ? L(count) : 0;
                f[32] = log1pf(v.fast*fade(count,3)); f[33] = log1pf(v.slow*fade(count,32));
                f[34] = age(x.t,v.t); f[35] = L(v.returns);
                f[36] = L(v.consecutive); f[37] = age(t,v.last_switch);
                Step p, q, personal;
                int c = 0, r = 0;
                if(last >= 0) {
                    p = paths[last*m+d]; q = paths[d*m+last];
                    auto it = x.hops.find(last*m+d);
                    if(it != x.hops.end()) personal = it->second;
                    for(int h : x.recent) if(h >= 0) {
                        c += paths[h*m+d].near; r += paths[d*m+h].near;
                    }
                }
                f[38] = L(p.n); f[39] = age(t,p.t); f[40] = L(q.n); f[41] = age(t,q.t);
                f[42] = L(c); f[43] = L(r); f[44] = L(personal.n); f[45] = age(t,personal.t);
                f[46] = last >= 0 ? log1pf(1000*share_of(p.n,pages[last].jumps)) : 0;
                f[47] = log1pf(1000*share_of(p.n,y.n));
                // Updates to a previously visited page by intervening editors.
                int delta = v.n ? changed[d] : 0;
                f[48] = delta > 0; f[49] = L(delta); f[50] = L(active);
                f[51] = delta && y.t == newest; f[52] = delta && delta == hottest;
                f[53] = delta ? age(y.t,v.t) : 0;
                f[54] = delta ? age(t,y.t) : 0;
                f[55] = delta ? L(dt)-L(t-v.t) : 0;
                f[56] = delta ? L(dt)-L(gap) : 0;
                f[57] = delta ? age(t,y.other) : 0;
                f[58] = delta ? L(y.run) : 0;
                f[59] = delta > y.run;
                f[60] = x.t >= 0 && y.t > x.t;
                f[61] = delta && y.t > x.t;
                f[62] = y.t >= 0 && x.t >= 0 ? L(abs(x.t-y.t)) : 0;
                f[63] = age(t,y.other);
                for(int w = 0; w < 4; ++w) {
                    float m0 = y.mass[w]*fade(dt,tau[w]);
                    float m1 = y.arrivals[w]*fade(dt,tau[w]);
                    f[64+w] = log1pf(m0); f[68+w] = log1pf(m1);
                    f[72+w] = log1pf(m0/(1+y.n)*1000);
                    f[76+w] = v.n ? log1pf(m0) : 0;
                }
                f[80] = v.n ? L(t-v.t)-L(gap) : 0;
                f[81] = v.prev >= 0 ? L(t-v.t)-L(v.t-v.prev) : 0;
                f[82] = delta ? L(delta)-L(t-v.t) : 0;
                f[83] = delta ? L(dt)-L(t-newest) : 0;
                f[84] = v.n ? L(y.n-v.prior)-L(count) : 0;
                f[85] = y.t >= 0 ? L(dt)-L(y.n) : 0;
                f[86] = L(x.changes); f[87] = L(v.switches);
                if(z.shape(2) == 88) continue;  // Only the frozen full model features.
                // A reply means an observed return to a page after a different editor.
                // Statistics of latency and editor pairs never include the query itself.
                f[88] = L(x.replies); f[89] = share_of(x.replies, x.n);
                f[90] = share_of(x.immediate, x.replies); f[91] = x.avg_delay;
                f[92] = x.avg_gap; f[93] = L(x.unseen);
                f[94] = L(v.replies); f[95] = share_of(v.replies,v.n);
                f[96] = share_of(v.immediate,v.replies); f[97] = v.avg_delay;
                f[98] = L(v.last_delay); f[99] = L(y.replies);
                f[100] = share_of(y.replies,y.n);
                f[101] = share_of(y.immediate,y.replies);
                f[102] = L(after);
                int first = delta ? y.times[v.prior] : -1;
                f[103] = age(t,first); f[104] = age(y.t,first);
                f[105] = delta ? age(first,v.t) : 0;
                f[106] = delta && first == last_first;
                f[107] = delta && first > x.t;
                f[108] = delta && y.t > x.t && delta == hottest_after;
                f[109] = delta && v.last_other == y.editor;
                f[110] = delta && x.replies ? fabsf(L(dt)-x.avg_delay) : 0;
                f[111] = delta && v.replies ? fabsf(L(dt)-v.avg_delay) : 0;
                f[112] = delta && v.replies ? L(dt)-L(v.last_delay) : 0;
                f[113] = delta && x.replies ? L(dt)-x.avg_delay : 0;
                Step outgoing, incoming;
                if(y.editor >= 0 && y.editor != u) {
                    auto a1 = x.answers.find(y.editor);
                    if(a1 != x.answers.end()) outgoing = a1->second;
                    const auto &hist = users[y.editor].answers;
                    auto a2 = hist.find(u);
                    if(a2 != hist.end()) incoming = a2->second;
                }
                f[114] = L(outgoing.n); f[115] = L(incoming.n);
                f[116] = age(t,outgoing.t); f[117] = age(t,incoming.t);
                f[118] = y.editor >= 0 && y.editor != u ? L(users[y.editor].n) : 0;
                f[119] = y.editor >= 0 && y.editor != u ? L(users[y.editor].order.size()) : 0;
                int newer = 0, priority = 0;
                if(delta) for(int h : x.order) if(changed[h] && pages[h].t > y.t) {
                    ++newer;
                    priority += rank[h] < rank[d];
                }
                f[120] = L(newer); f[121] = L(priority);
                f[122] = delta ? L(active)-L(newer) : 0;
                f[123] = delta ? L(hottest)-L(delta) : 0;
                f[124] = delta ? L(t-first)-L(dt) : 0;
                f[125] = delta ? L(dt)-L(y.t-v.t) : 0;
                f[126] = delta ? L(v.n)-L(delta) : 0;
                f[127] = delta ? L(t-first)-L(t-last_first) : 0;
            }
        }
    }
};
PYBIND11_MODULE(history, mod) {
    mod.attr("WIDTH") = N;
    py::class_<History>(mod,"History")
        .def(py::init<int,int>())
        .def("update",&History::update)
        .def("sample",&History::sample, py::arg("events"), py::arg("ids").noconvert(),
             py::arg("log_weight").noconvert())
        .def("score",&History::score, py::arg("src"), py::arg("ids"), py::arg("t"),
             py::arg("out").noconvert());
}
