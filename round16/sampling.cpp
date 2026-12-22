// Draw from the strict prefix of observed destinations. The current timestamp
// supplies exclusions only. Duplicate TGB triples share a list and a weight.
#include <algorithm>
#include <cstdint>
#include <numeric>
#include <random>
#include <vector>

extern "C" int sample_history(const int64_t* events, int n, const int64_t* rows,
                              int q, int nodes, int width, uint64_t seed, int* out) {
    std::vector<int> catalog, stamp(nodes,-1), truth(nodes,-1), drawn(nodes,-1);
    std::vector<int> head(nodes,-1), next;
    std::mt19937_64 rng(seed);
    int seen = 0, end = 0;
    int64_t current = -1;
    for (int i=0; i<q; ++i) {
        const auto* query = events + 3*rows[i];
        const int u = query[0];
        const int64_t t = query[2];
        if (t != current) {
            while (seen<n && events[3LL*seen+2] < t) {
                const int v = events[3LL*seen+1];
                if (stamp[v] < 0) {
                    stamp[v] = seen;
                    catalog.push_back(v);
                }
                head[events[3LL*seen]] = -1;
                ++seen;
            }
            end = seen;
            next.clear();
            while (end<n && events[3LL*end+2] == t) {
                int src = events[3LL*end];
                next.push_back(head[src]);
                head[src] = end++;
            }
            current = t;
        }
        int eligible = int(catalog.size());
        for (int j=head[u]; j>=seen; j=next[j-seen]) {
            int v=events[3LL*j+1];
            if (truth[v]!=i && stamp[v]>=0) --eligible;
            truth[v]=i;
        }
        if (eligible<width-1) return i+1;
        int* ids=out+int64_t(i)*width;
        ids[0]=query[1];
        std::uniform_int_distribution<int> index(0, int(catalog.size())-1);
        for (int k=1; k<width;) {
            const int v=catalog[index(rng)];
            if (truth[v]==i || drawn[v]==i) continue;
            ids[k++]=v;
            drawn[v]=i;
        }
    }
    return 0;
}
