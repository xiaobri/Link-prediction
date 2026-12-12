// Exact directed timestamps. All events at the query time are invisible.
#include <pybind11/numpy.h>
#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <unordered_map>

namespace py = pybind11;
template <class T> using Array = py::array_t<T, py::array::c_style>;

uint64_t key(int32_t u, int32_t v) {
    return (uint64_t(u) << 32) | uint32_t(v);
}

Array<int32_t> latest(Array<int32_t> events, Array<int64_t> rows, Array<int32_t> ids) {
    auto e = events.unchecked<2>();
    auto r = rows.unchecked<1>();
    auto d = ids.unchecked<2>();
    if (e.shape(1) != 3 || d.shape(0) != r.shape(0) || d.shape(1) < 1)
        throw std::invalid_argument("Invalid event or query shape");
    Array<int32_t> scores({d.shape(0), d.shape(1)});
    auto y = scores.mutable_unchecked<2>();
    py::gil_scoped_release release;
    int32_t last = -1;
    for (py::ssize_t i = 0; i < e.shape(0); ++i) {
        if (e(i, 0) < 0 || e(i, 1) < 0 || e(i, 2) < 0 || e(i, 2) < last)
            throw std::invalid_argument("Invalid or unsorted stream");
        last = e(i, 2);
    }
    std::unordered_map<uint64_t, int32_t> seen;
    seen.reserve(std::min<py::ssize_t>(e.shape(0), 1 << 22));
    py::ssize_t next = 0;
    last = -1;
    for (py::ssize_t i = 0; i < r.shape(0); ++i) {
        if (r(i) < 0 || r(i) >= e.shape(0) || e(r(i), 2) < last)
            throw std::invalid_argument("Invalid or unsorted query index");
        const int32_t u = e(r(i), 0), t = e(r(i), 2);
        while (next < e.shape(0) && e(next, 2) < t) {
            seen[key(e(next, 0), e(next, 1))] = e(next, 2);
            ++next;
        }
        for (py::ssize_t j = 0; j < d.shape(1); ++j) {
            if (d(i, j) < 0) throw std::invalid_argument("Negative destination ID");
            auto it = seen.find(key(u, d(i, j)));
            y(i, j) = it == seen.end() ? -1 : it->second;
        }
        last = t;
    }
    return scores;
}

PYBIND11_MODULE(_recency, m) {
    m.def("latest", &latest, py::arg("events").noconvert(), py::arg("rows").noconvert(),
          py::arg("ids").noconvert());
}
