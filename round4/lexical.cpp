// Stateless signed feature hashing; no vocabulary or corpus statistics fitted on future data.
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <array>
#include <cmath>
#include <string_view>
#include <unordered_set>
namespace py = pybind11;
static constexpr int D = 384;
using namespace std;
static const unordered_set<string_view> stop = {
    "the","and","of","you","are","they","but","this","that","these","those","with","have","had","has",
    "for","from","can","was","will","would","should","could","just","our","their","out","any","get","very",
    "like","about","not","when","than","there","some","been","his","she","her","what","all","more",
    "one","into","which","who","why","how","its","them","there","also","your","too","then","only",
    "did","does","were","here","even","because","other","such","make","got","his","our","had","are",
    "really","much","htt","http","https","www","com","amp","nan","none","quot","nbsp"
};
static void sketch(const char* p, size_t n, int8_t* result) {
    char word[48]; int len=0;
    array<int, D> bins{};
    for (size_t j=0; j<=n; ++j) {
        unsigned char c = j<n ? p[j] : 0;
        if (c>='A' && c<='Z') c += 32;
        if (c>='a' && c<='z') {
            if (len<48) word[len++]=c;
            continue;
        }
        if (len>=3 && !stop.count(string_view(word,len))) {
            unsigned int h=2166136261U;
            for (int k=0; k<len; ++k) h=(h^word[k])*16777619U;
            h ^= h>>16;
            bins[h%D] += (h>>31) ? 1 : -1;
        }
        len=0;
    }
    for (int j=0; j<D; ++j) result[j] = clamp(bins[j],-3,3);
}
void encode(py::list strings, py::array_t<int64_t,py::array::c_style> ids,
            py::array_t<int8_t,py::array::c_style> output) {
    auto a=ids.unchecked<1>();
    auto y=output.mutable_unchecked<2>();
    int count=py::len(strings);
    if (a.shape(0)!=count || y.shape(1)!=D) throw std::runtime_error("shape");
    vector<string_view> lines(count);
    for(int j=0;j<count;++j) {
        if(a(j)<0 || a(j)>=y.shape(0)) throw std::out_of_range("relation ID");
        Py_ssize_t length;
        auto s=PyUnicode_AsUTF8AndSize(strings[j].ptr(), &length);
        if(!s) throw py::error_already_set();
        lines[j]=string_view(s,length);
    }
    py::gil_scoped_release unlock;
    #pragma omp parallel for schedule(dynamic,128) num_threads(4)
    for (int i=0; i<count; ++i) {
        if(a(i)>0) sketch(lines[i].data(),lines[i].size(),&y(a(i),0));
    }
}
PYBIND11_MODULE(lexical,m){m.def("encode", &encode);}
