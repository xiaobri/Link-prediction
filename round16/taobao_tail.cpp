// Preserve the exponent range for the few timestamps thousands of days later.
#define WIDE_EXPONENT
#include "../round15/flow.cpp"

extern "C" int score(const int* e, const int* ids, int width, int old, int nodes, int,
                     int first, int stop, const int* boundaries, int blocks, int threads,
                     double* out, double* batch) {
    Graph<Real> graph(e,nodes,stop-1,86400.,false);
    Cursor<Real> start(graph);
    start.before(graph,e[3*first+2]);
    #pragma omp parallel num_threads(threads)
    {
        Flow strict(graph,start,0.1), paper(graph,start,0.1);
        int block=0;
        const int group=0;
        #pragma omp for schedule(static)
        for (int i=first;i<stop;++i) {
            while (block+1<blocks && i>=boundaries[block+1]) ++block;
            const auto q=int64_t(i-first);
            strict.cursor.before(graph,e[3*i+2]);
            paper.cursor.before(graph,e[3*boundaries[block]+2]);
            strict.score_group(e[3*i],5,ids+q*width,&group,1,width,out+3*q*width);
            paper.score_group(e[3*i],5,ids+q*width,&group,1,old,batch+3*q*old);
        }
    }
    return 0;
}
