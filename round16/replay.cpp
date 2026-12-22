// Reuse the three frozen encoders, emitting only the inputs consumed by Sum8.
// The Python builder supplies the definitions of base::Stream, history::Memory
// and records::Stream from rounds 7, 8 and 9, respectively.
extern "C" int fill(const int* e, int length, const float* weights, int nodes, int cut,
                    const int64_t* rows, const int* ids, int n, int width,
                    uint16_t* out, int threads) {
    base::Stream basic(nodes,base::Coin,length);
    history::Memory memory(nodes,length);
    records::Stream paths(nodes,length);
    int prev=0;
    double start=omp_get_wtime();
    for (int i=0;i<n;) {
        const int t=e[3*rows[i]+2];
        while (prev<length && e[3*prev+2]<t) {
            const int u=e[3*prev],v=e[3*prev+1],time=e[3*prev+2];
            basic.add(u,v,time,weights[prev],prev<cut);
            memory.add(u,v,time,weights[prev]);
            paths.push(u,v,time);
            ++prev;
        }
        int end=i+1;
        while (end<n && e[3*rows[end]+2]==t) ++end;
        if (i==0 || end/100000>i/100000)
            fprintf(stderr,"Replay %d/%d, elapsed %.2fs\n",i,n,omp_get_wtime()-start);
        #pragma omp parallel for schedule(dynamic,8) num_threads(threads) if(end-i>=100)
        for (int row=i;row<end;++row) {
            const int u=e[3*rows[row]];
            alignas(32) float f[144];
            memory.source(u,t,f+112);
            for (int j=0;j<width;++j) {
                int64_t offset=int64_t(row)*width+j;
                int v=ids[offset];
                basic.score(u,v,t,f);
                memory.score(u,v,t,f);
                alignas(32) uint8_t raw[8*16];
                paths.read(u,v,t,raw,8);
                for (int k=0;k<16;++k) {
                    int sum=0;
                    for (int l=0;l<8;++l) sum+=raw[l*16+k];
                    f[128+k]=sum;
                }
                for (int k=0;k<144;k+=8) {
                    __m128i half=_mm256_cvtps_ph(_mm256_load_ps(f+k),0);
                    _mm_storeu_si128(reinterpret_cast<__m128i*>(out+offset*144+k),half);
                }
            }
        }
        i=end;
    }
    return prev;
}
