// Streaming implementation of round15.correction.score and round15.counts.augment.
// Store twice the positive midrank as one byte per arm (at most 202).
#include <algorithm>
#include <cmath>
#include <cstdint>

namespace {
struct Top {
    double best=0, next=0;
    void add(double x) {
        if (x>best) {next=best; best=x;}
        else if (x>next) next=x;
    }
    double gap(double x, double loss=0.) const {
        return (x-loss-(x==best ? next : best))/(best>0. ? best : 1.);
    }
};
constexpr int arms=13;
constexpr double eps=1e-8;
double blend(double w, double p, double q, double age) {
    double num=w*age, denom=num+(1.-w)*(1.-age);
    double a=w==1. ? 1. : num/(denom>0. ? denom : 1.);
    return (1.-a)*p+a*q;
}

void rank(int width, const double* flow, const float* age, const float* counts,
          const float* logits, const double* weights, const double* coef, uint8_t* out) {
    const double maximum=*std::max_element(logits,logits+width);
    double mass=0., norm=0., q[101];
    Top diffusion, temporal, raw;
    for (int j=0;j<width;++j) {
        raw.add(flow[3*j]);
        mass+=flow[3*j];
        q[j]=std::exp(logits[j]-maximum);
        norm+=q[j];
    }
    bool protected_top=false;
    for (int j=0;j<width;++j) {
        q[j]/=norm;
        temporal.add(q[j]);
        diffusion.add(flow[3*j]/(mass>0. ? mass : 1.));
        if (raw.gap(flow[3*j],flow[3*j+1])>0.) protected_top=true;
    }
    double positive[arms]{};
    for (int j=0;j<width;++j) {
        const double z=flow[3*j], peak=flow[3*j+1], squares=flow[3*j+2];
        const double p=z/(mass>0. ? mass : 1.), t=q[j], a=age[j];
        const double equal=mass>0. ? .5*(p+t) : logits[j];
        const double fixed=mass>0. ? (1.-weights[0])*p+weights[0]*t : t;
        double scores[arms]={z,logits[j],equal,fixed,
            mass>0. ? blend(.5,p,t,a) : t, mass>0. ? blend(weights[1],p,t,a) : t,
            diffusion.best>.5 ? z : equal, protected_top ? z : equal};
        const double pg=diffusion.gap(p), qg=temporal.gap(t);
        const double d=(t-p)/(t+p>0. ? t+p : 1.);
        const double gap=raw.gap(z,peak);
        const double s=z>0. ? std::clamp(1.-peak/z,0.,1.) : 0.;
        const double h=z>0. ? std::clamp(1.-squares/(z*z>0. ? z*z : 1.),0.,1.) : 0.;
        const float* c=counts+3*j;
        const double x[]={std::log(p+eps),std::log(t+eps),std::log(.5*(p+t)+eps),
                          double(p>0.),p,t,pg,qg,d,a,a*d,pg*d,qg*d,gap,gap*d,
                          s,h,s*d,h*d,c[0],c[1],c[2],c[0]*d,c[1]*d,c[2]*d};
        const double offset=std::log(fixed+eps);
        double v[5]={};
        for (int k=0;k<25;++k)
            for (int l=0;l<5;++l) v[l]+=coef[5*k+l]*x[k];
        for (int k=0;k<5;++k) scores[8+k]=offset+v[k];
        for (int k=0;k<arms;++k) {
            if (!j) {positive[k]=scores[k]; out[k]=2;}
            else out[k]+=int(scores[k]>positive[k])*2+int(scores[k]==positive[k]);
        }
    }
}
} // namespace

extern "C" void evaluate(int n, int width, const double* flow, const float* age,
                         const float* counts, const float* logits, const double* weights,
                         const double* coef, uint8_t* out, int threads) {
    #pragma omp parallel for num_threads(threads) schedule(static)
    for (int i=0;i<n;++i) {
        int64_t offset=int64_t(i)*width;
        rank(width,flow+3*offset,age+offset,counts+3*offset,logits+offset,
             weights,coef,out+int64_t(i)*arms);
    }
}
