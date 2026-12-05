// Buffered uniforms from the same PCG64. The PTRS and multiplication decisions have NumPy 1.26's operation order.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

struct Rate {
    double lambda = -1;
    double a, b, inv_alpha, v_r, log_lambda, log_alpha, p_zero;
};

using LogGamma = double(*)(double);

extern "C" long long buffered_shot(const double* linear, const double* read, const double* draws,
                                    size_t n, size_t n_draws, double photons, double white, const double* log_factorials,
                                    size_t n_factorials, LogGamma log_gamma, uint8_t* raw, int64_t* counts) {
    // Cache parameters for identical radiances within the tile after capture. Different means never alias.
    constexpr size_t capacity = 2048;
    Rate cache[capacity];
    size_t index = 0;
    for (size_t i = 0; i < n; ++i) {
        const double lambda = photons*linear[i];
        if (!(lambda>=0 && lambda<=1.e12)) return -2;
        uint64_t bits;
        std::memcpy(&bits, &lambda, sizeof(bits));
        const size_t slot = ((bits^(bits>>32))*UINT64_C(11400714819323198485)) >> 53;
        Rate& p=cache[slot];
        if (p.lambda != lambda) {
            p.lambda=lambda;
            if (lambda>=10.) {
                p.b = .931 + 2.53*std::sqrt(lambda);
                p.a = -.059 + .02483*p.b;
                p.inv_alpha = 1.1239 + 1.1328/(p.b-3.4);
                p.v_r = .9277 - 3.6224/(p.b-2.);
                p.log_lambda=std::log(lambda);
                p.log_alpha=std::log(p.inv_alpha);
            } else {
                p.p_zero=std::exp(-lambda);
            }
        }

        int64_t k=0;
        if (lambda>=10.) {
            for (;;) {
                if (n_draws-index<2) return -1;
                const double u=draws[index++]-.5;
                const double v=draws[index++];
                const double us=.5 - std::abs(u);
                if (us==0) continue;   // u==-1/2 makes the negative proposal inadmissible.
                const double proposal=std::floor((2*p.a/us + p.b)*u + lambda + .43);
                if (proposal<0 || proposal>=static_cast<double>(INT64_MAX)) continue;
                k=static_cast<int64_t>(proposal);
                if (us>=.07 && v<=p.v_r) break;
                if (us<.013 && v>us) continue;
                const double factorial=static_cast<uint64_t>(k)<n_factorials ? log_factorials[k] : log_gamma(k+1.);
                if (std::log(v)+p.log_alpha-std::log(p.a/(us*us)+p.b)
                    <= -lambda + k*p.log_lambda - factorial) break;
            }
        } else if (lambda>0.) {
            double product=1.;
            for (;;) {
                if (index==n_draws) return -1;
                product *= draws[index++];
                if (product<=p.p_zero) break;
                ++k;
            }
        }
        if (counts) counts[i]=k;
        const double well=std::min<double>(k,16383.);
        const double observed=std::clamp(well+read[i],0.,16383.)/white;
        raw[i]=static_cast<uint8_t>(std::nearbyint(std::clamp(observed,0.,1.)*255.));
    }
    return static_cast<long long>(index);
}
