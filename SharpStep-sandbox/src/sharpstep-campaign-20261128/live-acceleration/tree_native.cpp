#include <cmath>
#include <cstdint>
extern "C" void predict(const double* x, int rows, int cols, const int* offsets, int trees,
                        const int32_t* nodes, const double* value, double bias, double* out) {
    for (int row=0; row<rows; ++row) {
        double answer=bias;
        for (int tree=0; tree<trees; ++tree) {
            const int start=offsets[tree];
            int index=start;
            while (nodes[4*index]>=0) {
                const double a=x[row*cols+nodes[4*index]];
                const bool left=std::isnan(a) ? nodes[4*index+3]!=0 : a<=value[index];
                index=start+nodes[4*index+(left?1:2)];
            }
            answer+=value[index];
        }
        out[row]=answer;
    }
}
