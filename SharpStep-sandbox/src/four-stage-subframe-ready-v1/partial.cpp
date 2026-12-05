#include "../north-star-wide-adc-servo-integration-dev-v1/moving.cpp"

extern "C" void partial_rows(int count, const int* row_ids, int height, int width, int tile,
                             const double* lens, const double* positions, const double* rotations,
                             const double* bounds, const double* boxes, const unsigned char* atlas,
                             double* radiance) {
    for (int i=0; i<count; ++i) {
        int y=row_ids[i];
        add_pose(y,y+1,height,width,lens,positions+3*i,rotations+9*i,bounds,boxes+18*i,atlas,tile,radiance,1.);
    }
}
