#pragma once
#include "algorithm_api.h"
namespace sv_gray_area {
// Input must be an already-preprocessed 8-bit binary mask (0/255).
// Parameters follow original labels 1,2,3,9,10,11, in that order.
vizalg::Result run(const cv::Mat& image, const vizalg::Config& config,
                   cv::Rect roi, int& masterArea, bool teach,
                   double minValue, double maxValue);
}
