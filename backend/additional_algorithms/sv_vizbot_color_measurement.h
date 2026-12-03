#pragma once
#include "algorithm_api.h"
#include "../measurements/measurement_registry.h"
namespace sv_color_measurement {
struct Result : vizalg::Result {std::vector<vision_measure::Entry> measurements;};
Result run(const cv::Mat& image,cv::Rect roi,int space,int statistic,int channel,int judge,double lo,double hi,int thickness,bool drawBox=true);
}
