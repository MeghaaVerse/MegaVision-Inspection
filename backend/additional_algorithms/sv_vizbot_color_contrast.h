#pragma once
#include "algorithm_api.h"
namespace sv_color_contrast {
struct Master { cv::Mat patch; double score=-1; };
vizalg::Result run(const cv::Mat& image, cv::Rect detection, cv::Rect reference,
                   Master& master, bool teach, double minimumScore,
                   double maximumScore, int featureType, int brightness, bool drawBoxes=true);
}
