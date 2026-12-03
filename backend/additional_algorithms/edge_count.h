#pragma once
#include "algorithm_api.h"
// Standalone OpenCV adapter. The original OSM implementation is preserved
// in sv_vizbot_edge_count_original.cpp.txt
namespace vizalg { Result edge_count(const cv::Mat&, const Config&, Model&, bool teach); }
