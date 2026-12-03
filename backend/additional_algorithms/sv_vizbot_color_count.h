#pragma once
#include "algorithm_api.h"
namespace sv_color_count {
struct Model {
    cv::Vec3b lower{0,0,0},upper{0,0,0};
    bool valid=false;
};
struct Master {std::vector<Model> colors;};
// BGR 8-bit input. HSV selection and cleanup operate on the learned mask only.
vizalg::Result run(const cv::Mat& image,cv::Rect detection,
                  const std::vector<cv::Rect>& samples,Master& master,bool teach,
                  int minArea,int sensitivity,int category,int minCount,int maxCount,int cleanup,
                  bool drawDetection=true);
}
