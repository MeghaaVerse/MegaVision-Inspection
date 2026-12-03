#pragma once
#include "algorithm_api.h"
namespace sv_color_recognition {
struct Model {cv::Vec3f center{0,0,0},spread{0,0,0};bool valid=false;};
struct Master {std::vector<Model> labels;};
vizalg::Result run(const cv::Mat& image,cv::Rect detection,const std::vector<cv::Rect>& samples,
                   const std::vector<std::string>& names,Master& master,int teachIndex,
                   double minimum,int sensitivity,int judge,int category,int thickness,bool drawBoxes=true);
}
