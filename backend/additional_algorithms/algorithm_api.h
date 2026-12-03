#pragma once
#include <opencv2/opencv.hpp>
#include <vector>
#include <string>
namespace vizalg {
struct Config {std::vector<double> p; std::vector<cv::Rect> rois; cv::Point2f center{-1.f,-1.f}; double innerRadius=0.0,outerRadius=0.0;};
struct Result {bool valid=false,pass=false; double value=-1; std::string message; cv::Mat overlay;};
struct Model {cv::Mat taught; cv::Mat colorHSV; bool calibrated=false;};
Result template_match(const cv::Mat&,const Config&,Model&,bool teach);
Result color_recognition(const cv::Mat&,const Config&,Model&,bool teach);
Result edge_count(const cv::Mat&,const Config&,Model&,bool teach);
Result spot_existence(const cv::Mat&,const Config&,Model&,bool teach);
cv::Mat bgr(const cv::Mat&);cv::Mat gray(const cv::Mat&);
inline double param(const Config&c,size_t i,double fallback){return i<c.p.size()?c.p[i]:fallback;}
}
