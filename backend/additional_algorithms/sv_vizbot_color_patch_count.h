#pragma once
#include "algorithm_api.h"
#include "../measurements/measurement_registry.h"
namespace sv_color_patch_count {
struct Color {std::string name; int hLow=0,hHigh=179,sLow=0,sHigh=255,vLow=0,vHigh=255; int hole=0,area=200,identify=0; bool valid=false;};
struct Master {std::vector<Color> colors{Color()};std::vector<std::vector<cv::Point>> shields;};
struct Result:vizalg::Result {std::vector<vision_measure::Entry> measurements;};
bool teach(const cv::Mat&,cv::Rect,Color&);
Result run(const cv::Mat&,cv::Rect,const Master&,bool global,int hole,int area,int identify,bool revert,int judge,int category,int low,int high,bool draw=true);
}
