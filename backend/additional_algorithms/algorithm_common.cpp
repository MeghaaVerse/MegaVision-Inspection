#include "algorithm_api.h"
namespace vizalg {
cv::Mat bgr(const cv::Mat&src){cv::Mat b;if(src.empty())return b;if(src.channels()==3)return src.clone();if(src.channels()==4)cv::cvtColor(src,b,cv::COLOR_BGRA2BGR);else cv::cvtColor(src,b,cv::COLOR_GRAY2BGR);return b;}
cv::Mat gray(const cv::Mat&src){cv::Mat g;if(src.empty())return g;if(src.channels()==1)return src.clone();cv::cvtColor(src,g,src.channels()==4?cv::COLOR_BGRA2GRAY:cv::COLOR_BGR2GRAY);return g;}
}
