#pragma once
#include <opencv2/core.hpp>
#include <string>
namespace sv_spot {
struct Args {
    int minArea=200, maxArea=90000, countThreshold=10;
    bool existOK=true;
    cv::Rect roi;
};
struct Result {
    bool valid=false,pass=false;
    int count=0;
    std::string message;
    cv::Mat overlay;
};
// Input must be the preprocessed binary image: white pixels are foreground.
Result run(const cv::Mat& preprocessed, const Args& args);
}
