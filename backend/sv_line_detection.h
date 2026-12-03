#pragma once
#include <opencv2/opencv.hpp>
#include <string>
#include <vector>
namespace ns_sv_line_detection {
struct Args {
    cv::RotatedRect search = cv::RotatedRect(cv::Point2f(120,100),cv::Size2f(140,100),0);
    int direction=0; // 0 left->right, 1 right->left, 2 top->bottom, 3 bottom->top in ROI-local axes
    int polarity=0; // 0 black->white, 1 white->black, 2 either
    int sensitivity=60; // 1..100; high accepts weaker transitions
    double line_rate=60; // percentage of scanlines with accepted transition
    int scan_count=30;
    double max_fit_error=3.0;
};
struct Result {
    int decision=-1;
    double rate=0;
    int hits=0, scans=0;
    cv::Point2f a{},b{};
    std::vector<cv::Point2f> edge_points; // fitted inliers, reusable by independent measurements
    cv::Mat overlay;
    std::string message;
};
Result run(const cv::Mat& preprocessed, const Args& args);
}
