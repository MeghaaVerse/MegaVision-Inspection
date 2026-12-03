#pragma once

#include <opencv2/opencv.hpp>
#include <string>
#include <vector>

namespace ns_circle_pa {

struct Args {
    cv::Point2f center = {-1.f, -1.f};  // Local processed ROI coordinates
    double c1_rad = 150.0;
    double c2_rad = 500.0;
    int scan_direction = 1;  // 0 inner to outer, 1 outer to inner
    int edge_polarity = 1;    // 0 black to white, 1 white to black
    int edge_type = 0;        // 0 first, 1 strongest, 2 largest, 3 smallest
    int sensitivity = 90;    // Minimum intensity jump between samples
    int circle_rate = 25;    // Minimum percentage of scans supporting the fit
    int scan_count = 720;
    double outlier_tolerance = 8.0;  // Distance from fitted circumference in px
};

struct Result {
    int decision = -1;
    double diameter = -1.0;
    double rate = 0.0;
    int valid_scans = 0;
    int used_points = 0;
    cv::Point2f fitted_center{};
    float fitted_radius = 0.0f;
    std::vector<cv::Point2f> edge_points;
    cv::Mat overlay;
    std::string message;
};

Result run(const cv::Mat& processedImage, const Args& args);

}  // namespace ns_circle_pa
