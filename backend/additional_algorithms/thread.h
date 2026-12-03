#pragma once

#include "algorithm_api.h"
#include "../measurements/measurement_registry.h"

namespace sv_thread_points {

struct Marker {
    cv::Point point;
    bool crest;
};

enum class GuideKind { Angle, OD, ID };

struct Guide {
    cv::Point2f start;
    cv::Point2f end;
    GuideKind kind;
};

struct Result : vizalg::Result {
    std::vector<Marker> markers;
    std::vector<Guide> guides;
    std::vector<vision_measure::Entry> measurements{
        {"thread_angle", "Thread Angle (deg)", vision_measure::unavailable()},
        {"thread_od", "Thread OD (px)", vision_measure::unavailable()},
        {"thread_id", "Thread ID (px)", vision_measure::unavailable()}
    };
};

Result run(const cv::Mat& image, cv::Rect roi, const vizalg::Config& config);
void drawGuide(cv::Mat& overlay, const Guide& guide);
void drawMarker(cv::Mat& overlay, cv::Point point, bool crest);

}
