#pragma once

#include "algorithm_api.h"

namespace sv_contour_match {

struct Master {
    std::vector<cv::Point> points; // Stored in the project in the caller's coordinate system.
};

struct Limits {
    double minScore = 85;
    double maxRmsPx = 2;
    double maxLocalPx = 4;
    double maxAreaChangePct = 12;
    double maxCenterShiftPx = 20;
};

struct BoundaryMatch {
    int index = -1;
    bool valid = false;
    bool pass = false;
    double score = 0;
    std::string message;
};

BoundaryMatch matchBoundaries(const Master& master,
    const std::vector<const std::vector<cv::Point>*>& candidates,
    const Limits& limits);

// Compare one selected boundary using the same score as Contour Match.
bool scoreBoundary(const Master& master, const std::vector<cv::Point>& boundary,
                   double& score);

struct Result : vizalg::Result {
    std::vector<cv::Point> boundary; // Processed-image coordinates.
};

// Supply a filled 0/255 mask from Preprocessing. Rank applies during teaching.
Result run(const cv::Mat& image, cv::Rect roi, Master& master,
           bool teach, const Limits& limits, int teachRank);

}
