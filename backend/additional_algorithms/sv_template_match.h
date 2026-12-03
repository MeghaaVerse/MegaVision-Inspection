#pragma once
#include "algorithm_api.h"
namespace sv_template_match {
struct Master {
    cv::Mat patch;
    cv::Size frameSize;
};
// Input: already-preprocessed 8-bit grayscale image (binary also supported).
// Teach is explicit; inference never changes the saved master.
vizalg::Result run(const cv::Mat& image, const cv::RotatedRect& roi,
                  Master& master, bool teach, int margin,
                  double minScore, double maxScore);
}
