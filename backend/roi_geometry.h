#pragma once
// The inspection ROI and how its pixels are cut out of an image.
// Moved out of main.cpp unchanged so the fixture/alignment backend can use the
// exact same crop rules as every feature does.
#include <QPointF>
#include <opencv2/opencv.hpp>

struct ROI {
    int id=0,type=0; // 0 rect 1 rotated rectangle 2 circle 3 ring
    QPointF center{100,100};
    double width=150,height=100,angle=0,inner=35;
};

// The crop box roiImage() returns: center +/- (width, height), clamped to the
// image. Its top-left is the origin of every feature's local coordinates.
cv::Rect roiCropBox(const ROI& r, const cv::Size& image);

// Full-image mask of the ROI's own shape (rotation, ellipse, ring hole).
cv::Mat roiMask(const cv::Size& image, const ROI& r);

// The ROI's pixels: the crop box, with everything outside the shape zeroed.
cv::Mat roiImage(const cv::Mat& image, const ROI& r);
