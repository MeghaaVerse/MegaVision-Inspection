#pragma once
// ============================================================================
// ROI Alignment - how a located fixture reaches every feature.
// ----------------------------------------------------------------------------
// Every feature in this project runs on roiImage(frame, sourceRoi), processed
// by the window's pipeline, and keeps its own geometry (line search box, ring,
// template / gray / spot / contour rect) in that crop's LOCAL coordinates.
//
// So alignment is applied ONCE, at the crop: when the fixture located the part
// under transform A (teach image -> this image), the crop is cut from this
// image WARPED BACK into the taught pose -- same size, same origin, same mask
// as the crop taken at teach time. Every feature then finds the part where it
// was taught and its stored geometry stays valid, with no change to any
// algorithm. (vizbot's "Tier 3", applied at ROI level.)
//
// Results come back in crop coordinates; AlignedCrop::toFrame maps them onto
// the real part:  frame = A * (local + origin).
//
// No transform => the crop IS roiImage(), byte for byte, so a feature with
// ROI Alignment off -- or a project with no fixture -- cannot regress.
// ============================================================================

#include "FixtureLocator.h"
#include "../roi_geometry.h"

#include <vector>

struct AlignedCrop {
    cv::Mat     image;               // what the feature's pipeline receives
    cv::Point2f origin{0.f, 0.f};    // crop top-left, in TEACH-image coordinates
    cv::Matx23d A = cv::Matx23d(1,0,0, 0,1,0);   // teach -> this image
    bool        aligned = false;     // a fixture transform was applied

    cv::Point2f     toFrame(const cv::Point2f& local) const;
    cv::RotatedRect toFrame(const cv::RotatedRect& local) const;
    double          scale() const;   // uniform scale of A (radii, lengths)
};

// `t` null or not found => plain roiImage().
AlignedCrop extractRoi(const cv::Mat& frame, const ROI& roi, const FixtureTransform* t);

// The source ROI's outline where it sits in this image (overlay).
std::vector<cv::Point> roiOutlineInFrame(const ROI& roi, const FixtureTransform* t);
