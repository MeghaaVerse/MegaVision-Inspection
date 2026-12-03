#ifndef VIZBOT_VISION_RECTIFIED_PATCH_H
#define VIZBOT_VISION_RECTIFIED_PATCH_H

#pragma once

// ============================================================================
// RectifiedPatch - TIER 3 of the fixture contract.
// ----------------------------------------------------------------------------
// The fixture publishes one transform per frame. Consumers use it at one of
// three levels:
//
//   Tier 1  ftri->fixture_x/y/width/height          a moved bounding box.
//           Enough for area / blob / intensity / presence tools.
//
//   Tier 2  FixtureLocator::transformPoint/Points/RotatedRect
//           Exact moved geometry. What measurement tools need, and what
//           sv_template_match uses.
//
//   Tier 3  THIS FILE. The moved region's actual PIXELS, rectified back to
//           upright at the taught size.
//
// Tier 3 exists for algorithms that read CONTENT rather than measure geometry
// -- OCR, barcode/DataMatrix/QR readers, classifiers. Those engines are
// trained or tuned on upright input and degrade with rotation and skew in a
// way a caliper or an area count does not. Handing them the raw frame plus a
// rotated rect makes them do their own de-rotation, badly or not at all.
//
// EFFICIENCY IS THE POINT OF THE IMPLEMENTATION, not an optimisation on top of
// it. The obvious version -- warp the whole frame, then crop -- costs a full
// 1600x1200 warpAffine PER REGION. A recognition tool with eight text fields
// pays that eight times a frame. The donor this is ported from does exactly
// that (fixture_tool/tools/ocr_tool.cpp, cropRoi, called inside its per-ROI
// loop). This version instead crops a small padded bounding box first and
// warps ONLY that crop, which is the approach the donor's own
// CirclePresenceTool::run() uses and the one worth keeping.
//
// This helper knows nothing about fixtures. It takes a rotated rect already
// expressed in FRAME coordinates -- normally the output of
// FixtureLocator::transformRotatedRect(t, taughtRect), i.e. Tier 2 -- so it
// composes on top of the transform math rather than duplicating it, and any
// future pixel-content tool can use it whether or not a fixture is involved.
// ============================================================================

#include <opencv2/opencv.hpp>
#include <string>

/*
 * A rectified patch plus everything needed to map a result found INSIDE it
 * back to frame coordinates.
 *
 * The mapping is not optional detail: a reader that finds a code at some
 * position in the patch has to be able to say where that is on the part, for
 * the overlay and for any downstream geometry. Deriving it at each call site
 * would mean re-deriving the same inverse three times in three tools.
 */
struct RectifiedPatch
{
    // Upright, at the taught ROI's own size. Same channel count as the source
    // frame -- deliberately NOT forced to grey, since some readers want colour
    // and greyscaling is cheap for the ones that don't.
    cv::Mat image;

    // Why extraction failed, when image is empty. Callers should surface this
    // rather than running the algorithm on nothing.
    std::string failReason;

    bool valid() const { return !image.empty(); }

    // Patch-local point -> full-frame point.
    cv::Point2f mapToFrame(const cv::Point2f& pointInPatch) const;

private:
    friend RectifiedPatch extractRectifiedPatchEx(const cv::Mat&,
                                                  const cv::RotatedRect&, int);
    cv::Rect bbox_;        // padded bbox taken out of the frame
    cv::Rect cropRect_;    // exact ROI crop inside the rotated sub-image
    cv::Mat  inverseRot_;  // 2x3, rotated-sub coords -> sub coords
};

/*
 * Extract the current frame's version of a taught rotated ROI, rectified to
 * upright -- same size and orientation as when it was taught -- so
 * pixel-content-sensitive algorithms can run exactly as if the part had not
 * moved or rotated.
 *
 * roiInFrame is where the region is NOW, normally
 * FixtureLocator::transformRotatedRect(transform, taughtRect). With an
 * identity transform that is just the taught rect, so the fixture-off path
 * needs no special case.
 *
 * Returns an invalid patch (empty image, failReason set) when the ROI falls
 * outside the frame or is too small after cropping. Treat that as "not usable
 * this frame" and fail the tool -- never run the algorithm on the raw frame as
 * a silent fallback, which would read the wrong part of the image.
 */
RectifiedPatch extractRectifiedPatchEx(const cv::Mat& frame,
                                       const cv::RotatedRect& roiInFrame,
                                       int padPx = 4);

// Convenience form for callers that only need the pixels. Empty on failure.
cv::Mat extractRectifiedPatch(const cv::Mat& frame,
                              const cv::RotatedRect& roiInFrame,
                              int padPx = 4);

#endif // VIZBOT_VISION_RECTIFIED_PATCH_H
