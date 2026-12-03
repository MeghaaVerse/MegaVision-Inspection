#include "RectifiedPatch.h"

/*
 * Ported from fixture_tool/circle_presence_tool.cpp, CirclePresenceTool::run(),
 * the block beginning "---- Extract an upright patch for the rotated ROI ----".
 * The three steps and their order are the whole point:
 *
 *   1. crop a padded, axis-aligned bounding box out of the frame (cheap)
 *   2. rotate only that crop so the ROI becomes axis-aligned
 *   3. crop exactly the ROI's own box out of the rotated crop
 *
 * The padding exists because step 2 rotates about a centre inside the crop:
 * without slack the ROI's corners rotate into territory the crop does not
 * cover and the patch loses its edges.
 */

cv::Point2f RectifiedPatch::mapToFrame(const cv::Point2f& pointInPatch) const
{
    if (inverseRot_.empty())
        return pointInPatch;

    // patch-local -> rotated-sub coords: add the exact-crop offset.
    const cv::Point2f inRotatedSub =
        pointInPatch + cv::Point2f((float)cropRect_.x, (float)cropRect_.y);

    // rotated-sub -> sub coords: undo the rotation.
    const cv::Mat pt = (cv::Mat_<double>(3, 1) << inRotatedSub.x, inRotatedSub.y, 1.0);
    const cv::Mat mapped = inverseRot_ * pt;
    const cv::Point2f inSub((float)mapped.at<double>(0, 0),
                            (float)mapped.at<double>(1, 0));

    // sub -> full frame: add the bounding-box offset.
    return inSub + cv::Point2f((float)bbox_.x, (float)bbox_.y);
}

RectifiedPatch extractRectifiedPatchEx(const cv::Mat& frame,
                                       const cv::RotatedRect& roiInFrame,
                                       int padPx)
{
    RectifiedPatch out;

    if (frame.empty()) {
        out.failReason = "empty frame";
        return out;
    }
    if (roiInFrame.size.width < 3.f || roiInFrame.size.height < 3.f) {
        out.failReason = "ROI is degenerate";
        return out;
    }

    // 1. Padded, axis-aligned bounding box around the rotated ROI. Cropping
    //    this first is what keeps the warp off the full frame.
    const cv::Rect2f bboxF = roiInFrame.boundingRect2f();
    const int pad = std::max(0, padPx);
    cv::Rect bbox(cvFloor(bboxF.x) - pad, cvFloor(bboxF.y) - pad,
                  cvCeil(bboxF.width) + 2 * pad, cvCeil(bboxF.height) + 2 * pad);
    bbox &= cv::Rect(0, 0, frame.cols, frame.rows);
    if (bbox.width < 3 || bbox.height < 3) {
        out.failReason = "ROI falls outside the frame";
        return out;
    }

    const cv::Mat sub = frame(bbox);
    const cv::Point2f centerInSub =
        roiInFrame.center - cv::Point2f((float)bbox.x, (float)bbox.y);

    // 2. Rotate the crop so the ROI becomes axis-aligned.
    const cv::Mat M = cv::getRotationMatrix2D(centerInSub, roiInFrame.angle, 1.0);
    cv::Mat rotatedSub;
    cv::warpAffine(sub, rotatedSub, M, sub.size());

    // 3. Exactly the ROI's own box out of the rotated crop.
    cv::Rect cropRect(cvRound(centerInSub.x - roiInFrame.size.width / 2.f),
                      cvRound(centerInSub.y - roiInFrame.size.height / 2.f),
                      cvRound(roiInFrame.size.width),
                      cvRound(roiInFrame.size.height));
    cropRect &= cv::Rect(0, 0, rotatedSub.cols, rotatedSub.rows);
    if (cropRect.width < 3 || cropRect.height < 3) {
        out.failReason = "ROI too small after the rotation crop";
        return out;
    }

    out.image = rotatedSub(cropRect).clone();
    out.bbox_ = bbox;
    out.cropRect_ = cropRect;
    cv::invertAffineTransform(M, out.inverseRot_);
    return out;
}

cv::Mat extractRectifiedPatch(const cv::Mat& frame,
                              const cv::RotatedRect& roiInFrame,
                              int padPx)
{
    return extractRectifiedPatchEx(frame, roiInFrame, padPx).image;
}
