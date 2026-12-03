#include "roi_alignment.h"

#include <cmath>

namespace {

bool usable(const FixtureTransform* t)
{
    return t && t->found && t->matrix.rows == 2 && t->matrix.cols == 3;
}

cv::Matx23d matrixOf(const FixtureTransform& t)
{
    cv::Mat m;
    t.matrix.convertTo(m, CV_64F);
    return cv::Matx23d(m.at<double>(0,0), m.at<double>(0,1), m.at<double>(0,2),
                       m.at<double>(1,0), m.at<double>(1,1), m.at<double>(1,2));
}

cv::Point2f apply(const cv::Matx23d& A, const cv::Point2f& p)
{
    return cv::Point2f(float(A(0,0)*p.x + A(0,1)*p.y + A(0,2)),
                       float(A(1,0)*p.x + A(1,1)*p.y + A(1,2)));
}

} // namespace

cv::Point2f AlignedCrop::toFrame(const cv::Point2f& local) const
{
    return apply(A, local + origin);
}

double AlignedCrop::scale() const
{
    return std::sqrt(A(0,0)*A(1,1) - A(0,1)*A(1,0));
}

cv::RotatedRect AlignedCrop::toFrame(const cv::RotatedRect& local) const
{
    const double rot = std::atan2(A(1,0), A(0,0)) * 180.0 / CV_PI;
    const float s = float(scale());
    return cv::RotatedRect(toFrame(local.center),
                           cv::Size2f(local.size.width * s, local.size.height * s),
                           float(local.angle + rot));
}

AlignedCrop extractRoi(const cv::Mat& frame, const ROI& roi, const FixtureTransform* t)
{
    AlignedCrop c;
    const cv::Rect box = roiCropBox(roi, frame.size());
    c.origin = cv::Point2f(float(box.x), float(box.y));
    if (!usable(t)) {
        c.image = roiImage(frame, roi);   // the unchanged path
        return c;
    }
    if (frame.empty() || box.empty()) return c;

    // dst(x, y) = frame(A * (x + ox, y + oy)): warp only the crop, never the
    // whole frame. WARP_INVERSE_MAP because M maps destination -> source.
    c.A = matrixOf(*t);
    c.aligned = true;
    const cv::Matx23d& A = c.A;
    const cv::Matx23d M(A(0,0), A(0,1), A(0,0)*box.x + A(0,1)*box.y + A(0,2),
                        A(1,0), A(1,1), A(1,0)*box.x + A(1,1)*box.y + A(1,2));
    cv::Mat warped;
    cv::warpAffine(frame, warped, M, box.size(), cv::INTER_LINEAR | cv::WARP_INVERSE_MAP,
                   cv::BORDER_CONSTANT, cv::Scalar::all(0));
    // Same shape mask as the teach-time crop.
    const cv::Mat mask = roiMask(frame.size(), roi)(box);
    c.image = cv::Mat(warped.size(), warped.type(), cv::Scalar::all(0));
    warped.copyTo(c.image, mask);
    return c;
}

std::vector<cv::Point> roiOutlineInFrame(const ROI& r, const FixtureTransform* t)
{
    std::vector<cv::Point2f> pts;
    const cv::Point2f c(float(r.center.x()), float(r.center.y()));
    if (r.type <= 1) {
        cv::RotatedRect box(c, cv::Size2f(float(r.width), float(r.height)), r.type == 1 ? float(r.angle) : 0.f);
        cv::Point2f p[4]; box.points(p);
        pts.assign(p, p + 4);
    } else {
        std::vector<cv::Point> poly;
        cv::ellipse2Poly(cv::Point(cvRound(c.x), cvRound(c.y)),
                         cv::Size(cvRound(r.width/2), cvRound(r.height/2)), int(r.angle), 0, 360, 5, poly);
        for (const auto& p : poly) pts.emplace_back(float(p.x), float(p.y));
    }
    if (usable(t)) {
        const cv::Matx23d A = matrixOf(*t);
        for (auto& p : pts) p = apply(A, p);
    }
    std::vector<cv::Point> out;
    for (const auto& p : pts) out.emplace_back(cvRound(p.x), cvRound(p.y));
    return out;
}
