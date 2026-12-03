#ifndef VIZBOT_VISION_ROTATED_ROI_H
#define VIZBOT_VISION_ROTATED_ROI_H

/*  RotatedROI -- the geometry unit every tool that reads a taught box uses.
 *
 *  Lifted out of the OCR port's roi_model.h when code detection arrived and
 *  needed exactly the same type: centre, size, angle (degrees, CCW positive),
 *  plus a score that only position-box outputs populate. Two copies of a
 *  geometry type is how two tools end up disagreeing about what an angle means.
 */

#include <QJsonObject>
#include <QJsonArray>
#include <QString>
#include <vector>
#include <opencv2/core.hpp>

// ─────────────────────────────────────────────────────────────────────────────
// RotatedROI
// ─────────────────────────────────────────────────────────────────────────────
struct RotatedROI
{
    double centerX = 0.0;
    double centerY = 0.0;
    double width   = 100.0;
    double height  = 30.0;
    double angle   = 0.0;    // degrees, CCW positive
    double score   = 0.0;    // position-box match score [0..1]; 0 = unused

    // ── Convenience ──────────────────────────────────────────────────────────

    // Axis-aligned bounding rect of this rotated box (for quick ROI crop)
    cv::Rect boundingRect() const
    {
        double rad = angle * CV_PI / 180.0;
        double cosA = std::abs(std::cos(rad));
        double sinA = std::abs(std::sin(rad));
        double bw   = width * cosA + height * sinA;
        double bh   = width * sinA + height * cosA;
        return cv::Rect(
            static_cast<int>(centerX - bw / 2.0),
            static_cast<int>(centerY - bh / 2.0),
            static_cast<int>(std::ceil(bw)),
            static_cast<int>(std::ceil(bh)));
    }

    // OpenCV RotatedRect (for warpAffine crop, minAreaRect comparison, etc.)
    cv::RotatedRect toRotatedRect() const
    {
        return cv::RotatedRect(
            cv::Point2f(static_cast<float>(centerX),
                        static_cast<float>(centerY)),
            cv::Size2f(static_cast<float>(width),
                       static_cast<float>(height)),
            static_cast<float>(-angle));  // OpenCV uses CW positive
    }

    bool isValid() const { return width > 0 && height > 0; }

    // ── Serialization ─────────────────────────────────────────────────────────
    QJsonObject toJson() const
    {
        QJsonObject o;
        o[QStringLiteral("centerX")] = centerX;
        o[QStringLiteral("centerY")] = centerY;
        o[QStringLiteral("width")]   = width;
        o[QStringLiteral("height")]  = height;
        o[QStringLiteral("angle")]   = angle;
        o[QStringLiteral("score")]   = score;
        return o;
    }

    static RotatedROI fromJson(const QJsonObject &o)
    {
        RotatedROI r;
        r.centerX = o.value(QStringLiteral("centerX")).toDouble(0.0);
        r.centerY = o.value(QStringLiteral("centerY")).toDouble(0.0);
        r.width   = o.value(QStringLiteral("width"))  .toDouble(100.0);
        r.height  = o.value(QStringLiteral("height")) .toDouble(30.0);
        r.angle   = o.value(QStringLiteral("angle"))  .toDouble(0.0);
        r.score   = o.value(QStringLiteral("score"))  .toDouble(0.0);
        return r;
    }
};

// ─────────────────────────────────────────────────────────────────────────────
// Helpers for vector<RotatedROI> serialization
// ─────────────────────────────────────────────────────────────────────────────
inline QJsonArray roiListToJson(const std::vector<RotatedROI> &list)
{
    QJsonArray arr;
    for (const auto &r : list)
        arr.append(r.toJson());
    return arr;
}

inline std::vector<RotatedROI> roiListFromJson(const QJsonArray &arr)
{
    std::vector<RotatedROI> list;
    list.reserve(static_cast<size_t>(arr.size()));
    for (const auto &v : arr)
        list.push_back(RotatedROI::fromJson(v.toObject()));
    return list;
}

#endif // VIZBOT_VISION_ROTATED_ROI_H
