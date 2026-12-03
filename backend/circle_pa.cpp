#include "circle_pa.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>

namespace ns_circle_pa {

static bool fit(const std::vector<cv::Point2f>& points,
                cv::Point2f& center, float& radius)
{
    if (points.size() < 3)
        return false;

    const int count = static_cast<int>(points.size());
    cv::Mat a(count, 3, CV_64F);
    cv::Mat b(count, 1, CV_64F);
    cv::Mat solution;

    for (int i = 0; i < count; ++i) {
        const double x = points[i].x;
        const double y = points[i].y;
        a.at<double>(i, 0) = x;
        a.at<double>(i, 1) = y;
        a.at<double>(i, 2) = 1.0;
        b.at<double>(i, 0) = -(x * x + y * y);
    }

    if (!cv::solve(a, b, solution, cv::DECOMP_SVD))
        return false;

    const double cx = -0.5 * solution.at<double>(0);
    const double cy = -0.5 * solution.at<double>(1);
    const double radiusSquared =
        cx * cx + cy * cy - solution.at<double>(2);

    if (!std::isfinite(radiusSquared) || radiusSquared <= 0.0)
        return false;

    center = cv::Point2f(static_cast<float>(cx), static_cast<float>(cy));
    radius = static_cast<float>(std::sqrt(radiusSquared));
    return true;
}

static void collectInliers(const std::vector<cv::Point2f>& points,
                           const cv::Point2f& center, float radius,
                           double tolerance,
                           std::vector<cv::Point2f>& inliers,
                           double& squaredError)
{
    inliers.clear();
    squaredError = 0.0;

    for (const auto& point : points) {
        const double residual = std::abs(cv::norm(point - center) - radius);
        if (residual <= tolerance) {
            inliers.push_back(point);
            squaredError += residual * residual;
        }
    }
}

static std::vector<cv::Point2f> findCircleInliers(
    const std::vector<cv::Point2f>& points, double tolerance)
{
    if (points.size() < 3)
        return {};

    std::mt19937 rng(42);
    std::uniform_int_distribution<int> pick(
        0, static_cast<int>(points.size()) - 1);

    std::vector<cv::Point2f> sample(3);
    std::vector<cv::Point2f> inliers;
    std::vector<cv::Point2f> bestInliers;
    inliers.reserve(points.size());
    double bestError = 0.0;

    for (int trial = 0; trial < 256; ++trial) {
        const int i = pick(rng);
        const int j = pick(rng);
        const int k = pick(rng);
        if (i == j || j == k || i == k)
            continue;

        sample[0] = points[i];
        sample[1] = points[j];
        sample[2] = points[k];

        // Nearly collinear points give an unstable circle.
        const cv::Point2f u = sample[1] - sample[0];
        const cv::Point2f v = sample[2] - sample[0];
        const double span = std::max(cv::norm(u), cv::norm(v));
        if (std::abs(u.cross(v)) <= 0.05 * span * span)
            continue;

        cv::Point2f center;
        float radius = 0.0f;
        if (!fit(sample, center, radius))
            continue;

        double error = 0.0;
        collectInliers(points, center, radius, tolerance, inliers, error);

        if (inliers.size() > bestInliers.size() ||
            (inliers.size() == bestInliers.size() && error < bestError)) {
            bestInliers = inliers;
            bestError = error;
        }
    }

    // Refine the circle and update its inliers before the final fit.
    cv::Point2f center;
    float radius = 0.0f;
    if (fit(bestInliers, center, radius)) {
        double error = 0.0;
        collectInliers(points, center, radius, tolerance, inliers, error);
        if (inliers.size() >= bestInliers.size())
            bestInliers.swap(inliers);
    }

    return bestInliers;
}

Result run(const cv::Mat& input, const Args& cfg)
{
    Result result;
    if (input.empty()) {
        result.message = "No image";
        return result;
    }

    cv::Mat image8;
    if (input.depth() == CV_8U)
        image8 = input;
    else
        input.convertTo(image8, CV_8U);

    cv::Mat gray;
    if (image8.channels() == 1) {
        gray = image8;
    } else if (image8.channels() == 3) {
        cv::cvtColor(image8, gray, cv::COLOR_BGR2GRAY);
    } else if (image8.channels() == 4) {
        cv::cvtColor(image8, gray, cv::COLOR_BGRA2GRAY);
    } else {
        result.message = "Unsupported image channels";
        return result;
    }

    cv::cvtColor(gray, result.overlay, cv::COLOR_GRAY2BGR);

    cv::Point2f center = cfg.center;
    if (center.x < 0.0f || center.y < 0.0f)
        center = cv::Point2f(gray.cols / 2.0f, gray.rows / 2.0f);

    if (!std::isfinite(center.x) || !std::isfinite(center.y) ||
        center.x >= gray.cols || center.y >= gray.rows) {
        result.message = "Invalid scan center in processed ROI";
        return result;
    }

    if (!std::isfinite(cfg.c1_rad) || !std::isfinite(cfg.c2_rad)) {
        result.message = "Invalid ring radii";
        return result;
    }

    const double inner = std::max(1.0, std::min(cfg.c1_rad, cfg.c2_rad));
    const double outer = std::max(cfg.c1_rad, cfg.c2_rad);
    if (outer <= inner + 1.0) {
        result.message = "Invalid ring radii";
        return result;
    }

    const int scanCount = std::max(36, std::min(3600, cfg.scan_count));
    const int sensitivity = std::max(1, std::min(255, cfg.sensitivity));
    const int direction = cfg.scan_direction == 1 ? -1 : 1;
    const double start = direction > 0 ? inner : outer;
    const double stop = direction > 0 ? outer : inner;

    std::vector<cv::Point2f> points;
    points.reserve(scanCount);

    for (int i = 0; i < scanCount; ++i) {
        const double angle = 2.0 * CV_PI * i / scanCount;
        const double dx = std::cos(angle);
        const double dy = std::sin(angle);

        bool havePrevious = false;
        bool found = false;
        int previousValue = 0;
        int lastX = -1;
        int lastY = -1;
        int bestDiff = -1;
        double bestRadius = 0.0;
        cv::Point2f bestPoint;

        for (double radius = start;
             direction > 0 ? radius <= stop : radius >= stop;
             radius += direction) {
            const double px = center.x + dx * radius;
            const double py = center.y + dy * radius;

            if (px < -0.5 || py < -0.5 ||
                px >= gray.cols - 0.5 || py >= gray.rows - 0.5) {
                havePrevious = false;
                lastX = -1;
                lastY = -1;
                continue;
            }

            const int x = cvRound(px);
            const int y = cvRound(py);
            if (x < 0 || y < 0 || x >= gray.cols || y >= gray.rows) {
                havePrevious = false;
                lastX = -1;
                lastY = -1;
                continue;
            }

            if (x == lastX && y == lastY)
                continue;

            const int value = gray.at<uchar>(y, x);
            if (havePrevious) {
                const int diff = std::abs(value - previousValue);
                const bool polarityMatches =
                    cfg.edge_type >= 2 ||
                    (cfg.edge_polarity == 0 ? value > previousValue
                                            : value < previousValue);

                if (polarityMatches && diff >= sensitivity) {
                    const bool choose =
                        !found || cfg.edge_type == 0 ||
                        (cfg.edge_type == 1 && diff > bestDiff) ||
                        (cfg.edge_type == 2 && radius > bestRadius) ||
                        (cfg.edge_type == 3 && radius < bestRadius);

                    if (choose) {
                        bestPoint = cv::Point2f(
                            0.5f * (lastX + x), 0.5f * (lastY + y));
                        bestDiff = diff;
                        bestRadius = radius;
                        found = true;
                    }

                    if (cfg.edge_type == 0)
                        break;
                }
            }

            previousValue = value;
            lastX = x;
            lastY = y;
            havePrevious = true;
        }

        if (found)
            points.push_back(bestPoint);
    }

    result.valid_scans = static_cast<int>(points.size());
    result.edge_points = findCircleInliers(
        points, std::max(0.5, cfg.outlier_tolerance));

    result.used_points = static_cast<int>(result.edge_points.size());
    result.rate = 100.0 * result.used_points / scanCount;

    cv::circle(result.overlay, center, cvRound(inner),
               cv::Scalar(255, 0, 255), 2, cv::LINE_AA);
    cv::circle(result.overlay, center, cvRound(outer),
               cv::Scalar(255, 255, 0), 2, cv::LINE_AA);

    for (const auto& point : result.edge_points) {
        cv::circle(result.overlay, point, 2,
                   cv::Scalar(0, 210, 255), -1, cv::LINE_AA);
    }

    char text[200];
    if (result.used_points >= 3 && result.rate >= cfg.circle_rate &&
        fit(result.edge_points, result.fitted_center, result.fitted_radius)) {
        result.diameter = 2.0 * result.fitted_radius;
        result.decision = 1;

        cv::circle(result.overlay, result.fitted_center,
                   cvRound(result.fitted_radius),
                   cv::Scalar(0, 255, 0), 3, cv::LINE_AA);

        std::snprintf(text, sizeof(text),
                      "Circle OK | Dia %.2f px | Hits %d/%d | Inliers %d (%.1f%%)",
                      result.diameter, result.valid_scans, scanCount,
                      result.used_points, result.rate);
    } else {
        std::snprintf(text, sizeof(text),
                      "Circle NG | no valid fit | Hits %d/%d | Inliers %d (%.1f%%)",
                      result.valid_scans, scanCount, result.used_points,
                      result.rate);
    }

    result.message = text;
    return result;
}

}  // namespace ns_circle_pa
