#include "sv_contour_match.h"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <limits>
#include <sstream>
#include <utility>

namespace sv_contour_match {
namespace {

using Contour = std::vector<cv::Point>;
constexpr int sampleCount = 256;

struct Candidate {
    Contour points;
    double area;
};

struct Samples {
    std::vector<cv::Point2d> centered;
    cv::Point2d center;
    double energy = 0;
};

Samples sample(const Contour& points)
{
    Samples result;
    std::vector<double> lengths(points.size() + 1, 0.0);
    for (size_t i = 0; i < points.size(); ++i) {
        lengths[i + 1] = lengths[i] +
            cv::norm(points[(i + 1) % points.size()] - points[i]);
    }

    size_t segment = 0;
    for (int i = 0; i < sampleCount; ++i) {
        const double target = lengths.back() * i / sampleCount;
        while (lengths[segment + 1] <= target) ++segment;
        const double fraction = (target - lengths[segment]) /
                                (lengths[segment + 1] - lengths[segment]);
        const cv::Point2d a(points[segment]);
        const cv::Point2d b(points[(segment + 1) % points.size()]);
        result.centered.push_back(a + (b - a) * fraction);
        result.center += result.centered.back();
    }

    result.center *= 1.0 / sampleCount;
    for (auto& point : result.centered) {
        point -= result.center;
        result.energy += point.dot(point);
    }
    return result;
}

struct Alignment {
    int phase = 0;
    int direction = 1;
    double cosine = 1;
    double sine = 0;
};

int indexAt(int i, const Alignment& alignment)
{
    return (alignment.phase + alignment.direction * i + sampleCount) % sampleCount;
}

Alignment align(const Samples& master, const Samples& test)
{
    // For each possible starting point, solve the optimal proper rotation.
    // Checking both traversal orders accommodates different contour winding.
    Alignment best;
    double bestCorrelation = -1;
    for (int direction : {1, -1}) {
        for (int phase = 0; phase < sampleCount; ++phase) {
            Alignment trial;
            trial.phase = phase;
            trial.direction = direction;
            double dot = 0;
            double cross = 0;
            for (int i = 0; i < sampleCount; ++i) {
                const auto& a = test.centered[indexAt(i, trial)];
                const auto& b = master.centered[i];
                dot += a.dot(b);
                cross += a.cross(b);
            }
            const double correlation = std::hypot(dot, cross);
            if (correlation > bestCorrelation && correlation > 0) {
                bestCorrelation = correlation;
                trial.cosine = dot / correlation;
                trial.sine = cross / correlation;
                best = trial;
            }
        }
    }
    return best;
}

struct Metrics {
    double score = 0;
    double rms = 0;
    double local = 0;
    double areaChange = 0;
    double centerShift = 0;
};

Metrics compare(const Samples& master, const Samples& test,
                double masterArea, double testArea)
{
    const auto pose = align(master, test);
    double sum = 0;
    std::vector<double> errors;
    errors.reserve(sampleCount);
    for (int i = 0; i < sampleCount; ++i) {
        const auto& a = test.centered[indexAt(i, pose)];
        const cv::Point2d rotated(pose.cosine * a.x - pose.sine * a.y,
                                  pose.sine * a.x + pose.cosine * a.y);
        const auto delta = rotated - master.centered[i];
        const double squared = delta.dot(delta);
        errors.push_back(squared);
        sum += squared;
    }

    Metrics metrics;
    metrics.rms = std::sqrt(sum / sampleCount);
    // Short moving RMS catches localized defects while reducing single-pixel noise.
    for (int i = 0; i < sampleCount; ++i) {
        const double local = std::sqrt((errors[i] + errors[(i + 1) % sampleCount] +
                                       errors[(i + 2) % sampleCount]) / 3);
        metrics.local = std::max(metrics.local, local);
    }
    const double referenceRadius = std::sqrt(master.energy / sampleCount);
    metrics.score = std::max(1.0, 100 * std::exp(-metrics.rms / referenceRadius));
    metrics.areaChange = 100 * std::abs(testArea - masterArea) / masterArea;
    metrics.centerShift = cv::norm(test.center - master.center);
    return metrics;
}

double limitRatio(double value, double limit)
{
    if (limit > 0) return value / limit;
    return value <= 1e-9 ? 0 : std::numeric_limits<double>::infinity();
}

double worstLimitRatio(const Metrics& m, const Limits& limits)
{
    return std::max({limitRatio(100 - m.score, 100 - limits.minScore),
                     limitRatio(m.rms, limits.maxRmsPx),
                     limitRatio(m.local, limits.maxLocalPx),
                     limitRatio(m.areaChange, limits.maxAreaChangePct)});
}

}

BoundaryMatch matchBoundaries(const Master& master,
    const std::vector<const std::vector<cv::Point>*>& candidates,
    const Limits& limits)
{
    BoundaryMatch result;
    const double orientedMasterArea = master.points.size() >= 3 ?
        cv::contourArea(master.points, true) : 0;
    const double masterArea = std::abs(orientedMasterArea);
    if (masterArea <= 5) {
        result.message = "Teach Master Contour on a good slot";
        return result;
    }

    result.valid = true;
    const Samples reference = sample(master.points);
    double bestRatio = std::numeric_limits<double>::infinity();
    Metrics metrics;
    for (size_t i = 0; i < candidates.size(); ++i) {
        const auto& candidate = *candidates[i];
        const double area = cv::contourArea(candidate, true);
        if (std::abs(area) <= 5 || (area < 0) != (orientedMasterArea < 0)) continue;

        const Samples current = sample(candidate);
        if (limitRatio(cv::norm(current.center - reference.center),
                       limits.maxCenterShiftPx) > 1) continue;

        const Metrics measured = compare(reference, current, masterArea, std::abs(area));
        const double ratio = worstLimitRatio(measured, limits);
        if (result.index < 0 || ratio < bestRatio) {
            result.index = static_cast<int>(i);
            metrics = measured;
            bestRatio = ratio;
        }
    }
    if (result.index < 0) {
        result.message = "NG | No compatible contour near the taught slot position";
        return result;
    }

    result.pass = bestRatio <= 1;
    result.score = metrics.score;
    std::ostringstream message;
    message << (result.pass ? "OK" : "NG | Shape differs")
            << std::fixed << std::setprecision(2)
            << " | Score " << metrics.score << "%"
            << " | RMS " << metrics.rms << " px"
            << " | Local " << metrics.local << " px"
            << " | Area change " << metrics.areaChange << "%"
            << " | Center shift " << metrics.centerShift << " px";
    result.message = message.str();
    return result;
}

bool scoreBoundary(const Master& master, const std::vector<cv::Point>& boundary,
                   double& score)
{
    if (master.points.size() < 3 || boundary.size() < 3) return false;
    const double masterArea = cv::contourArea(master.points);
    const double boundaryArea = cv::contourArea(boundary);
    if (masterArea <= 0 || boundaryArea <= 0) return false;

    score = compare(sample(master.points), sample(boundary), masterArea, boundaryArea).score;
    return std::isfinite(score);
}

Result run(const cv::Mat& image, cv::Rect roi, Master& master,
           bool teach, const Limits& limits, int teachRank)
{
    Result result;
    if (image.empty() || image.type() != CV_8UC1) {
        result.message = "Requires an 8-bit binary mask from Preprocessing";
        return result;
    }
    result.overlay = vizalg::bgr(image);
    const cv::Rect imageBounds(0, 0, image.cols, image.rows);
    if (roi.empty() || (roi & imageBounds) != roi) {
        result.message = "Contour ROI is empty or outside the processed image";
        return result;
    }

    cv::Mat mask = image(roi);
    cv::Mat intermediate;
    cv::inRange(mask, 1, 254, intermediate);
    if (cv::countNonZero(intermediate) != 0) {
        result.message = "Add Threshold in Preprocessing for a filled 0/255 mask";
        return result;
    }

    std::vector<Contour> contours;
    cv::findContours(mask.clone(), contours, cv::RETR_LIST, cv::CHAIN_APPROX_NONE);
    std::vector<Candidate> candidates;
    for (auto& contour : contours) {
        const double area = std::abs(cv::contourArea(contour));
        const auto bounds = cv::boundingRect(contour);
        if (area <= 5 || bounds.x == 0 || bounds.y == 0 ||
            bounds.br().x >= mask.cols || bounds.br().y >= mask.rows) {
            continue;
        }
        candidates.push_back({std::move(contour), area});
    }

    const Candidate* selected = nullptr;
    if (teach) {
        std::stable_sort(candidates.begin(), candidates.end(),
                         [](const Candidate& a, const Candidate& b) {
                             return a.area > b.area;
                         });
        if (teachRank < 1 || static_cast<size_t>(teachRank) > candidates.size()) {
            result.message = "Teaching failed: requested contour rank is absent";
            return result;
        }
        selected = &candidates[teachRank - 1];
        master.points = selected->points;
        result.pass = true;
    } else {
        std::vector<const Contour*> boundaries;
        for (const auto& candidate : candidates) boundaries.push_back(&candidate.points);
        const auto match = matchBoundaries(master, boundaries, limits);
        result.valid = match.valid;
        result.value = match.valid ? match.score : -1;
        result.pass = match.pass;
        result.message = match.message;
        if (match.index < 0) return result;
        selected = &candidates[match.index];
    }

    if (teach) {
        result.valid = true;
        result.value = 100;
        result.message = "Master contour taught | Score 100%";
    }
    result.boundary = selected->points;
    for (auto& point : result.boundary) point += roi.tl();
    const cv::Scalar color = result.pass ? cv::Scalar(0, 255, 0) : cv::Scalar(0, 0, 255);
    cv::polylines(result.overlay, std::vector<Contour>{result.boundary}, true,
                  color, 2, cv::LINE_AA);
    return result;
}

}
