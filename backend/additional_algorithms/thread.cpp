#include "thread.h"

#include <algorithm>
#include <cmath>
#include <utility>

namespace sv_thread_points {
namespace {

// Work in outward displacement, so both sides use the same signed profile.
struct Crest {
    int x;
    double prominence;
    int leftHalf;
    int rightHalf;
};

struct ThreadSide {
    std::vector<cv::Point> crests;
    std::vector<cv::Point> roots;
};

ThreadSide findThreadSide(const std::vector<int>& profile, int outward,
                          int minimumCrest, int minimumRoot)
{
    constexpr int smoothingRadius = 2;
    constexpr int minimumCrestWidth = 3;
    const int size = static_cast<int>(profile.size());
    std::vector<double> smooth(size);
    ThreadSide side;
    for (int first = 0; first < size;) {
        if (profile[first] < 0) {
            ++first;
            continue;
        }
        int end = first + 1;
        while (end < size && profile[end] >= 0) ++end;
        const int begin = first + smoothingRadius;
        const int stop = end - smoothingRadius;
        first = end;
        if (stop - begin < 5) continue;

        for (int x = begin; x < stop; ++x) {
            for (int d = -smoothingRadius; d <= smoothingRadius; ++d)
                smooth[x] += outward * profile[x + d];
            smooth[x] /= 2 * smoothingRadius + 1;
        }

        std::vector<Crest> candidates;
        double strongest = 0;
        for (int x = begin + 1; x + 1 < stop;) {
            const int left = x;
            while (x + 1 < stop && smooth[x + 1] == smooth[left]) ++x;
            const int right = x++;
            if (x >= stop || smooth[left] <= smooth[left - 1] || smooth[right] <= smooth[x])
                continue;

            const double peak = smooth[left];
            double before = peak;
            double after = peak;
            for (int k = left - 1; k >= begin && smooth[k] <= peak; --k)
                before = std::min(before, smooth[k]);
            for (int k = right + 1; k < stop && smooth[k] <= peak; ++k)
                after = std::min(after, smooth[k]);
            const double prominence = peak - std::max(before, after);
            if (prominence < minimumCrest) continue;

            const double half = peak - prominence / 2;
            int leftHalf = left;
            int rightHalf = right;
            while (leftHalf > begin && smooth[leftHalf - 1] >= half) --leftHalf;
            while (rightHalf + 1 < stop && smooth[rightHalf + 1] >= half) ++rightHalf;
            if (rightHalf - leftHalf + 1 < minimumCrestWidth) continue;
            strongest = std::max(strongest, prominence);
            candidates.push_back({(left + right) / 2, prominence, leftHalf, rightHalf});
        }

        // Use the observed flank relief to reject burrs and pixel stair-steps,
        // even when the configured absolute strength is very low.
        const double minimum = std::max<double>(minimumCrest, strongest * 0.4);
        std::stable_sort(candidates.begin(), candidates.end(), [](const Crest& a, const Crest& b) {
            return a.prominence > b.prominence;
        });
        std::vector<Crest> accepted;
        for (const auto& candidate : candidates) {
            if (candidate.prominence < minimum) break;
            const auto overlaps = [&](const Crest& other) {
                const int width = std::max(candidate.rightHalf - candidate.leftHalf,
                                           other.rightHalf - other.leftHalf);
                return std::abs(candidate.x - other.x) <= std::max(3, width);
            };
            if (std::none_of(accepted.begin(), accepted.end(), overlaps))
                accepted.push_back(candidate);
        }

        std::sort(accepted.begin(), accepted.end(), [](const Crest& a, const Crest& b) {
            return a.x < b.x;
        });
        for (const auto& crest : accepted)
            side.crests.emplace_back(crest.x, profile[crest.x]);
        for (size_t i = 1; i < accepted.size(); ++i) {
            const int left = accepted[i - 1].x;
            const int right = accepted[i].x;
            const auto valley = std::min_element(smooth.begin() + left + 1, smooth.begin() + right);
            const double depth = std::min(smooth[left], smooth[right]) - *valley;
            if (depth < minimumRoot) continue;
            // Pick the midpoint of the flat bottom of the valley.
            int rootLeft = static_cast<int>(valley - smooth.begin());
            int rootRight = rootLeft;
            while (rootRight + 1 < right && smooth[rootRight + 1] <= *valley + 0.5)
                ++rootRight;
            const int root = (rootLeft + rootRight) / 2;
            side.roots.emplace_back(root, profile[root]);
        }
    }
    std::reverse(side.crests.begin(), side.crests.end());
    return side;
}

bool largestComponent(cv::Mat& mask)
{
    cv::Mat labels, stats, centers;
    const int count = cv::connectedComponentsWithStats(mask, labels, stats, centers,
                                                       8, CV_32S);
    if (count < 2) return false;
    int largest = 1;
    for (int i = 2; i < count; ++i) {
        if (stats.at<int>(i, cv::CC_STAT_AREA) > stats.at<int>(largest, cv::CC_STAT_AREA))
            largest = i;
    }
    mask = labels == largest;
    return true;
}

void profiles(const cv::Mat& mask, std::vector<int>& top, std::vector<int>& bottom)
{
    top.assign(mask.cols, -1);
    bottom.assign(mask.cols, -1);
    for (int y = 0; y < mask.rows; ++y) {
        const auto* row = mask.ptr<unsigned char>(y);
        for (int x = 0; x < mask.cols; ++x) {
            if (!row[x]) continue;
            if (top[x] < 0) top[x] = y;
            bottom[x] = y;
        }
    }
}

double median(std::vector<double> values)
{
    std::sort(values.begin(), values.end());
    const auto middle = values.size() / 2;
    return (values[middle] + values[(values.size() - 1) / 2]) / 2;
}

double diameter(const std::vector<cv::Point>& top, const std::vector<cv::Point>& bottom,
                GuideKind kind, std::vector<Guide>& guides)
{
    if (top.empty() || bottom.empty()) return vision_measure::unavailable();
    std::vector<double> upper, lower;
    int first = top.front().x;
    int last = first;
    for (const auto& point : top) {
        upper.push_back(point.y);
        first = std::min(first, point.x);
        last = std::max(last, point.x);
    }
    for (const auto& point : bottom) {
        lower.push_back(point.y);
        first = std::min(first, point.x);
        last = std::max(last, point.x);
    }
    const double upperLevel = median(upper);
    const double lowerLevel = median(lower);
    const double width = lowerLevel - upperLevel;
    if (width <= 0) return vision_measure::unavailable();
    if (first == last) {
        first -= 3;
        last += 3;
    }
    for (double level : {upperLevel, lowerLevel}) {
        guides.push_back({cv::Point2f(first, level), cv::Point2f(last, level), kind});
    }
    return width;
}

double opposingCrestAngle(const std::vector<cv::Point>& top,
                          const std::vector<cv::Point>& bottom, double interval,
                          std::vector<Guide>& guides)
{
    std::vector<double> angles;
    for (const auto& upper : top) {
        // Both lists run right to left. Use the first lower crest beyond the interval.
        const auto lower = std::upper_bound(bottom.begin(), bottom.end(), upper.x - interval,
            [](double x, const cv::Point& point) { return x > point.x; });
        if (lower == bottom.end() || lower->y <= upper.y) continue;
        guides.push_back({cv::Point2f(upper), cv::Point2f(*lower), GuideKind::Angle});
        angles.push_back(std::atan2(lower->y - upper.y, lower->x - upper.x) * 180 / CV_PI);
    }
    return angles.empty() ? vision_measure::unavailable() : median(angles);
}

}

void drawGuide(cv::Mat& overlay, const Guide& guide)
{
    const cv::Scalar color = guide.kind == GuideKind::OD ? cv::Scalar(255, 255, 0)
        : guide.kind == GuideKind::ID ? cv::Scalar(255, 0, 255) : cv::Scalar(0, 255, 255);
    cv::line(overlay, cv::Point(cvRound(guide.start.x), cvRound(guide.start.y)),
             cv::Point(cvRound(guide.end.x), cvRound(guide.end.y)), color,
             guide.kind == GuideKind::Angle ? 1 : 2, cv::LINE_AA);
}

void drawMarker(cv::Mat& overlay, cv::Point point, bool crest)
{
    cv::drawMarker(overlay, point, crest ? cv::Scalar(0, 255, 0) : cv::Scalar(0, 165, 255),
                   crest ? cv::MARKER_DIAMOND : cv::MARKER_CROSS, 7, 2, cv::LINE_AA);
}

static Result runAlongAxis(cv::Mat mask, cv::Rect roi, const vizalg::Config& config,
                           bool vertical)
{
    Result result;
    result.message = "No complete thread silhouette | Include background on both sides";
    const bool accountForTilt = vizalg::param(config, 1, 0) != 0;
    const int strength = std::max(1, cvRound(vizalg::param(config, 2, 2)));
    const int rootStrength = std::max(1, cvRound(vizalg::param(config, 3, 1)));
    const double interval = vizalg::param(config, 4, 0.5);

    if (vertical) cv::rotate(mask, mask, cv::ROTATE_90_COUNTERCLOCKWISE);
    cv::morphologyEx(mask, mask, cv::MORPH_CLOSE, cv::getStructuringElement(cv::MORPH_RECT, {3, 3}));
    if (!largestComponent(mask)) return result;

    std::vector<int> upper, lower;
    profiles(mask, upper, lower);
    // A background component or a cropped flank usually meets a transverse edge.
    // Save this support before rotation introduces artificial blank borders.
    std::vector<bool> enclosed(mask.cols, false);
    int supported = 0;
    for (int x = 0; x < mask.cols; ++x) {
        enclosed[x] = upper[x] > 0 && lower[x] > upper[x] && lower[x] < mask.rows - 1;
        supported += enclosed[x];
    }
    if (supported < 9) return result;

    cv::Mat inverseRotation;
    if (accountForTilt) {
        profiles(mask, upper, lower);
        std::vector<cv::Point2f> centers;
        for (int x = mask.cols / 4; x < mask.cols; ++x) {
            if (enclosed[x])
                centers.emplace_back(x, (upper[x] + lower[x]) / 2.f);
        }
        if (centers.size() >= 5) {
            cv::Vec4f axis;
            cv::fitLine(centers, axis, cv::DIST_HUBER, 0, 0.01, 0.01);
            double angle = std::atan2(axis[1], axis[0]) * 180 / CV_PI;
            if (angle > 90) angle -= 180;
            if (angle < -90) angle += 180;
            const auto rotation = cv::getRotationMatrix2D(
                cv::Point2f(mask.cols / 2.f, mask.rows / 2.f), angle, 1);
            cv::warpAffine(mask, mask, rotation, mask.size(), cv::INTER_NEAREST);
            cv::invertAffineTransform(rotation, inverseRotation);
            if (!largestComponent(mask)) {
                result.message = "No thread silhouette after tilt correction";
                return result;
            }
        }
    }

    profiles(mask, upper, lower);
    for (int x = 0; x < mask.cols; ++x) {
        if (upper[x] <= 0 || lower[x] >= mask.rows - 1 || lower[x] <= upper[x])
            upper[x] = lower[x] = -1;
    }

    const auto top = findThreadSide(upper, -1, strength, rootStrength);
    const auto bottom = findThreadSide(lower, 1, strength, rootStrength);
    const auto toImage = [&](cv::Point2f point) {
        if (!inverseRotation.empty()) {
            const auto* a = inverseRotation.ptr<double>(0);
            const auto* b = inverseRotation.ptr<double>(1);
            point = cv::Point2f(a[0]*point.x + a[1]*point.y + a[2],
                                b[0]*point.x + b[1]*point.y + b[2]);
        }
        if (vertical) point = cv::Point2f(roi.width - 1 - point.y, point.x);
        return point + cv::Point2f(roi.tl());
    };
    const auto addMarkers = [&](const std::vector<cv::Point>& points, bool crest) {
        for (const auto& point : points) {
            const auto mapped = toImage(cv::Point2f(point));
            const cv::Point pixel(cvRound(mapped.x), cvRound(mapped.y));
            if (roi.contains(pixel)) result.markers.push_back({pixel, crest});
        }
    };
    addMarkers(top.crests, true);
    addMarkers(bottom.crests, true);
    addMarkers(top.roots, false);
    addMarkers(bottom.roots, false);

    const auto count = std::min(top.crests.size(), bottom.crests.size());
    result.valid = true;
    result.pass = count > 0;
    result.value = static_cast<double>(count);
    if (result.pass) {
        result.measurements[0].value = opposingCrestAngle(top.crests, bottom.crests, interval, result.guides);
        result.measurements[1].value = diameter(top.crests, bottom.crests, GuideKind::OD, result.guides);
        result.measurements[2].value = diameter(top.roots, bottom.roots, GuideKind::ID, result.guides);
    }
    for (auto& guide : result.guides) {
        guide.start = toImage(guide.start);
        guide.end = toImage(guide.end);
    }
    result.message = "Thread count: " + std::to_string(count) +
        " (crest counts: " + std::to_string(top.crests.size()) + " / " +
        std::to_string(bottom.crests.size()) + ")";
    if (!result.pass) result.message += " | Check corner_strength or ROI coverage on both sides";
    return result;
}

Result run(const cv::Mat& image, cv::Rect roi, const vizalg::Config& config)
{
    Result result;
    result.message = "Invalid thread image or ROI";
    roi &= cv::Rect(0, 0, image.cols, image.rows);
    if (image.empty() || image.depth() != CV_8U || roi.width < 9 || roi.height < 9)
        return result;

    cv::Mat gray;
    if (image.channels() == 1) gray = image(roi);
    else if (image.channels() == 3) cv::cvtColor(image(roi), gray, cv::COLOR_BGR2GRAY);
    else if (image.channels() == 4) cv::cvtColor(image(roi), gray, cv::COLOR_BGRA2GRAY);
    else return result;

    cv::Mat intermediate;
    cv::inRange(gray, cv::Scalar(1), cv::Scalar(254), intermediate);
    if (cv::countNonZero(intermediate) != 0) {
        result.message = "Thread Points requires a 0/255 binary mask from Preprocessing";
        return result;
    }

    const cv::Mat& bright = gray;
    cv::Mat dark;
    cv::bitwise_not(bright, dark);
    result.message = "No complete thread silhouette | Check threshold and include background on both sides";
    const cv::Mat* masks[] = {&bright, &dark};
    for (const auto* polarity : masks) {
        for (bool vertical : {false, true}) {
            auto candidate = runAlongAxis(polarity->clone(), roi, config, vertical);
            if (!candidate.valid) continue;
            if (!result.valid || candidate.value > result.value ||
                (candidate.value == result.value && candidate.markers.size() > result.markers.size()))
                result = std::move(candidate);
        }
    }

    if (image.channels() == 4) cv::cvtColor(image, result.overlay, cv::COLOR_BGRA2BGR);
    else result.overlay = vizalg::bgr(image);
    for (const auto& marker : result.markers) drawMarker(result.overlay, marker.point, marker.crest);
    return result;
}

}
