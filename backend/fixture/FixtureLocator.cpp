#include "FixtureLocator.h"
#include <iostream>
#include <cmath>
#include <chrono>
#include <algorithm>
#include <unordered_map>

namespace {

cv::Mat toGray(const cv::Mat& img)
{
    cv::Mat gray;
    if (img.channels() == 3)
        cv::cvtColor(img, gray, cv::COLOR_BGR2GRAY);
    else if (img.channels() == 4)
        cv::cvtColor(img, gray, cv::COLOR_BGRA2GRAY);
    else
        gray = img;
    return gray;
}

// Auto-invert heuristic identical in spirit to the one already validated in
// the circlip project: after Otsu thresholding, if the border of the region
// is mostly white, the polarity is probably inverted relative to what we
// want (object as white), so flip it.
void otsuWithAutoInvert(const cv::Mat& gray, cv::Mat& bin)
{
    cv::threshold(gray, bin, 0, 255, cv::THRESH_BINARY | cv::THRESH_OTSU);

    int borderThickness = std::max(1, std::min(gray.rows, gray.cols) / 100);
    borderThickness = std::min(borderThickness, 5);

    cv::Rect fullRt(0, 0, bin.cols, bin.rows);
    long long borderWhite = 0, borderTotal = 0;

    auto strip = [&](const cv::Rect& r)
    {
        cv::Rect rr = r & fullRt;
        if (rr.width <= 0 || rr.height <= 0) return;
        borderWhite += cv::countNonZero(bin(rr));
        borderTotal += (long long)rr.width * rr.height;
    };

    strip(cv::Rect(0, 0, bin.cols, borderThickness));
    strip(cv::Rect(0, bin.rows - borderThickness, bin.cols, borderThickness));
    strip(cv::Rect(0, 0, borderThickness, bin.rows));
    strip(cv::Rect(bin.cols - borderThickness, 0, borderThickness, bin.rows));

    if (borderTotal > 0 && (double)borderWhite / borderTotal > 0.5)
        cv::bitwise_not(bin, bin);
}

// CONTOUR's binarization, with an optional MANUAL override -- see the
// Params comment on contour_threshold_val for the full rationale (found
// missing by comparing directly against a reference tool that has this as
// a first-class "Threshold Mode: Manual / Auto" option). thresholdVal==0
// keeps today's behavior (otsuWithAutoInvert, including its auto-invert
// border-majority heuristic) unchanged for every fixture that doesn't set
// this. A nonzero value uses a fixed cut point instead -- same
// abs(value)/sign-for-polarity convention as the reference tool, ported
// directly rather than reinvented, since that convention is already
// proven there.
void thresholdWithOverride(const cv::Mat& gray, cv::Mat& bin, int thresholdVal)
{
    if (thresholdVal == 0)
    {
        otsuWithAutoInvert(gray, bin);
        return;
    }

    int t = thresholdVal;
    if (t > 255) t = 255;
    if (t < -255) t = -255;

    int threshAbs = std::abs(t);
    int threshType = (t > 0) ? cv::THRESH_BINARY : cv::THRESH_BINARY_INV;
    cv::threshold(gray, bin, threshAbs, 255, threshType);
}

// Coarse-then-fine angle search: correlates `templateImg` (the learned
// orientation crop) against `testImg` (a same-scale crop around the
// candidate in the test image) over a range of rotation hypotheses, and
// returns the best-scoring angle.
//
// PERF: this went through the exact same lesson already learned the hard
// way in the circlip project -- an unparallelized ~60-iteration angle sweep,
// each doing copyMakeBorder+warpAffine+matchTemplate on a few-hundred-pixel
// image, cost 6+ SECONDS. Fixed the same proven way: parallelize both the
// coarse and fine sweeps with cv::parallel_for_, and downsample for the
// coarse pass (pyramid), refining at full resolution only in a narrow
// window around the coarse-found angle. Same search coverage (every
// candidate angle still gets evaluated), just computed in parallel and at
// lower resolution where full precision isn't needed yet.
double searchBestAngle(const cv::Mat& templateImg, const cv::Mat& testImg,
                        int coarseStep, int fineRange, int fineStep,
                        double& bestScoreOut)
{
    int diag = (int)std::ceil(std::sqrt((double)(testImg.cols * testImg.cols +
                                                   testImg.rows * testImg.rows)));
    int targetW = std::max(diag, templateImg.cols + 2);
    int targetH = std::max(diag, templateImg.rows + 2);
    int padW = std::max(0, targetW - testImg.cols);
    int padH = std::max(0, targetH - testImg.rows);

    cv::Mat padded;
    cv::copyMakeBorder(testImg, padded, padH / 2, padH - padH / 2, padW / 2, padW - padW / 2,
                        cv::BORDER_CONSTANT, cv::Scalar(0));

    auto scoreAt = [](const cv::Mat& templ, const cv::Mat& pad, double angle) -> double
    {
        cv::Point2f center(pad.cols / 2.0f, pad.rows / 2.0f);
        cv::Mat M = cv::getRotationMatrix2D(center, angle, 1.0);
        cv::Mat rotated;
        cv::warpAffine(pad, rotated, M, pad.size(), cv::INTER_LINEAR, cv::BORDER_CONSTANT, cv::Scalar(0));
        if (rotated.cols < templ.cols || rotated.rows < templ.rows)
            return -1.0;
        cv::Mat result;
        cv::matchTemplate(rotated, templ, result, cv::TM_CCOEFF_NORMED);
        double minVal, maxVal;
        cv::minMaxLoc(result, &minVal, &maxVal);
        return maxVal;
    };

    // ---- Coarse pass: downsampled, parallelized over all candidate angles ----
    const double pyrScale = 0.25;
    cv::Mat paddedSmall, templateSmall;
    cv::resize(padded, paddedSmall, cv::Size(), pyrScale, pyrScale, cv::INTER_AREA);
    cv::resize(templateImg, templateSmall, cv::Size(), pyrScale, pyrScale, cv::INTER_AREA);

    std::vector<int> coarseAngles;
    for (int a = -180; a < 180; a += coarseStep)
        coarseAngles.push_back(a);

    std::vector<double> coarseScores(coarseAngles.size(), -1.0);

#ifdef FIXTURE_LOCATOR_PROFILE
    auto tCoarseStart = std::chrono::high_resolution_clock::now();
#endif

    if (templateSmall.cols >= 5 && templateSmall.rows >= 5)
    {
        cv::parallel_for_(cv::Range(0, (int)coarseAngles.size()), [&](const cv::Range& range)
        {
            for (int i = range.start; i < range.end; i++)
                coarseScores[i] = scoreAt(templateSmall, paddedSmall, coarseAngles[i]);
        });
    }

    double bestAngle = 0.0, bestScore = -1.0;
    for (size_t i = 0; i < coarseAngles.size(); i++)
    {
        if (coarseScores[i] > bestScore) { bestScore = coarseScores[i]; bestAngle = coarseAngles[i]; }
    }

#ifdef FIXTURE_LOCATOR_PROFILE
    auto tCoarseEnd = std::chrono::high_resolution_clock::now();
    std::cout << "  [angle search] coarse: "
              << std::chrono::duration_cast<std::chrono::milliseconds>(tCoarseEnd-tCoarseStart).count()
              << "ms (" << coarseAngles.size() << " angles @ " << paddedSmall.cols << "x" << paddedSmall.rows << ")"
              << std::endl;
#endif

    // ---- Fine pass: moderately downsampled (full pixel resolution isn't
    // needed for angle estimation -- only pixel-position estimation, which
    // is handled separately via contour centroid, needs full precision),
    // narrow angular window, parallelized ----
    const double fineScale = 0.5;
    cv::Mat paddedFine, templateFine;
    cv::resize(padded, paddedFine, cv::Size(), fineScale, fineScale, cv::INTER_AREA);
    cv::resize(templateImg, templateFine, cv::Size(), fineScale, fineScale, cv::INTER_AREA);

    std::vector<int> fineOffsets;
    for (int da = -fineRange; da <= fineRange; da += fineStep)
        fineOffsets.push_back(da);

    std::vector<double> fineScores(fineOffsets.size(), -1.0);

    if (templateFine.cols >= 5 && templateFine.rows >= 5)
    {
        cv::parallel_for_(cv::Range(0, (int)fineOffsets.size()), [&](const cv::Range& range)
        {
            for (int i = range.start; i < range.end; i++)
                fineScores[i] = scoreAt(templateFine, paddedFine, bestAngle + fineOffsets[i]);
        });
    }

    double fineBestAngle = bestAngle, fineBestScore = bestScore;
    for (size_t i = 0; i < fineOffsets.size(); i++)
    {
        if (fineScores[i] > fineBestScore) { fineBestScore = fineScores[i]; fineBestAngle = bestAngle + fineOffsets[i]; }
    }

#ifdef FIXTURE_LOCATOR_PROFILE
    auto tFineEnd = std::chrono::high_resolution_clock::now();
    std::cout << "  [angle search] fine: "
              << std::chrono::duration_cast<std::chrono::milliseconds>(tFineEnd-tCoarseEnd).count()
              << "ms (" << fineOffsets.size() << " angles @ " << paddedFine.cols << "x" << paddedFine.rows << ")"
              << std::endl;
#endif

    bestScoreOut = fineBestScore;
    return fineBestAngle;
}

// Superseded by searchBestAngleChamferTwoLevel() below -- kept only as a
// single-level reference implementation (was: correct but too slow at a
// tight coarse step on a large real part; see the two-level version's own
// comment for the measured before/after). No remaining callers.

// TWO-LEVEL version of the chamfer angle search -- built specifically to
// recover the speed the correctness fix above spent. Confirmed directly
// against real production timing: tightening contour_angle_coarse_step
// to satisfy the "no more than ~3px drift for the farthest point" rule at
// FULL resolution made the angle search itself cost 100-264ms per frame
// on real hardware (was ~8x more coarse candidates at full image
// resolution). Same principle GRADIENT's own pyramid already uses: do
// the coarse pass on a heavily DOWNSAMPLED image with a SUBSAMPLED point
// set -- both shrink by the same factor, so the identical "~3px drift"
// safety criterion is satisfied by a much COARSER degree step at this
// resolution (fewer candidates, and each one is cheaper: fewer points,
// smaller image) -- then refine with the FULL point set against the
// FULL-resolution DT, but only in a small window around the coarse
// winner instead of sweeping the whole range at full precision.
double searchBestAngleChamferTwoLevel(const std::vector<cv::Point2f>& refPtsCentered,
                                       const cv::Mat& fineDt, const cv::Mat& boundaryInv,
                                       cv::Point2f center, double scale,
                                       int fineStep, double maxDistPx, double& bestScoreOut,
                                       double searchRangeDeg, int minFineHalfRangeDeg)
{
    bestScoreOut = -1.0;
    if (refPtsCentered.empty() || fineDt.empty())
        return 0.0;

    auto scoreAt = [](const std::vector<cv::Point2f>& pts, const cv::Mat& dtImg,
                       cv::Point2f c, double sc, double maxD, double angleDeg) -> double
    {
        double rad = angleDeg * CV_PI / 180.0;
        double cc = std::cos(rad), ss = std::sin(rad);
        double sumDist = 0.0;
        for (const auto& p : pts)
        {
            double rx = (p.x * cc - p.y * ss) * sc + c.x;
            double ry = (p.x * ss + p.y * cc) * sc + c.y;
            int ix = (int)std::lround(rx), iy = (int)std::lround(ry);
            double d = (ix >= 0 && iy >= 0 && ix < dtImg.cols && iy < dtImg.rows)
                       ? std::min((double)dtImg.at<float>(iy, ix), maxD) : maxD;
            sumDist += d;
        }
        return std::max(0.0, 1.0 - (sumDist / (double)pts.size()) / maxD);
    };

    // ---- Coarse level ----
    double coarseTargetDim = 450.0;
    double dsScale = std::min(1.0, coarseTargetDim / (double)std::max(boundaryInv.cols, boundaryInv.rows));
    cv::Mat coarseBoundaryInv;
    if (dsScale < 1.0)
        cv::resize(boundaryInv, coarseBoundaryInv, cv::Size(), dsScale, dsScale, cv::INTER_NEAREST);
    else
        coarseBoundaryInv = boundaryInv;
    cv::Mat coarseDt;
    cv::distanceTransform(coarseBoundaryInv, coarseDt, cv::DIST_L2, 3);

    std::vector<cv::Point2f> coarsePts;
    coarsePts.reserve(160);
    size_t stride = std::max((size_t)1, refPtsCentered.size() / 150);
    for (size_t i = 0; i < refPtsCentered.size(); i += stride)
        coarsePts.push_back(refPtsCentered[i]);

    cv::Point2f coarseCenter(center.x * (float)dsScale, center.y * (float)dsScale);
    double coarseScale = scale * dsScale;
    double coarseMaxDist = std::max(1.0, maxDistPx * dsScale);

    double maxPtRadius = 1.0;
    for (const auto& p : coarsePts)
        maxPtRadius = std::max(maxPtRadius, std::sqrt((double)p.x * p.x + (double)p.y * p.y));
    // REAL PERF ISSUE FOUND after first attempt at this fix: reusing the
    // same tight ~3px drift target for the COARSE pass as the fine pass
    // needs meant coarseStepDeg kept floor-clamping to the same 1deg
    // minimum regardless of downsampling -- measured no real speedup
    // (58ms average, same as the single-level version). The coarse pass's
    // only job is finding the right NEIGHBORHOOD before the fine pass (at
    // full resolution/full points) narrows in -- it doesn't need the
    // fine pass's own precision. A much more forgiving ~15px target here
    // gives a genuinely coarser step (candidate count actually drops),
    // while the fine pass below still does the real narrowing at full
    // precision within the resulting window.
    double targetPxDrift = 15.0;
    double maxSafeStepRad = std::asin(std::min(1.0, targetPxDrift / std::max(1e-3, maxPtRadius * coarseScale)));
    double coarseStepDeg = std::max(1.0, std::floor(maxSafeStepRad * 180.0 / CV_PI));

    double angleRangeDeg = std::max(1.0, std::min(180.0, searchRangeDeg));
    std::vector<int> coarseAngles;
    for (int a = -(int)std::round(angleRangeDeg); a < (int)std::round(angleRangeDeg); a += (int)coarseStepDeg)
        coarseAngles.push_back(a);

    std::vector<double> coarseScores(coarseAngles.size(), -1.0);
    cv::parallel_for_(cv::Range(0, (int)coarseAngles.size()), [&](const cv::Range& range)
    {
        for (int i = range.start; i < range.end; i++)
            coarseScores[i] = scoreAt(coarsePts, coarseDt, coarseCenter, coarseScale, coarseMaxDist, coarseAngles[i]);
    });

    double coarseBestAngle = 0.0, coarseBestScore = -1.0;
    for (size_t i = 0; i < coarseAngles.size(); i++)
        if (coarseScores[i] > coarseBestScore) { coarseBestScore = coarseScores[i]; coarseBestAngle = coarseAngles[i]; }

    // ---- Fine level: full point set, full-res DT, narrow window ----
    // Widened margin (was coarseStepDeg+2) since the coarse pass now uses
    // a looser ~15px tolerance (see above) -- give the fine pass enough
    // room to still land on the true peak even if the coarse winner isn't
    // dead-center in the right neighborhood.
    double fineHalfRange = std::max((double)minFineHalfRangeDeg, coarseStepDeg * 1.5 + 3.0);
    std::vector<double> fineOffsets;
    for (double da = -fineHalfRange; da <= fineHalfRange; da += fineStep)
        fineOffsets.push_back(da);

    std::vector<double> fineScores(fineOffsets.size(), -1.0);
    cv::parallel_for_(cv::Range(0, (int)fineOffsets.size()), [&](const cv::Range& range)
    {
        for (int i = range.start; i < range.end; i++)
            fineScores[i] = scoreAt(refPtsCentered, fineDt, center, scale, maxDistPx, coarseBestAngle + fineOffsets[i]);
    });

    double fineBestAngle = coarseBestAngle, fineBestScore = coarseBestScore;
    for (size_t i = 0; i < fineOffsets.size(); i++)
        if (fineScores[i] > fineBestScore) { fineBestScore = fineScores[i]; fineBestAngle = coarseBestAngle + fineOffsets[i]; }

    bestScoreOut = fineBestScore;
    return fineBestAngle;
}

} // namespace


void FixtureLocator::rebuildChamferPoints()
{
    ref_contour_pts_centered_.clear();
    int n = (int)ref_contour_.size();
    if (n < 2)
        return;

    std::vector<double> cum(n + 1, 0.0);
    for (int i = 0; i < n; i++)
    {
        cv::Point2f a((float)ref_contour_[i].x, (float)ref_contour_[i].y);
        cv::Point2f b((float)ref_contour_[(i + 1) % n].x, (float)ref_contour_[(i + 1) % n].y);
        cum[i + 1] = cum[i] + cv::norm(b - a);
    }
    double perimeter = cum[n];
    if (perimeter <= 0.0)
        return;

    int target = std::max(1, params_.contour_chamfer_sample_points);

    // Small helper: uniform-arc-length point AT a given target distance
    // along the ORIGINAL (raw) contour -- used for both stages below.
    auto sampleAtArcLength = [&](double targetDist, int& segIdxInOut) -> cv::Point2f
    {
        while (segIdxInOut < n && cum[segIdxInOut + 1] < targetDist)
            segIdxInOut++;
        if (segIdxInOut >= n)
            segIdxInOut = n - 1;
        cv::Point2f a((float)ref_contour_[segIdxInOut].x, (float)ref_contour_[segIdxInOut].y);
        cv::Point2f b((float)ref_contour_[(segIdxInOut + 1) % n].x, (float)ref_contour_[(segIdxInOut + 1) % n].y);
        double segLen = cum[segIdxInOut + 1] - cum[segIdxInOut];
        double t = (segLen > 1e-9) ? (targetDist - cum[segIdxInOut]) / segLen : 0.0;
        t = std::clamp(t, 0.0, 1.0);
        return a + (float)t * (b - a);
    };

    if (params_.contour_curvature_weight <= 0.0)
    {
        // Old behavior, unchanged: pure arc-length-uniform.
        ref_contour_pts_centered_.reserve(target);
        int segIdx = 0;
        for (int k = 0; k < target; k++)
        {
            cv::Point2f p = sampleAtArcLength(perimeter * (double)k / (double)target, segIdx);
            ref_contour_pts_centered_.push_back(cv::Point2f(p.x - ref_contour_center_.x, p.y - ref_contour_center_.y));
        }
        return;
    }

    // ---- Stage A: fine uniform-arc-length resample -- a clean, evenly-
    // spaced polyline to compute stable curvature estimates from (raw
    // CHAIN_APPROX_SIMPLE points are too irregularly spaced to
    // differentiate directly). 4x the final target is enough resolution
    // to resolve a real taper/corner without being expensive -- this
    // whole function only runs at learn()/load() time, not per-frame. ----
    int nFine = std::max(target * 4, 200);
    std::vector<cv::Point2f> fine(nFine);
    {
        int segIdx = 0;
        for (int k = 0; k < nFine; k++)
            fine[k] = sampleAtArcLength(perimeter * (double)k / (double)nFine, segIdx);
    }

    // ---- Stage B: local curvature at each fine point -- angle change
    // between the incoming and outgoing direction over a small window,
    // in radians. A long straight run scores ~0; a corner or taper
    // transition scores higher. ----
    int window = std::max(1, nFine / 100); // ~1% of perimeter, scales with contour size
    std::vector<double> curvature(nFine, 0.0);
    for (int k = 0; k < nFine; k++)
    {
        cv::Point2f prev = fine[(k - window + nFine) % nFine];
        cv::Point2f cur = fine[k];
        cv::Point2f next = fine[(k + window) % nFine];

        cv::Point2f inDir = cur - prev, outDir = next - cur;
        double inLen = cv::norm(inDir), outLen = cv::norm(outDir);
        if (inLen < 1e-6 || outLen < 1e-6)
            continue;

        double cosAngle = (inDir.x * outDir.x + inDir.y * outDir.y) / (inLen * outLen);
        cosAngle = std::clamp(cosAngle, -1.0, 1.0);
        curvature[k] = std::acos(cosAngle); // 0 = straight, up to pi = sharp reversal
    }

    // ---- Stage C: cumulative WEIGHTED arc length -- base weight 1 per
    // fine-sample step (so straight runs still get some representation,
    // never zero) plus extra weight proportional to local curvature. ----
    std::vector<double> weightedCum(nFine + 1, 0.0);
    for (int k = 0; k < nFine; k++)
    {
        double stepLen = cv::norm(fine[(k + 1) % nFine] - fine[k]);
        double weight = 1.0 + params_.contour_curvature_weight * curvature[k];
        weightedCum[k + 1] = weightedCum[k] + stepLen * weight;
    }
    double totalWeighted = weightedCum[nFine];
    if (totalWeighted <= 0.0)
        return;

    // ---- Stage D: resample uniformly in WEIGHTED arc-length space --
    // naturally places more of the fixed point budget where curvature
    // (weight) is high, fewer where the boundary is featureless. ----
    ref_contour_pts_centered_.reserve(target);
    int fineIdx = 0;
    for (int k = 0; k < target; k++)
    {
        double targetW = totalWeighted * (double)k / (double)target;
        while (fineIdx < nFine && weightedCum[fineIdx + 1] < targetW)
            fineIdx++;
        if (fineIdx >= nFine)
            fineIdx = nFine - 1;

        double segW = weightedCum[fineIdx + 1] - weightedCum[fineIdx];
        double t = (segW > 1e-9) ? (targetW - weightedCum[fineIdx]) / segW : 0.0;
        t = std::clamp(t, 0.0, 1.0);

        cv::Point2f p = fine[fineIdx] + (float)t * (fine[(fineIdx + 1) % nFine] - fine[fineIdx]);
        ref_contour_pts_centered_.push_back(cv::Point2f(p.x - ref_contour_center_.x, p.y - ref_contour_center_.y));
    }
}


namespace {

// Greedy min-distance point subsampling, sorted by strength (magnitude)
// descending -- same purpose as CONTOUR's arc-length/curvature-weighted
// resampling (concentrate a fixed point budget where it discriminates),
// but for a scattered edge-point cloud rather than an ordered boundary
// polyline, so it needs a spatial check instead of an arc-length walk. A
// uniform grid bucket keeps this close to linear instead of the naive
// O(n * kept) check -- matters here since candidate counts before
// subsampling can be in the tens of thousands for a large ROI.
std::vector<GradientModelPoint> subsampleGradientPoints(
    std::vector<GradientModelPoint> candidates,
    const std::vector<float>& magnitudes,
    double minSpacingPx, int maxCount)
{
    std::vector<size_t> order(candidates.size());
    for (size_t i = 0; i < order.size(); i++) order[i] = i;
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        return magnitudes[a] > magnitudes[b];
    });

    double cell = std::max(1.0, minSpacingPx);
    std::unordered_map<long long, std::vector<cv::Point2f>> grid;
    auto cellKey = [&](float x, float y) -> long long {
        long long gx = (long long)std::floor(x / cell);
        long long gy = (long long)std::floor(y / cell);
        return (gx * 73856093LL) ^ (gy * 19349663LL);
    };

    std::vector<GradientModelPoint> kept;
    kept.reserve(std::min((size_t)maxCount, candidates.size()));

    for (size_t idx : order)
    {
        if ((int)kept.size() >= maxCount)
            break;

        const auto& p = candidates[idx];
        long long gx = (long long)std::floor(p.pos.x / cell);
        long long gy = (long long)std::floor(p.pos.y / cell);

        bool tooClose = false;
        for (long long dx = -1; dx <= 1 && !tooClose; dx++)
        {
            for (long long dy = -1; dy <= 1 && !tooClose; dy++)
            {
                long long key = ((gx + dx) * 73856093LL) ^ ((gy + dy) * 19349663LL);
                auto it = grid.find(key);
                if (it == grid.end()) continue;
                for (const auto& q : it->second)
                {
                    double d2 = (q.x - p.pos.x) * (q.x - p.pos.x) + (q.y - p.pos.y) * (q.y - p.pos.y);
                    if (d2 < minSpacingPx * minSpacingPx) { tooClose = true; break; }
                }
            }
        }
        if (tooClose) continue;

        kept.push_back(p);
        grid[cellKey(p.pos.x, p.pos.y)].push_back(p.pos);
    }
    return kept;
}

} // namespace


void FixtureLocator::buildGradientModel()
{
    ref_gradient_points_.clear();
    ref_gradient_points_coarse_.clear();
    ref_gradient_rotationally_symmetric_ = false;

    if (ref_gray_crop_.empty())
        return;

    cv::Mat dx, dy;
    cv::Sobel(ref_gray_crop_, dx, CV_32F, 1, 0, 3);
    cv::Sobel(ref_gray_crop_, dy, CV_32F, 0, 1, 3);
    cv::Mat mag;
    cv::magnitude(dx, dy, mag);

    // AUTO magnitude threshold, no exposed knob (see Params comment on
    // gradient_use_fallback).
    //
    // REAL BUG FOUND from actual production images (dark elongated part,
    // real camera, real background): the original mean+0.5*stddev
    // approach silently assumed "above-noise-floor" pixels are a small
    // population easily separated from the bulk. On a real image that's
    // false -- a smooth lighting gradient across the background plus
    // sensor/JPEG noise means the overwhelming majority of pixels have
    // SOME nonzero gradient, so "the nonzero population" IS basically the
    // whole ROI, and mean+0.5*stddev over that population sits barely
    // above the noise floor. Confirmed directly: on a real ~1000x500 ROI
    // this kept 411874 candidates (~77% of the ROI) at a threshold of
    // ~29 -- almost the entire background was being treated as "edge",
    // drowning the genuine part-boundary signal in noise and tanking the
    // match score (measured fine_score ~0.14-0.24 on real frames, nowhere
    // near usable).
    //
    // Fixed with a PERCENTILE threshold instead: always keep roughly the
    // strongest ~4% of gradient magnitude in the ROI, regardless of how
    // the rest of the distribution looks. This is robust to a smooth/
    // noisy background dominating the pixel count, because it never asks
    // "what's typical", only "what's in the strong tail" -- which is
    // where a real edge actually lives.
    std::vector<float> magSample;
    magSample.reserve((size_t)mag.total());
    if (mag.isContinuous())
    {
        const float* p = mag.ptr<float>(0);
        magSample.assign(p, p + mag.total());
    }
    else
    {
        for (int y = 0; y < mag.rows; y++)
        {
            const float* row = mag.ptr<float>(y);
            magSample.insert(magSample.end(), row, row + mag.cols);
        }
    }
    double magThresh = 15.0;
    if (!magSample.empty())
    {
        size_t percentileIdx = (size_t)(magSample.size() * 0.96);
        percentileIdx = std::min(percentileIdx, magSample.size() - 1);
        std::nth_element(magSample.begin(), magSample.begin() + percentileIdx, magSample.end());
        magThresh = std::max(15.0, (double)magSample[percentileIdx]);
    }

    std::vector<GradientModelPoint> candidates;
    std::vector<float> candidateMag;
    candidates.reserve(4096);
    candidateMag.reserve(4096);


    for (int y = 0; y < mag.rows; y++)
    {
        const float* mRow = mag.ptr<float>(y);
        const float* dxRow = dx.ptr<float>(y);
        const float* dyRow = dy.ptr<float>(y);
        for (int x = 0; x < mag.cols; x++)
        {
            float m = mRow[x];
            if (m < (float)magThresh) continue;
            GradientModelPoint gp;
            // Position in BASE-IMAGE coordinates, centered on
            // ref_contour_center_ -- same shared pivot convention every
            // other method's cached data already uses, so downstream
            // transformRect()/transformRotatedRect() need no changes.
            gp.pos = cv::Point2f((float)(ref_roi_.x + x) - ref_contour_center_.x,
                                  (float)(ref_roi_.y + y) - ref_contour_center_.y);
            gp.dir = cv::Point2f(dxRow[x] / m, dyRow[x] / m);
            candidates.push_back(gp);
            candidateMag.push_back(m);
        }
    }

    if (candidates.empty())
        return;

    // REAL BUG FOUND against Rohit's actual part (dark elongated
    // bottle-shape, confirmed via the gradient_real_image_diag.cpp
    // diagnostic): even with the percentile threshold above, ranking
    // candidates by magnitude ALONE for the greedy subsample step means
    // the point budget gets dominated by the part's long, straight,
    // high-and-uniform-gradient sides -- and those sides are the same on
    // both ends of the shape, so they don't help tell neck from base. The
    // taper/shoulder region (the only genuinely distinguishing feature)
    // has similar or even LOWER raw gradient magnitude, so it was
    // consistently under-represented in both the fine and coarse point
    // sets -- confirmed directly: the real-image test locked onto a
    // confident-looking but WRONG 180deg-flipped angle at only 16%
    // score, the same failure class CONTOUR already hit and fixed via
    // contour_curvature_weight (see bottle_180deg_ambiguity_test.cpp).
    //
    // Fixed the same way, adapted for a scattered point cloud instead of
    // an ordered contour polyline: a local DIRECTION-DIVERSITY score
    // (how much the gradient direction varies in a small neighborhood --
    // near zero on a straight run where every nearby point points the
    // same way, higher near a curve/corner/taper where direction
    // genuinely changes) boosts the effective ranking of exactly the
    // points that break symmetry, without needing an ordered boundary at
    // all. No exposed knob -- consistent with "few parameters" -- the
    // boost strength is a fixed internal constant, same status as the
    // magnitude threshold and point spacing above.
    cv::Mat dirX(mag.size(), CV_32F, cv::Scalar(0.f));
    cv::Mat dirY(mag.size(), CV_32F, cv::Scalar(0.f));
    for (int y = 0; y < mag.rows; y++)
    {
        const float* mRow = mag.ptr<float>(y);
        const float* dxRow = dx.ptr<float>(y);
        const float* dyRow = dy.ptr<float>(y);
        float* oxRow = dirX.ptr<float>(y);
        float* oyRow = dirY.ptr<float>(y);
        for (int x = 0; x < mag.cols; x++)
        {
            float m = mRow[x];
            if (m >= 1.0f) { oxRow[x] = dxRow[x] / m; oyRow[x] = dyRow[x] / m; }
        }
    }
    int diversityKernel = std::max(3, (int)std::lround(std::min(mag.cols, mag.rows) / 60.0)) | 1; // odd
    cv::Mat dirXAvg, dirYAvg;
    cv::boxFilter(dirX, dirXAvg, CV_32F, cv::Size(diversityKernel, diversityKernel));
    cv::boxFilter(dirY, dirYAvg, CV_32F, cv::Size(diversityKernel, diversityKernel));

    std::vector<float> rankKey(candidates.size());
    for (size_t i = 0; i < candidates.size(); i++)
    {
        cv::Point2f posLocal(candidates[i].pos.x + ref_contour_center_.x - ref_roi_.x,
                              candidates[i].pos.y + ref_contour_center_.y - ref_roi_.y);
        int ix = std::min(mag.cols - 1, std::max(0, (int)std::lround(posLocal.x)));
        int iy = std::min(mag.rows - 1, std::max(0, (int)std::lround(posLocal.y)));
        float avgLen = std::sqrt(dirXAvg.at<float>(iy, ix) * dirXAvg.at<float>(iy, ix) +
                                  dirYAvg.at<float>(iy, ix) * dirYAvg.at<float>(iy, ix));
        float diversity = std::max(0.f, 1.0f - std::min(1.0f, avgLen));
        rankKey[i] = candidateMag[i] * (1.0f + 3.0f * diversity);
    }

    // AUTO point spacing, no exposed knob: scaled off the learn ROI's own
    // diagonal so a small part and a large part both end up with a
    // reasonable, comparable point BUDGET rather than a fixed pixel
    // spacing that would starve a small part or bloat a large one. Targets
    // roughly a few hundred fine points and well under a hundred coarse
    // points -- cheap on a Pi either way, this just avoids wasted work on
    // a large ROI and under-coverage on a small one.
    double diag = std::sqrt((double)ref_roi_.width * ref_roi_.width +
                             (double)ref_roi_.height * ref_roi_.height);
    double fineSpacing = std::max(2.0, diag / 70.0);
    double coarseSpacing = fineSpacing * 4.0;

    ref_gradient_points_ = subsampleGradientPoints(candidates, rankKey, fineSpacing, 500);
    ref_gradient_points_coarse_ = subsampleGradientPoints(candidates, rankKey, coarseSpacing, 90);

    cv::Point2f cMin(1e9f, 1e9f), cMax(-1e9f, -1e9f);
    for (const auto& p : ref_gradient_points_coarse_)
    {
        cMin.x = std::min(cMin.x, p.pos.x); cMin.y = std::min(cMin.y, p.pos.y);
        cMax.x = std::max(cMax.x, p.pos.x); cMax.y = std::max(cMax.y, p.pos.y);
    }

    std::cout << "[GRADIENT_MODEL_DEBUG] candidates=" << candidates.size()
              << " fine_points=" << ref_gradient_points_.size()
              << " coarse_points=" << ref_gradient_points_coarse_.size()
              << " mag_threshold=" << magThresh
              << " coarse_bbox=[" << cMin << "," << cMax << "]"
              << " roi_wh=(" << ref_roi_.width << "," << ref_roi_.height << ")" << std::endl;

    detectGradientRotationalSymmetry();
}


void FixtureLocator::detectGradientRotationalSymmetry()
{
    ref_gradient_rotationally_symmetric_ = false;
    if (ref_gradient_points_coarse_.size() < 6)
        return;

    // Same purpose as detectRotationalSymmetry() for CONTOUR (self-test the
    // reference against ITSELF under rotation), but direction-aware:
    // rotate the coarse point set by a candidate angle, and for each
    // rotated point find its nearest ORIGINAL point; it only counts toward
    // the competing score if it's both close in POSITION and well-aligned
    // in DIRECTION. A genuinely symmetric silhouette (hex head etc.)
    // reproduces both; a subtly-asymmetric one (the taper case) reproduces
    // position but not direction at the wrong-side angle, which is exactly
    // the extra separation this method is meant to provide over CONTOUR.
    const auto& pts = ref_gradient_points_coarse_;
    double matchRadius = std::max(2.0, std::sqrt((double)ref_roi_.width * ref_roi_.height) / 35.0);

    auto scoreAtAngle = [&](double angleDeg) -> double
    {
        double rad = angleDeg * CV_PI / 180.0;
        double c = std::cos(rad), s = std::sin(rad);
        double total = 0.0;
        for (const auto& p : pts)
        {
            cv::Point2f rp((float)(p.pos.x * c - p.pos.y * s), (float)(p.pos.x * s + p.pos.y * c));
            cv::Point2f rd((float)(p.dir.x * c - p.dir.y * s), (float)(p.dir.x * s + p.dir.y * c));

            double bestD2 = std::numeric_limits<double>::max();
            const GradientModelPoint* best = nullptr;
            for (const auto& q : pts)
            {
                double d2 = (q.pos.x - rp.x) * (q.pos.x - rp.x) + (q.pos.y - rp.y) * (q.pos.y - rp.y);
                if (d2 < bestD2) { bestD2 = d2; best = &q; }
            }
            if (best && bestD2 <= matchRadius * matchRadius)
                total += std::max(0.0, (double)(rd.x * best->dir.x + rd.y * best->dir.y));
        }
        return total / (double)pts.size();
    };

    double trueScore = scoreAtAngle(0.0);
    if (trueScore < 1e-6)
        return;

    double excludeDeg = params_.symmetry_detection_exclude_deg;
    double bestOutsideScore = -1.0, bestOutsideAngle = 0.0;
    for (int a = -180; a < 180; a += 5)
    {
        if (std::abs((double)a) < excludeDeg || std::abs((double)a - 360.0) < excludeDeg)
            continue;
        double s = scoreAtAngle((double)a);
        if (s > bestOutsideScore) { bestOutsideScore = s; bestOutsideAngle = a; }
    }

    if (bestOutsideScore >= params_.symmetry_detection_threshold * trueScore)
    {
        ref_gradient_rotationally_symmetric_ = true;
        std::cout << "[GRADIENT_SYMMETRY_DEBUG] Reference gradient model is rotationally "
                  << "ambiguous: true_score=" << trueScore
                  << " best_competing_angle=" << bestOutsideAngle
                  << " competing_score=" << bestOutsideScore
                  << " -- GRADIENT fallback disabled for this fixture." << std::endl;
    }
}


void FixtureLocator::detectRotationalSymmetry()
{
    ref_contour_rotationally_symmetric_ = false;
    if (ref_contour_pts_centered_.empty() || ref_orientation_crop_.empty())
        return;

    // Same boundary+distanceTransform recipe locateContour() uses for a
    // real candidate, just applied to the reference's OWN binary crop --
    // this tests "how well does the reference shape match itself at every
    // rotation", which is exactly the question that matters: if angles
    // far from 0 score nearly as well as 0 does, CONTOUR's real angle
    // search will be just as blind to the ambiguity on an actual test
    // frame.
    cv::Mat kernel = cv::getStructuringElement(cv::MORPH_RECT, cv::Size(3, 3));
    cv::Mat boundary;
    cv::morphologyEx(ref_orientation_crop_, boundary, cv::MORPH_GRADIENT, kernel);
    cv::Mat boundaryInv;
    cv::bitwise_not(boundary, boundaryInv);
    cv::Mat dt;
    cv::distanceTransform(boundaryInv, dt, cv::DIST_L2, 3);

    cv::Point2f localCenter(ref_contour_center_.x - ref_roi_.x, ref_contour_center_.y - ref_roi_.y);
    double maxDistPx = params_.contour_chamfer_max_dist_px;

    auto scoreAtAngle = [&](double angleDeg) -> double
    {
        double rad = angleDeg * CV_PI / 180.0;
        double c = std::cos(rad), s = std::sin(rad);
        double sumDist = 0.0;
        for (const auto& p : ref_contour_pts_centered_)
        {
            double rx = (p.x * c - p.y * s) + localCenter.x;
            double ry = (p.x * s + p.y * c) + localCenter.y;
            int ix = (int)std::lround(rx);
            int iy = (int)std::lround(ry);
            double d = (ix >= 0 && iy >= 0 && ix < dt.cols && iy < dt.rows)
                       ? std::min((double)dt.at<float>(iy, ix), maxDistPx) : maxDistPx;
            sumDist += d;
        }
        double avgDist = sumDist / (double)ref_contour_pts_centered_.size();
        return std::max(0.0, 1.0 - avgDist / maxDistPx);
    };

    double trueScore = scoreAtAngle(0.0);
    double excludeDeg = params_.symmetry_detection_exclude_deg;
    double bestOutsideScore = -1.0;
    double bestOutsideAngle = 0.0;

    for (int a = -180; a < 180; a += 3)
    {
        if (std::abs((double)a) < excludeDeg || std::abs((double)a - 360.0) < excludeDeg)
            continue; // inside the "this IS the true match" window, not a competing symmetry

        double s = scoreAtAngle((double)a);
        if (s > bestOutsideScore) { bestOutsideScore = s; bestOutsideAngle = a; }
    }

    // RELATIVE to the true-match score, not an absolute constant: a shape
    // with one small asymmetric feature riding on an otherwise-smooth/
    // round dominant mass (e.g. a ring with a small notch) naturally has
    // a BROAD, GRADUALLY-DECAYING peak around 0 -- most of the 800 sample
    // points sit on the smooth part and barely move as the angle drifts a
    // little, so nearby angles still score "elevated" even with zero true
    // symmetry. Confirmed directly: a notched ring's best competing angle
    // scored 0.93 against a true score of 1.0 -- clearly NOT the same
    // signature as genuine N-fold symmetry (a hexagon's competing angle
    // scored 0.9996, i.e. a near-EXACT repeat, not merely elevated).
    // Requiring the competing score to be almost as good as the true
    // match (not just above a fixed bar) is what actually separates
    // "a small feature's influence tapered off slowly" from "this really
    // is the same shape repeated."
    if (bestOutsideScore >= params_.symmetry_detection_threshold * trueScore)
    {
        ref_contour_rotationally_symmetric_ = true;
        std::cout << "[SYMMETRY_DEBUG] Reference contour is rotationally ambiguous: "
                  << "true_score=" << trueScore << " best_competing_angle=" << bestOutsideAngle
                  << " competing_score=" << bestOutsideScore
                  << " -- CONTOUR fallback disabled for this fixture (AKAZE only)."
                  << std::endl;
    }
    else
    {
        std::cout << "[SYMMETRY_DEBUG] Reference contour OK (not flagged): true_score=" << trueScore
                  << " best_competing_angle=" << bestOutsideAngle
                  << " competing_score=" << bestOutsideScore
                  << " ratio=" << (bestOutsideScore / trueScore)
                  << " (threshold=" << params_.symmetry_detection_threshold << ")"
                  << std::endl;
    }
}


void FixtureLocator::buildPatchVariants()
{
    cached_patch_variants_.clear();
    cached_patch_variants_pyramid_.clear();

    if (ref_gray_crop_.empty())
        return;

    // Same pivot-point logic as before (see PatchVariant::centerOffset's
    // comment) -- unchanged by the grayscale switch.
    cv::Point2f refCenterInCropLocal(ref_contour_center_.x - ref_roi_.x,
                                     ref_contour_center_.y - ref_roi_.y);

    // PERF FIX (real regression found via testing on real hardware, twice):
    // BORDER_REPLICATE alone made every variant's OUTPUT canvas the same
    // size as its (uncropped) input, unlike the old binary version's
    // crop-to-non-zero-content step -- that step can't be reused for
    // grayscale (no safe "this pixel means empty" sentinel), but leaving
    // variants uncropped meant every one of the ~55 fine-pass candidates
    // was a full-size warpAffine+matchTemplate instead of a tight one.
    // Confirmed directly: total PATCH time went from ~36-43s (binary,
    // uncropped-equivalent) to 89-124s (grayscale, actually uncropped) on
    // real hardware -- a real regression, not noise.
    //
    // Fix: a fixed, purely GEOMETRIC (not content-dependent) safe crop.
    // A square rotated by up to 45deg about its own center still fully
    // contains a centered square at 1/sqrt(2) (~70.7%) of its side length,
    // for ANY rotation angle -- this is an exact bound, not a heuristic,
    // so it's guaranteed to never touch the replicated-border region
    // regardless of which angle is being rendered. Output directly into
    // this smaller canvas (safeSize) instead of warping into the full
    // input size and cropping after -- same total transform, ~50% smaller
    // template area (0.707^2), no correctness fragility reintroduced.
    const double kSafeCropFraction = 1.0 / std::sqrt(2.0);

    for (double sc = params_.patch_scale_min; sc <= params_.patch_scale_max + 1e-6; sc += params_.patch_coarse_scale_step)
    {
        cv::Mat scaled;
        cv::resize(ref_gray_crop_, scaled, cv::Size(), sc, sc, cv::INTER_LINEAR);
        if (scaled.cols < 5 || scaled.rows < 5)
            continue;

        cv::Point2f scaledCenterPt(refCenterInCropLocal.x * sc, refCenterInCropLocal.y * sc);

        cv::Size safeSize(std::max(5, (int)std::round(scaled.cols * kSafeCropFraction)),
                          std::max(5, (int)std::round(scaled.rows * kSafeCropFraction)));

        double angleRange = std::max(1.0, std::min(180.0, params_.patch_angle_search_range_deg));
        for (int angle = -(int)std::round(angleRange); angle <= (int)std::round(angleRange); angle += std::max(1, params_.patch_coarse_angle_step))
        {
            cv::Point2f pivot(scaled.cols / 2.0f, scaled.rows / 2.0f);
            cv::Mat M = cv::getRotationMatrix2D(pivot, (double)angle, 1.0);
            // Shift so `pivot` (fixed under its own rotation) lands at the
            // CENTER of the smaller safeSize output instead of at its own
            // original coordinate -- turns this into a direct "rotate and
            // crop to the safe inscribed rectangle" in one warpAffine call.
            M.at<double>(0, 2) += (safeSize.width / 2.0 - pivot.x);
            M.at<double>(1, 2) += (safeSize.height / 2.0 - pivot.y);

            cv::Mat rotated;
            // BORDER_REPLICATE (not BORDER_CONSTANT(0)): still needed for
            // the handful of pixels genuinely at the true image boundary
            // (not the rotation corners anymore, since those are now
            // excluded by construction) -- real content, not an artificial
            // "empty" sentinel like a grayscale 0 would be.
            cv::warpAffine(scaled, rotated, M, safeSize, cv::INTER_LINEAR, cv::BORDER_REPLICATE);

            cv::Point2f rotatedCenterPt;
            rotatedCenterPt.x = (float)(M.at<double>(0, 0) * scaledCenterPt.x + M.at<double>(0, 1) * scaledCenterPt.y + M.at<double>(0, 2));
            rotatedCenterPt.y = (float)(M.at<double>(1, 0) * scaledCenterPt.x + M.at<double>(1, 1) * scaledCenterPt.y + M.at<double>(1, 2));

            PatchVariant v;
            v.patch = rotated;
            v.angle = (double)angle;
            v.scale = sc;
            v.centerOffset = rotatedCenterPt; // already relative to safeSize's own (0,0) -- same M used for both
            cached_patch_variants_.push_back(v);
        }
    }

    // Pyramid-scale copies for the rough pass -- see Params comment on
    // patch_use_pyramid. Resizing the already-built full-res variant (not
    // re-deriving from ref_gray_crop_) keeps this a single extra
    // cv::resize() per variant, and centerOffset scales linearly with a
    // uniform resize so no re-tracking through rotation is needed here.
    if (params_.patch_use_pyramid)
    {
        double pyrScale = params_.patch_pyramid_scale;
        if (pyrScale <= 0.05 || pyrScale > 1.0)
            pyrScale = 0.5;

        cached_patch_variants_pyramid_.reserve(cached_patch_variants_.size());
        for (const auto& full : cached_patch_variants_)
        {
            PatchVariant v;
            v.angle = full.angle;
            v.scale = full.scale;
            v.centerOffset = cv::Point2f(full.centerOffset.x * (float)pyrScale, full.centerOffset.y * (float)pyrScale);
            if (!full.patch.empty())
                cv::resize(full.patch, v.patch, cv::Size(), pyrScale, pyrScale, cv::INTER_LINEAR);
            if (v.patch.cols >= 4 && v.patch.rows >= 4)
                cached_patch_variants_pyramid_.push_back(v);
        }
    }
}


bool FixtureLocator::learn(const cv::Mat& baseImage, const cv::Rect& roi)
{
    learned_ = false;
    akaze_keypoints_.clear();
    akaze_descriptors_ = cv::Mat();
    ref_contour_.clear();
    ref_contour_area_ = 0.0;
    ref_orientation_crop_ = cv::Mat();
    ref_contour_pts_centered_.clear();
    ref_gradient_points_.clear();
    ref_gradient_points_coarse_.clear();
    ref_gradient_rotationally_symmetric_ = false;

    if (baseImage.empty() || roi.width <= 0 || roi.height <= 0)
        return false;

    cv::Rect imgRt(0, 0, baseImage.cols, baseImage.rows);
    cv::Rect r = roi & imgRt;
    if (r.width <= 0 || r.height <= 0)
        return false;

    ref_roi_ = r;

    cv::Mat gray = toGray(baseImage);
    cv::Mat roiGray = gray(r);

    // ---- AKAZE learn ----
    {
        cv::Ptr<cv::AKAZE> akaze = cv::AKAZE::create();
        akaze->setThreshold(params_.akaze_threshold);
        akaze->setNOctaves(params_.akaze_octaves);
        akaze->setNOctaveLayers(params_.akaze_octave_layers);

        double s = (params_.akaze_detect_scale > 0.0 && params_.akaze_detect_scale < 1.0)
                       ? params_.akaze_detect_scale : 1.0;
        cv::Mat detectSrc = roiGray;
        cv::Mat roiGraySmall;
        if (s < 1.0)
        {
            cv::resize(roiGray, roiGraySmall, cv::Size(), s, s, cv::INTER_AREA);
            detectSrc = roiGraySmall;
        }

        std::vector<cv::KeyPoint> kps;
        cv::Mat desc;
        akaze->detectAndCompute(detectSrc, cv::noArray(), kps, desc);

        // Store in BASE-IMAGE coordinates: undo the detect-time downscale
        // first (divide by s), THEN offset by the ROI -- so downstream
        // code (matching, RANSAC, save/load) sees full-resolution
        // base-image coordinates exactly as before, regardless of
        // akaze_detect_scale.
        akaze_keypoints_.reserve(kps.size());
        for (auto kp : kps)
        {
            kp.pt.x = (float)(kp.pt.x / s) + (float)r.x;
            kp.pt.y = (float)(kp.pt.y / s) + (float)r.y;
            akaze_keypoints_.push_back(kp);
        }
        akaze_descriptors_ = desc;
    }

    // ---- Contour learn ----
    {
        cv::Mat bin;
        thresholdWithOverride(roiGray, bin, params_.contour_threshold_val);

        cv::Mat kernel = cv::getStructuringElement(cv::MORPH_RECT, cv::Size(params_.contour_morph_close_kernel_size, params_.contour_morph_close_kernel_size));
        cv::morphologyEx(bin, bin, cv::MORPH_CLOSE, kernel, cv::Point(-1, -1), 1);

        std::vector<std::vector<cv::Point>> contours;
        cv::findContours(bin.clone(), contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);

        double bestArea = -1.0;
        std::vector<cv::Point> best;
        for (auto& c : contours)
        {
            double a = std::abs(cv::contourArea(c));
            if (a > bestArea) { bestArea = a; best = c; }
        }

        if (!best.empty() && bestArea > 0.0)
        {
            std::vector<cv::Point> shifted;
            shifted.reserve(best.size());
            for (auto& p : best)
                shifted.push_back(cv::Point(p.x + r.x, p.y + r.y));
            ref_contour_ = shifted;
            ref_contour_area_ = bestArea;

            cv::Moments m = cv::moments(best);
            double m00 = std::max(m.m00, 1e-6);
            ref_contour_center_ = cv::Point2f((float)(r.x + m.m10 / m00),
                                              (float)(r.y + m.m01 / m00));

            ref_orientation_crop_ = bin.clone();
            rebuildChamferPoints();
            detectRotationalSymmetry();
        }
        else
        {
            // No valid contour -- CONTOUR/the chamfer angle search stay
            // unavailable for this fixture (ref_contour_/ref_orientation_crop_
            // are left empty, same as before this change), but PATCH must
            // NOT be gated on this succeeding: a genuinely low-contrast
            // part is exactly the case where Otsu-based contour finding
            // can fail here too, and PATCH exists specifically to work
            // without depending on that. Fall back to the ROI's own
            // geometric center as the pivot point in that case.
            ref_contour_center_ = cv::Point2f((float)(r.x + roiGray.cols / 2.0),
                                              (float)(r.y + roiGray.rows / 2.0));
        }

        // PATCH's grayscale reference: built UNCONDITIONALLY (see comment
        // above) -- CLAHE-contrast-enhanced, never Otsu-thresholded, so it
        // has real correlatable content even when the contour path above
        // couldn't find (or found a poor) silhouette.
        cv::Ptr<cv::CLAHE> clahe = cv::createCLAHE(params_.patch_clahe_clip_limit,
                                                    cv::Size(std::max(1, params_.patch_clahe_tile_size),
                                                             std::max(1, params_.patch_clahe_tile_size)));
        clahe->apply(roiGray, ref_gray_crop_);

        buildPatchVariants();

        // GRADIENT: built from ref_gray_crop_ just above (unconditionally,
        // same reasoning as PATCH -- a low-contrast part that broke
        // findContours() above is exactly the case this method exists
        // for). Zero shared state with the AKAZE/CONTOUR/PATCH blocks
        // above -- same isolation discipline as every prior addition.
        buildGradientModel();
    }

    learned_ = (!akaze_descriptors_.empty() && akaze_keypoints_.size() >= 4) ||
               (!ref_contour_.empty()) ||
               (!cached_patch_variants_.empty()) ||
               (!ref_gradient_points_.empty());

    return learned_;
}


FixtureTransform FixtureLocator::locateAkaze(const cv::Mat& testGray, const cv::Rect& searchRoi, double scaleOverride) const
{
    FixtureTransform result;
    result.method_used = "AKAZE";

    // REAL PERF ISSUE FOUND from production logs: with exactly 4 reference
    // keypoints and akaze_min_inliers at its default of 8, AKAZE can
    // MATHEMATICALLY NEVER succeed for this fixture (can't get 8 inliers
    // from a pool of 4 keypoints) -- yet the old guard here only skipped
    // below 4 keypoints, so it still ran a full detect+match (measured at
    // 560-664ms in production) before failing anyway, on every call where
    // adaptive method memory hadn't yet locked onto a different method.
    // Skip immediately whenever the reference genuinely can't reach the
    // configured inlier bar, rather than paying full cost to fail.
    if (akaze_descriptors_.empty() || (int)akaze_keypoints_.size() < std::max(4, params_.akaze_min_inliers))
        return result;

    auto tStart = std::chrono::high_resolution_clock::now();

    cv::Mat searchRegion = testGray(searchRoi);

    cv::Ptr<cv::AKAZE> akaze = cv::AKAZE::create();
    akaze->setThreshold(params_.akaze_threshold);
    akaze->setNOctaves(params_.akaze_octaves);
    akaze->setNOctaveLayers(params_.akaze_octave_layers);

    // scaleOverride lets locateCoarseToFine() request a much more
    // aggressive (pass 1) or the normal (pass 2) downscale on the same
    // code path, instead of duplicating the detect/match logic.
    double configuredScale = (params_.akaze_detect_scale > 0.0 && params_.akaze_detect_scale < 1.0)
                                  ? params_.akaze_detect_scale : 1.0;
    double s = (scaleOverride > 0.0 && scaleOverride < 1.0) ? scaleOverride : configuredScale;
    cv::Mat detectSrc = searchRegion;
    cv::Mat searchRegionSmall;
    if (s < 1.0)
    {
        cv::resize(searchRegion, searchRegionSmall, cv::Size(), s, s, cv::INTER_AREA);
        detectSrc = searchRegionSmall;
    }

    std::vector<cv::KeyPoint> kps;
    cv::Mat desc;
    akaze->detectAndCompute(detectSrc, cv::noArray(), kps, desc);

    auto tDetect = std::chrono::high_resolution_clock::now();

    if (desc.empty())
        return result;

    cv::BFMatcher matcher(cv::NORM_HAMMING);
    std::vector<std::vector<cv::DMatch>> knn;
    matcher.knnMatch(akaze_descriptors_, desc, knn, 2);

    auto tMatch = std::chrono::high_resolution_clock::now();

    // PERF DEBUG: this is the per-frame hot path (runs on every test image,
    // for every tool, since every tool consumes the same FixtureTransform).
    // Prints unconditionally, same convention as [CIRCLE_PA_DEBUG] elsewhere
    // in this codebase -- cheap enough to leave on, and this is exactly the
    // breakdown needed to see whether detect (pyramid+descriptor build,
    // scales with search-region pixel area and keypoint count) or match
    // (scales with ref keypoints x candidate keypoints) dominates on the
    // Pi. Remove/quiet once the target is comfortably hit if the console
    // spam isn't wanted.
    std::cout << "[FIXTURE_TIMING_DEBUG] searchRegion=" << searchRegion.cols << "x" << searchRegion.rows
              << " (detected @ " << detectSrc.cols << "x" << detectSrc.rows << ", scale=" << s << ")"
              << " refKps=" << akaze_keypoints_.size() << " testKps=" << kps.size()
              << " | detect=" << std::chrono::duration_cast<std::chrono::milliseconds>(tDetect - tStart).count() << "ms"
              << " match=" << std::chrono::duration_cast<std::chrono::milliseconds>(tMatch - tDetect).count() << "ms"
              << std::endl;

    std::vector<cv::Point2f> src, dst;
    for (auto& pair_ : knn)
    {
        if (pair_.size() < 2)
            continue;
        if (pair_[0].distance < params_.akaze_ratio_test * pair_[1].distance)
        {
            src.push_back(akaze_keypoints_[pair_[0].queryIdx].pt); // base-image coords

            cv::Point2f dstPt = kps[pair_[0].trainIdx].pt;
            dstPt.x = (float)(dstPt.x / s) + (float)searchRoi.x;
            dstPt.y = (float)(dstPt.y / s) + (float)searchRoi.y;
            dst.push_back(dstPt); // test-image coords
        }
    }

    if (src.size() < 6)
        return result;

    std::vector<uchar> inlierMask;
    cv::Mat A = cv::estimateAffinePartial2D(src, dst, inlierMask, cv::RANSAC, 3.0);
    if (A.empty())
        return result;

    int inliers = cv::countNonZero(inlierMask);
    double inlierRatio = inliers / (double)src.size();

    if (inliers < params_.akaze_min_inliers || inlierRatio < params_.akaze_min_inlier_ratio)
        return result;

    double scale = std::sqrt(A.at<double>(0, 0) * A.at<double>(0, 0) +
                             A.at<double>(1, 0) * A.at<double>(1, 0));

    if (scale < params_.min_scale || scale > params_.max_scale)
        return result;

    double angleDeg = std::atan2(A.at<double>(1, 0), A.at<double>(0, 0)) * 180.0 / CV_PI;

    result.found = true;
    result.angle_deg = angleDeg;
    result.scale = scale;
    result.confidence = inlierRatio * 100.0;
    result.matrix = A; // src (base coords) -> dst (test coords), directly usable

    return result;
}


FixtureTransform FixtureLocator::locateContour(const cv::Mat& testGray, const cv::Rect& searchRoi) const
{
    // REAL REGRESSION FOUND from production data (twice, in fact): the
    // fast-path findContours() localization (Session 22) can still land
    // on the wrong region in ways neither the area-ratio pre-filter nor
    // the matchShapes-cost safety net inside locateContourCore() catches
    // -- confirmed directly: a merged/wrong blob scored matchShapes cost
    // under the 1.0 safety threshold (so THAT net didn't fire), yet the
    // REAL final signal (combinedScore, which blends in the actual
    // chamfer angle-search result against genuine edge pixels) correctly
    // came out below contour_min_match_score and returned not-found --
    // just with no fallback, so a real match was missed entirely instead
    // of merely being slower.
    //
    // Fixed at the right level instead of tuning more heuristics that can
    // individually be fooled: the FINAL result itself (found and above
    // threshold, or not) is the only thing that's ever fully trustworthy.
    // Try the fast path; if it comes back not-found, ALWAYS retry with
    // the fast path disabled (the original, proven-safe full-resolution
    // approach) before giving up. Costs the full-resolution time only on
    // frames that were already failing outright, never on frames the
    // fast path already handles correctly.
    FixtureTransform result = locateContourCore(testGray, searchRoi, true);
    if (!result.found)
    {
        FixtureTransform retryResult = locateContourCore(testGray, searchRoi, false);
        if (retryResult.found)
            return retryResult;
    }
    return result;
}

FixtureTransform FixtureLocator::locateContourCore(const cv::Mat& testGray, const cv::Rect& searchRoi, bool allowFastPath) const
{
    FixtureTransform result;
    result.method_used = "CONTOUR";

    if (ref_contour_.empty() || ref_orientation_crop_.empty())
        return result;

    // ROTATIONAL SYMMETRY GUARD: refuse to run at all for a fixture whose
    // reference shape was found (at learn() time, via
    // detectRotationalSymmetry()) to be ambiguous under rotation -- e.g. a
    // hex head, where CONTOUR's angle search can lock onto a rotation
    // that's a multiple of 60deg off the true one and still score nearly
    // perfectly, since the silhouette genuinely does look almost
    // identical at that angle. Returning not-found here is deliberately
    // safer than returning a confident wrong answer; AKAZE (which uses
    // actual surface texture, not just the silhouette) is the correct
    // tool for these parts and is unaffected by this guard.
    if (ref_contour_rotationally_symmetric_ && !params_.contour_allow_symmetric)
        return result;

    cv::Mat searchRegion = testGray(searchRoi);

    // REAL NEXT QUESTION FOUND from production data: after the two-level
    // angle-search fix, CONTOUR_ANGLE_SEARCH_TIMING_DEBUG averages ~150ms,
    // but fixtureLocate averages ~300ms -- there's another ~150ms/frame
    // being spent in this function that was never individually measured.
    // Instrumenting each stage instead of guessing which one to optimize
    // next, same discipline as everywhere else in this project.
    auto tStageStart = std::chrono::high_resolution_clock::now();

    // REAL NEXT STEP: threshold+morphClose were the only two stages still
    // running on the FULL searchRegion unconditionally, even after
    // findContours, the distance-transform build, and the chamfer search
    // itself all got the "cheap coarse localization first, full-res only
    // on a small crop" treatment. Same principle applied here, kept as
    // SAFE as possible: `bin` remains a FULL searchRegion-sized Mat with
    // the exact same coordinate system as before (zero changes needed
    // anywhere downstream, including the dtRegion crop much later in this
    // function) -- it's just mostly zeros outside a generously-padded
    // region around the object, computed CHEAPLY via a coarse localization
    // pass first. This is deliberately more conservative than it could be
    // (a smaller `bin` Mat, adjusting every downstream coordinate, would
    // save a little more) specifically to avoid repeating the Session
    // 22-23 mistake -- correctness risk from coordinate bugs matters more
    // here than a few extra saved milliseconds.
    auto tBinZeroStart = std::chrono::high_resolution_clock::now();
    cv::Mat bin = cv::Mat::zeros(searchRegion.size(), CV_8UC1);
    auto tBinZeroEnd = std::chrono::high_resolution_clock::now();
    bool thresholdFastPath = false;
    long long tDownsampleMs = 0, tCoarseThreshMorphMs = 0, tCoarseFindContoursMs = 0,
              tCandidateFilterMs = 0, tFineThreshMorphMs = 0, tCopyMs = 0;
    {
        auto tSub0 = std::chrono::high_resolution_clock::now();
        double locScale = std::min(1.0, 150.0 / (double)std::max(searchRegion.cols, searchRegion.rows));
        if (locScale < 0.95)
        {
            cv::Mat grayCoarse;
            // Switched from INTER_AREA to INTER_LINEAR: sandbox showed
            // this resize as the dominant cost even there, and real
            // hardware showed thresholdPlusMorph at 71-77ms overall --
            // hugely disproportionate versus sandbox's ~6-7ms total for
            // this whole block. INTER_AREA (proper box-filtered averaging)
            // is meaningfully more compute per output pixel than
            // INTER_LINEAR, and this is only a COARSE localization pass
            // (roughly where's the object, not fine per-pixel accuracy --
            // already proven safe down to 70px target in Session 25's
            // sweep) -- doesn't need INTER_AREA's extra quality. Re-
            // validated below, not assumed safe.
            cv::resize(searchRegion, grayCoarse, cv::Size(), locScale, locScale, cv::INTER_LINEAR);
            auto tSub1 = std::chrono::high_resolution_clock::now();
            tDownsampleMs = std::chrono::duration_cast<std::chrono::milliseconds>(tSub1 - tSub0).count();

            cv::Mat binCoarseLoc;
            thresholdWithOverride(grayCoarse, binCoarseLoc, params_.contour_threshold_val);
            cv::Mat locKernel = cv::getStructuringElement(cv::MORPH_RECT, cv::Size(params_.contour_morph_close_kernel_size, params_.contour_morph_close_kernel_size));
            cv::morphologyEx(binCoarseLoc, binCoarseLoc, cv::MORPH_CLOSE, locKernel, cv::Point(-1, -1), 1);
            auto tSub2 = std::chrono::high_resolution_clock::now();
            tCoarseThreshMorphMs = std::chrono::duration_cast<std::chrono::milliseconds>(tSub2 - tSub1).count();

            std::vector<std::vector<cv::Point>> locContours;
            cv::findContours(binCoarseLoc.clone(), locContours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
            auto tSub3 = std::chrono::high_resolution_clock::now();
            tCoarseFindContoursMs = std::chrono::duration_cast<std::chrono::milliseconds>(tSub3 - tSub2).count();

            double locMinAreaRatio = params_.min_scale * params_.min_scale;
            double locMaxAreaRatio = params_.max_scale * params_.max_scale;
            double bestLocCost = std::numeric_limits<double>::max();
            cv::Rect locBestBboxFull;
            for (auto& c : locContours)
            {
                double coarseArea = std::abs(cv::contourArea(c));
                double estFullArea = coarseArea / (locScale * locScale);
                double areaRatio = estFullArea / std::max(ref_contour_area_, 1.0);
                if (areaRatio < locMinAreaRatio || areaRatio > locMaxAreaRatio)
                    continue;
                double matchVal = cv::matchShapes(ref_contour_, c, cv::CONTOURS_MATCH_I1, 0.0);
                if (matchVal < bestLocCost)
                {
                    bestLocCost = matchVal;
                    cv::Rect bboxCoarse = cv::boundingRect(c);
                    locBestBboxFull = cv::Rect((int)(bboxCoarse.x / locScale), (int)(bboxCoarse.y / locScale),
                                                (int)(bboxCoarse.width / locScale), (int)(bboxCoarse.height / locScale));
                }
            }
            auto tSub4 = std::chrono::high_resolution_clock::now();
            tCandidateFilterMs = std::chrono::duration_cast<std::chrono::milliseconds>(tSub4 - tSub3).count();

            if (locBestBboxFull.width > 0 && locBestBboxFull.height > 0)
            {
                // Generous padding: comfortably covers both findContours'
                // own fine-pass crop below AND the later dtRegion crop
                // (capped at 300px there) -- being generous here only
                // costs a little speed, never correctness.
                int pad = std::max(350, (int)(std::max(locBestBboxFull.width, locBestBboxFull.height) * 0.2));
                cv::Rect thresholdRegion(locBestBboxFull.x - pad, locBestBboxFull.y - pad,
                                         locBestBboxFull.width + 2 * pad, locBestBboxFull.height + 2 * pad);
                thresholdRegion &= cv::Rect(0, 0, searchRegion.cols, searchRegion.rows);

                if (thresholdRegion.width > 0 && thresholdRegion.height > 0)
                {
                    cv::Mat binPatch;
                    thresholdWithOverride(searchRegion(thresholdRegion), binPatch, params_.contour_threshold_val);
                    cv::Mat patchKernel = cv::getStructuringElement(cv::MORPH_RECT, cv::Size(params_.contour_morph_close_kernel_size, params_.contour_morph_close_kernel_size));
                    cv::morphologyEx(binPatch, binPatch, cv::MORPH_CLOSE, patchKernel, cv::Point(-1, -1), 1);
                    auto tSub5 = std::chrono::high_resolution_clock::now();
                    tFineThreshMorphMs = std::chrono::duration_cast<std::chrono::milliseconds>(tSub5 - tSub4).count();

                    binPatch.copyTo(bin(thresholdRegion));
                    auto tSub6 = std::chrono::high_resolution_clock::now();
                    tCopyMs = std::chrono::duration_cast<std::chrono::milliseconds>(tSub6 - tSub5).count();
                    thresholdFastPath = true;
                }
            }
        }
    }

    if (getenv("CONTOUR_STAGE_TIMING_DEBUG"))
        std::cout << "[THRESHOLD_FASTPATH_SUBSTAGE_DEBUG] binZeroAlloc="
                  << std::chrono::duration_cast<std::chrono::milliseconds>(tBinZeroEnd - tBinZeroStart).count()
                  << "ms downsample=" << tDownsampleMs << "ms coarseThreshMorph=" << tCoarseThreshMorphMs
                  << "ms coarseFindContours=" << tCoarseFindContoursMs << "ms candidateFilter=" << tCandidateFilterMs
                  << "ms fineThreshMorph=" << tFineThreshMorphMs << "ms copyToFullBin=" << tCopyMs << "ms" << std::endl;

    if (!thresholdFastPath)
    {
        thresholdWithOverride(searchRegion, bin, params_.contour_threshold_val);
        cv::Mat kernel = cv::getStructuringElement(cv::MORPH_RECT, cv::Size(params_.contour_morph_close_kernel_size, params_.contour_morph_close_kernel_size));
        cv::morphologyEx(bin, bin, cv::MORPH_CLOSE, kernel, cv::Point(-1, -1), 1);
    }
    auto tAfterThreshold = std::chrono::high_resolution_clock::now();
    auto tAfterMorph = tAfterThreshold; // both stages folded into one timed block above now

    // REAL PERF ISSUE FOUND from production data: findContours() on the
    // full searchRegion was the single largest cost in this whole
    // function (32ms average, 42% of fixtureLocate) -- bigger than the
    // chamfer angle search itself. Root cause: it was scanning the ENTIRE
    // search region (still large even after Search Margin % tightening),
    // most of which is background, to find ONE object. Same coarse-to-
    // fine principle already proven for the distance-transform build:
    // localize the object CHEAPLY on a downsampled copy of the already-
    // binary `bin` first (findContours on a small image is fast, and `bin`
    // is already thresholded so no re-thresholding needed), then run the
    // real, precise findContours() only on a small crop around that
    // location -- not the whole region. `bin` ITSELF is left untouched at
    // full resolution throughout, since the later distance-transform step
    // still needs to crop from it.
    //
    // Correctness safety: if the coarse pass finds nothing usable (e.g. a
    // very small object where downsampling destroys the signal), falls
    // back to the original full-region findContours() rather than
    // failing -- only loses the speedup on that rare frame, not
    // correctness. Re-validated below via the same self-match +
    // full-rotation-sweep tests already proven for every other timing
    // change in this project, not assumed safe.
    std::vector<std::vector<cv::Point>> contours;
    double minAreaRatio = params_.min_scale * params_.min_scale;
    double maxAreaRatio = params_.max_scale * params_.max_scale;
    bool usedFastPath = false;

    {
        double coarseLocScale = std::min(1.0, 150.0 / (double)std::max(bin.cols, bin.rows));
        if (allowFastPath && coarseLocScale < 0.95) // only worth it if the region is actually large
        {
            cv::Mat binCoarse;
            cv::resize(bin, binCoarse, cv::Size(), coarseLocScale, coarseLocScale, cv::INTER_NEAREST);
            std::vector<std::vector<cv::Point>> coarseContours;
            cv::findContours(binCoarse.clone(), coarseContours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);

            // REAL REGRESSION FOUND from production data: using matchShapes
            // here compares a DOWNSAMPLED candidate contour (fine boundary
            // detail smoothed away at ~900px) against the FULL-RESOLUTION
            // reference contour (every thread tooth / fine detail intact).
            // For a part with fine, repetitive boundary detail (e.g. screw
            // threads), that resolution mismatch made the TRUE candidate
            // score badly at coarse resolution, so localization picked the
            // wrong blob entirely -- confirmed directly: dtRegion came out
            // 1414x1879 (taller than wide) against a learned ROI of
            // 1894x760 (wider than tall), and CONTOUR scores collapsed to
            // 0.11-0.16 (garbage) instead of the normal 0.6-0.95 range.
            // Fixed by NOT shape-matching at coarse resolution at all --
            // area proximity only, picking whichever candidate's size is
            // CLOSEST to the expected reference area. Precise shape
            // verification is deferred entirely to the fine, full-
            // resolution pass below, where matchShapes against the
            // full-res reference is valid and already proven correct.
            double bestAreaDiff = std::numeric_limits<double>::max();
            cv::Rect coarseBestBboxFull;
            for (auto& c : coarseContours)
            {
                double coarseArea = std::abs(cv::contourArea(c));
                double estFullArea = coarseArea / (coarseLocScale * coarseLocScale);
                double areaRatio = estFullArea / std::max(ref_contour_area_, 1.0);
                if (areaRatio < minAreaRatio || areaRatio > maxAreaRatio)
                    continue;
                double areaDiff = std::abs(areaRatio - 1.0);
                if (areaDiff < bestAreaDiff)
                {
                    bestAreaDiff = areaDiff;
                    cv::Rect bboxCoarse = cv::boundingRect(c);
                    coarseBestBboxFull = cv::Rect((int)(bboxCoarse.x / coarseLocScale), (int)(bboxCoarse.y / coarseLocScale),
                                                   (int)(bboxCoarse.width / coarseLocScale), (int)(bboxCoarse.height / coarseLocScale));
                }
            }

            if (coarseBestBboxFull.width > 0 && coarseBestBboxFull.height > 0)
            {
                int padX = (int)(coarseBestBboxFull.width * 0.15) + 20;
                int padY = (int)(coarseBestBboxFull.height * 0.15) + 20;
                cv::Rect fineRegion(coarseBestBboxFull.x - padX, coarseBestBboxFull.y - padY,
                                    coarseBestBboxFull.width + 2 * padX, coarseBestBboxFull.height + 2 * padY);
                fineRegion &= cv::Rect(0, 0, bin.cols, bin.rows);

                if (fineRegion.width > 0 && fineRegion.height > 0)
                {
                    std::vector<std::vector<cv::Point>> fineContours;
                    cv::findContours(bin(fineRegion).clone(), fineContours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
                    for (auto& c : fineContours)
                        for (auto& pt : c)
                            pt += fineRegion.tl();
                    contours = std::move(fineContours);
                    usedFastPath = true;
                }
            }
        }
    }

    if (!usedFastPath)
        cv::findContours(bin.clone(), contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
    auto tAfterFindContours = std::chrono::high_resolution_clock::now();

    double bestCost = std::numeric_limits<double>::max();
    std::vector<cv::Point> best;
    double bestArea = -1.0;

    // TEMP DEBUG -- root-causing the real all-frames-fail bug against
    // Rohit's actual saved fixture + real images.
    if (getenv("CONTOUR_CANDIDATE_DEBUG"))
    {
        std::cout << "[CONTOUR_CANDIDATE_DEBUG] ref_contour_area_=" << ref_contour_area_
                  << " contours_found=" << contours.size()
                  << " minAreaRatio=" << minAreaRatio << " maxAreaRatio=" << maxAreaRatio << std::endl;
        int shown = 0;
        for (auto& c : contours)
        {
            double a = std::abs(cv::contourArea(c));
            if (a < 1000) continue;
            std::cout << "  area=" << a << " ratio=" << (a / std::max(ref_contour_area_, 1.0)) << std::endl;
            if (++shown > 10) { std::cout << "  ...\n"; break; }
        }
    }

    for (auto& c : contours)
    {
        double a = std::abs(cv::contourArea(c));
        double areaRatio = a / std::max(ref_contour_area_, 1.0);
        if (areaRatio < minAreaRatio || areaRatio > maxAreaRatio)
            continue;

        double matchVal = cv::matchShapes(ref_contour_, c, cv::CONTOURS_MATCH_I1, 0.0);
        double cost = matchVal; // lower is better; shape match dominates candidate selection

        if (cost < bestCost)
        {
            bestCost = cost;
            best = c;
            bestArea = a;
        }
    }

    // SAFETY NET, found necessary from the same production regression as
    // the area-only fix above: the fast path can still land its crop on
    // the wrong region for edge cases the area-ratio pre-filter doesn't
    // catch (e.g. background noise that happens to be a similar total
    // size). A truly correct match should score well here -- matchShapes
    // I1 near 0 for a close match, well under 1.0 for anything reasonable
    // -- so a fast-path result with no candidate at all, or only a poor
    // one, is treated as "localization likely failed" and retried against
    // the full region using the ORIGINAL, always-correct approach rather
    // than accepting a bad answer.
    if (usedFastPath && (best.empty() || bestCost > 1.0))
    {
        std::vector<std::vector<cv::Point>> fullContours;
        cv::findContours(bin.clone(), fullContours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
        double retryBestCost = std::numeric_limits<double>::max();
        std::vector<cv::Point> retryBest;
        double retryBestArea = -1.0;
        for (auto& c : fullContours)
        {
            double a = std::abs(cv::contourArea(c));
            double areaRatio = a / std::max(ref_contour_area_, 1.0);
            if (areaRatio < minAreaRatio || areaRatio > maxAreaRatio)
                continue;
            double matchVal = cv::matchShapes(ref_contour_, c, cv::CONTOURS_MATCH_I1, 0.0);
            if (matchVal < retryBestCost)
            {
                retryBestCost = matchVal;
                retryBest = c;
                retryBestArea = a;
            }
        }
        if (!retryBest.empty() && retryBestCost < bestCost)
        {
            contours = std::move(fullContours);
            best = retryBest;
            bestCost = retryBestCost;
            bestArea = retryBestArea;
            usedFastPath = false; // report accurately -- this frame paid the full cost
        }
    }

    if (best.empty())
        return result;
    auto tAfterCandidateLoop = std::chrono::high_resolution_clock::now();

    if (getenv("CONTOUR_STAGE_TIMING_DEBUG"))
    {
        auto ms = [](auto a, auto b) { return std::chrono::duration_cast<std::chrono::milliseconds>(b - a).count(); };
        std::cout << "[CONTOUR_STAGE_TIMING_DEBUG] thresholdPlusMorph=" << ms(tStageStart, tAfterMorph)
                  << "ms (thresholdFastPath=" << thresholdFastPath << ")"
                  << " findContours=" << ms(tAfterMorph, tAfterFindContours)
                  << "ms (fastPath=" << usedFastPath << ")"
                  << " candidateLoop(" << contours.size() << " contours, matchShapes)="
                  << ms(tAfterFindContours, tAfterCandidateLoop) << "ms" << std::endl;
    }

    cv::Moments m = cv::moments(best);
    double m00 = std::max(m.m00, 1e-6);
    cv::Point2f centerFull((float)(searchRoi.x + m.m10 / m00),
                           (float)(searchRoi.y + m.m01 / m00));

    double scale = std::sqrt(bestArea / std::max(ref_contour_area_, 1.0));

    double angleScore = -1.0;
    double bestAngle = 0.0;
    auto tAngleStart = std::chrono::high_resolution_clock::now();

    if (params_.contour_use_chamfer_angle_search && !ref_contour_pts_centered_.empty())
    {
        // PERF: distance-transform only a PADDED REGION AROUND THE
        // CANDIDATE, not the whole (potentially full-frame) searchRegion.
        // We already know the candidate's own bounding box from
        // findContours() above -- no need to pay for morphologyEx +
        // distanceTransform over background area far outside where the
        // part actually is.
        //
        // REAL PERF ISSUE FOUND from production data: the padding formula
        // (25% of the candidate's own bbox dimension) scales WITH the
        // object's size -- fine for a small part, but for this large
        // elongated bottle it grows to ~500px of padding on each side,
        // ballooning dtRegion back to nearly the FULL search region
        // (measured directly: 2448x1342, barely smaller than the frame
        // itself) and paying full morphologyEx+distanceTransform cost over
        // it every single frame. Capped at an absolute maximum instead --
        // points that rotate outside a smaller region simply score their
        // worst-case (max-distance) penalty, which is still the CORRECT
        // signal for a wrong-angle hypothesis (not a bug), and this is
        // re-validated below via the same self-match + full-rotation-sweep
        // tests that already proved the two-level search correct, not
        // just assumed safe.
        cv::Rect bboxLocal = cv::boundingRect(best);
        int pad = std::min(300, std::max(bboxLocal.width, bboxLocal.height) / 4 + 10);
        cv::Rect dtRegion(bboxLocal.x - pad, bboxLocal.y - pad,
                          bboxLocal.width + 2 * pad, bboxLocal.height + 2 * pad);
        dtRegion &= cv::Rect(0, 0, bin.cols, bin.rows);
        if (dtRegion.width <= 0 || dtRegion.height <= 0)
            dtRegion = cv::Rect(0, 0, bin.cols, bin.rows);

        cv::Mat binRegion = bin(dtRegion);

        // PERF: build the boundary + distance-transform at a REDUCED
        // internal resolution -- confirmed via two full production
        // sessions' worth of CONTOUR_STAGE_TIMING_DEBUG data that this is
        // the single largest remaining per-frame cost (82-93ms average,
        // ~35-40% of fixtureLocate), and unlike toGray/threshold/morph
        // Close/findContours (all tied to search-margin size) this one is
        // bounded by the OBJECT's own size, so tightening Search Margin %
        // doesn't touch it. Both morphologyEx and distanceTransform scale
        // with pixel count, so halving each dimension here cuts both by
        // roughly 4x. The fine-pass acceptance criterion
        // (contour_chamfer_max_dist_px, typically tens of pixels) has
        // plenty of headroom at half resolution -- re-validated below via
        // the same self-match + full-rotation-sweep tests already proven
        // for every other timing change in this project, not assumed safe.
        const double dtDownScale = 0.3;
        cv::Mat binRegionDs;
        cv::resize(binRegion, binRegionDs, cv::Size(), dtDownScale, dtDownScale, cv::INTER_NEAREST);

        cv::Mat boundary;
        cv::Mat dtKernel = cv::getStructuringElement(cv::MORPH_RECT, cv::Size(3, 3));
        cv::morphologyEx(binRegionDs, boundary, cv::MORPH_GRADIENT, dtKernel);
        cv::Mat boundaryInv;
        cv::bitwise_not(boundary, boundaryInv);
        cv::Mat dt;
        cv::distanceTransform(boundaryInv, dt, cv::DIST_L2, 3);
        auto tAfterDtBuild = std::chrono::high_resolution_clock::now();
        if (getenv("CONTOUR_STAGE_TIMING_DEBUG"))
            std::cout << "[CONTOUR_STAGE_TIMING_DEBUG] dtRegion=" << dtRegion.width << "x" << dtRegion.height
                      << " dtBuildAt=" << boundaryInv.cols << "x" << boundaryInv.rows
                      << " (dtDownScale=" << dtDownScale << ")"
                      << " boundaryPlusDtBuild="
                      << std::chrono::duration_cast<std::chrono::milliseconds>(tAfterDtBuild - tAngleStart).count()
                      << "ms" << std::endl;

        // centerFull/centerFull-relative coordinates need to shift into
        // dtRegion's own local frame since dt is only that sub-window --
        // then scaled down by dtDownScale to match the now-smaller dt.
        cv::Point2f centerInRegion((centerFull.x - searchRoi.x - dtRegion.x) * (float)dtDownScale,
                                   (centerFull.y - searchRoi.y - dtRegion.y) * (float)dtDownScale);

        // REAL BUG FOUND against production data (fixed): a SELF-MATCH
        // (locate() run on the exact image learn() used) returned
        // angle=180deg at score=0.48 with contour_angle_coarse_step at its
        // default of 8. Root cause: this part's chamfer points reach
        // ~1050px from the rotation center, so an 8deg coarse step moves
        // the farthest points ~146px between adjacent samples -- easily
        // skipping the true (narrow) optimum. Confirmed fixed and
        // validated across the full rotation range (72/72, 0deg error --
        // see full_rotation_sweep_test.cpp).
        //
        // REAL PERF COST FOUND from that same fix, on real hardware: doing
        // the tightened sweep at FULL resolution over the full angle range
        // cost 100-264ms per frame (measured directly from production
        // logs) -- ~8x more coarse candidates, each at full image
        // resolution. Fixed the same way GRADIENT's own coarse level
        // already was: searchBestAngleChamferTwoLevel() does the coarse
        // pass on a heavily downsampled image with a subsampled point set
        // (both shrink together, so the same safety margin holds at a much
        // coarser degree step), then refines with the full point set
        // against the full-resolution DT only in a small window around the
        // coarse winner -- not the whole range at full precision.
        double maxPtRadius = 1.0;
        for (const auto& p : ref_contour_pts_centered_)
            maxPtRadius = std::max(maxPtRadius, std::sqrt((double)p.x * p.x + (double)p.y * p.y));

        if (getenv("CONTOUR_COARSE_STEP_DEBUG"))
            std::cout << "[CONTOUR_COARSE_STEP_DEBUG] maxPtRadius=" << maxPtRadius << " scale=" << scale
                      << " (two-level search now auto-derives its own coarse step per level)" << std::endl;

        bestAngle = searchBestAngleChamferTwoLevel(ref_contour_pts_centered_, dt, boundaryInv, centerInRegion,
                                                    scale * dtDownScale,
                                                    params_.contour_angle_fine_step,
                                                    params_.contour_chamfer_max_dist_px * dtDownScale,
                                                    angleScore,
                                                    params_.contour_angle_search_range_deg,
                                                    params_.contour_angle_fine_range);
    }
    else
    {
        // Original image-warp angle search, kept intact and untouched for
        // direct before/after comparison (contour_use_chamfer_angle_search = false).
        cv::Rect bboxLocal = cv::boundingRect(best);
        int pad = std::max(bboxLocal.width, bboxLocal.height) / 4 + 10;
        cv::Rect cropLocal(bboxLocal.x - pad, bboxLocal.y - pad,
                           bboxLocal.width + 2 * pad, bboxLocal.height + 2 * pad);
        cropLocal &= cv::Rect(0, 0, bin.cols, bin.rows);

        if (cropLocal.width < ref_orientation_crop_.cols || cropLocal.height < ref_orientation_crop_.rows)
            cropLocal = cv::Rect(0, 0, bin.cols, bin.rows);

        cv::Mat candidateCrop = bin(cropLocal);

        bestAngle = searchBestAngle(ref_orientation_crop_, candidateCrop,
                                    params_.contour_angle_coarse_step,
                                    params_.contour_angle_fine_range,
                                    params_.contour_angle_fine_step,
                                    angleScore);
    }

    auto tAngleEnd = std::chrono::high_resolution_clock::now();
    std::cout << "[CONTOUR_ANGLE_SEARCH_TIMING_DEBUG] method="
              << (params_.contour_use_chamfer_angle_search ? "CHAMFER" : "IMAGE_WARP")
              << " points=" << ref_contour_pts_centered_.size()
              << " angle=" << bestAngle << " score=" << angleScore
              << " time=" << std::chrono::duration_cast<std::chrono::milliseconds>(tAngleEnd - tAngleStart).count() << "ms"
              << std::endl;

    // ---- DIRECTION-AWARE TIE-BREAK ----
    // Real finding from testing against Rohit's actual production data:
    // sweeping contour_curvature_weight from 2.0 up to 20.0 had ZERO
    // effect on a genuine, roughly 50/50 neck-vs-base flip across 28 real
    // frames -- ruling out a point-WEIGHTING fix. Root cause: chamfer
    // distance (like matchShapes) is purely POSITION-based -- it measures
    // "how close is this point to SOME edge", not which way that edge
    // curves. A concave notch (the neck's shoulder) and a convex bulge
    // (the rounded base) can both be "close to an edge" after the wrong
    // 180deg rotation, so no amount of concentrating points on the notch
    // fixes it if the scoring itself can't tell concave from convex.
    //
    // Fix: reuse the GRADIENT model's direction-aware points (built
    // unconditionally at learn()/load() time regardless of
    // gradient_use_fallback -- see buildGradientModel()) purely as a
    // cheap TIE-BREAK, not a search. CONTOUR has already found the
    // correct position and scale; only the angle is ambiguous. Score just
    // two hypotheses (bestAngle and bestAngle+180) with a single
    // direction-dot-product pass each -- no pyramid, no position search,
    // a few hundred dot products against a small cropped region -- and
    // flip if the untried orientation's directional agreement is clearly
    // stronger. This is architecturally the right tool for exactly this
    // failure mode (see GRADIENT_METHOD_ARCHITECTURE.md's whole rationale
    // for direction-aware scoring), used here at a cost close to zero
    // instead of GRADIENT's own (still not fully reliable on this part)
    // full search.
    if (!ref_gradient_points_.empty() && params_.contour_direction_tiebreak_enabled)
    {
        double maxR = 1.0;
        for (const auto& p : ref_gradient_points_)
            maxR = std::max(maxR, std::sqrt((double)p.pos.x * p.pos.x + (double)p.pos.y * p.pos.y));
        int cropHalf = (int)std::lround(maxR * scale) + 20;
        cv::Rect tieRegion((int)centerFull.x - cropHalf, (int)centerFull.y - cropHalf,
                            2 * cropHalf, 2 * cropHalf);
        tieRegion &= cv::Rect(0, 0, testGray.cols, testGray.rows);

        if (tieRegion.width > 8 && tieRegion.height > 8)
        {
            cv::Mat tdx, tdy, tmag;
            cv::Sobel(testGray(tieRegion), tdx, CV_32F, 1, 0, 3);
            cv::Sobel(testGray(tieRegion), tdy, CV_32F, 0, 1, 3);
            cv::magnitude(tdx, tdy, tmag);

            cv::Point2f centerInTieRegion(centerFull.x - tieRegion.x, centerFull.y - tieRegion.y);

            auto scoreAngle = [&](double angleDeg) -> double
            {
                double rad = angleDeg * CV_PI / 180.0;
                double c = std::cos(rad), s = std::sin(rad);
                double sum = 0.0;
                for (const auto& p : ref_gradient_points_)
                {
                    double rx = (p.pos.x * c - p.pos.y * s) * scale + centerInTieRegion.x;
                    double ry = (p.pos.x * s + p.pos.y * c) * scale + centerInTieRegion.y;
                    int ix = (int)std::lround(rx), iy = (int)std::lround(ry);
                    if (ix < 0 || iy < 0 || ix >= tmag.cols || iy >= tmag.rows) continue;
                    float m = tmag.at<float>(iy, ix);
                    if (m < 1.0f) continue;
                    double idx = tdx.at<float>(iy, ix) / m, idy = tdy.at<float>(iy, ix) / m;
                    double rdx = p.dir.x * c - p.dir.y * s, rdy = p.dir.x * s + p.dir.y * c;
                    sum += rdx * idx + rdy * idy;
                }
                return sum / (double)ref_gradient_points_.size();
            };

            double scoreAtBest = scoreAngle(bestAngle);
            double scoreAtFlip = scoreAngle(bestAngle + 180.0);

            if (getenv("CONTOUR_TIEBREAK_DEBUG"))
                std::cout << "[CONTOUR_TIEBREAK_DEBUG] angle=" << bestAngle << " scoreAtBest=" << scoreAtBest
                          << " scoreAtFlip(+180)=" << scoreAtFlip << std::endl;

            if (scoreAtFlip > scoreAtBest + 0.05) // small margin -- avoid flipping on noise-level differences
            {
                std::cout << "[CONTOUR_DIRECTION_TIEBREAK] flipped angle " << bestAngle << " -> "
                          << (bestAngle + 180.0) << " (scoreAtBest=" << scoreAtBest
                          << " scoreAtFlip=" << scoreAtFlip << ")" << std::endl;
                bestAngle += 180.0;
            }
        }
    }

    double shapeScore = std::max(0.0, 100.0 * (1.0 - std::min(1.0, bestCost)));
    double corrScore = std::max(0.0, angleScore * 100.0);
    double combinedScore = 0.5 * shapeScore + 0.5 * corrScore;

    if (combinedScore < params_.contour_min_match_score)
        return result;

    // Build the base -> test similarity matrix: rotate+scale around the
    // learned reference center (keeping it fixed in place), then translate
    // so that fixed point lands exactly at the detected center in the test
    // image.
    // A symmetric shape run on the operator's opt-in: position only, the
    // rotation fixed at 0deg (see Params::contour_allow_symmetric).
    const bool positionOnly = ref_contour_rotationally_symmetric_ && params_.contour_allow_symmetric;
    const double usedAngle = positionOnly ? 0.0 : bestAngle;
    cv::Mat M = cv::getRotationMatrix2D(ref_contour_center_, -usedAngle, scale);
    M.at<double>(0, 2) += (centerFull.x - ref_contour_center_.x);
    M.at<double>(1, 2) += (centerFull.y - ref_contour_center_.y);

    result.found = true;
    // Reported the way AKAZE reports it -- atan2(M10, M00), the cv::RotatedRect
    // sense -- so the drawn box and the Angle readout turn the way the ROIs do.
    // (It used to be -usedAngle: right matrix, opposite-signed angle.)
    result.angle_deg = usedAngle;
    result.scale = scale;
    result.confidence = combinedScore;
    result.matrix = M;

    return result;
}


FixtureTransform FixtureLocator::locateGradient(const cv::Mat& testGray, const cv::Rect& searchRoi) const
{
    FixtureTransform result;
    result.method_used = "GRADIENT";

    if (!params_.gradient_use_fallback || ref_gradient_points_.empty() || ref_gradient_points_coarse_.empty())
        return result;

    // Same safety-net pattern as CONTOUR's rotational symmetry guard -- see
    // the header comment on ref_gradient_rotationally_symmetric_.
    if (ref_gradient_rotationally_symmetric_)
        return result;

    cv::Mat searchRegion = testGray(searchRoi);
    if (searchRegion.cols < 8 || searchRegion.rows < 8)
        return result;

    // Same CLAHE-enhanced-grayscale source PATCH already uses (reusing
    // patch_clahe_* rather than adding new params) -- never a binary
    // threshold anywhere in this path, so a low-contrast part that breaks
    // Otsu still has real, correlatable gradient structure.
    cv::Ptr<cv::CLAHE> clahe = cv::createCLAHE(params_.patch_clahe_clip_limit,
                                                cv::Size(std::max(1, params_.patch_clahe_tile_size),
                                                         std::max(1, params_.patch_clahe_tile_size)));
    cv::Mat claheRegion;
    clahe->apply(searchRegion, claheRegion);

    // ---- Direction field: dx/mag, dy/mag precomputed ONCE per pyramid
    // level into a single CV_32FC2 Mat (0,0 where magnitude is too weak
    // to trust a direction). REAL PERF BUG FOUND on production images:
    // the original version called cv::Mat::at<float>() 2-3 times per
    // point per candidate pose in the hot loop -- at<>() re-validates
    // type/bounds on every call, which is fine for occasional use but
    // measured as a dominant cost once candidate counts reach the tens
    // of millions (see below). Raw row-pointer indexing here removes
    // that per-call overhead.
    // REAL BUG FOUND against Rohit's production images (root-caused via
    // debugGradientScoreAt(): scoring the model at the KNOWN-correct pose
    // gave 0.9996, essentially perfect -- but only 2deg or a few pixels
    // away, the score collapsed to near-zero). The true match is a
    // needle-sharp peak with no smooth "getting warmer" signal leading up
    // to it, because the direction field is sampled from a single crisp
    // pixel with NO tolerance. A coarse search with any position/angle
    // step coarser than that needle -- which every level except the very
    // last effectively has, and which large radius points make worse
    // (a point 1000px from the rotation center moves ~35px for a 2deg
    // rotation) -- has no gradient to follow and lands essentially
    // randomly. This is exactly the problem CONTOUR's distance-transform
    // score solves for position (a DT gives smooth, monotonic "closeness"
    // instead of a hard binary match); the fix here is the direction-field
    // equivalent: blur dx/dy slightly before normalizing to unit
    // direction, so a point landing a few pixels off the true edge still
    // scores partial credit instead of zero, giving the coarse levels an
    // actual gradient to climb. Blur radius passed in per level (wider at
    // coarse levels where more tolerance is needed, narrower at the
    // finest level where precision matters) rather than fixed.
    auto buildDirField = [](const cv::Mat& gray, int blurKernel) -> cv::Mat
    {
        cv::Mat dx, dy, mag;
        cv::Sobel(gray, dx, CV_32F, 1, 0, 3);
        cv::Sobel(gray, dy, CV_32F, 0, 1, 3);
        if (blurKernel >= 3)
        {
            cv::GaussianBlur(dx, dx, cv::Size(blurKernel, blurKernel), 0);
            cv::GaussianBlur(dy, dy, cv::Size(blurKernel, blurKernel), 0);
        }
        cv::magnitude(dx, dy, mag);
        cv::Mat field(gray.size(), CV_32FC2, cv::Scalar(0.f, 0.f));
        for (int y = 0; y < gray.rows; y++)
        {
            const float* dxRow = dx.ptr<float>(y);
            const float* dyRow = dy.ptr<float>(y);
            const float* mRow = mag.ptr<float>(y);
            cv::Vec2f* outRow = field.ptr<cv::Vec2f>(y);
            for (int x = 0; x < gray.cols; x++)
            {
                float m = mRow[x];
                if (m >= 1.0f)
                    outRow[x] = cv::Vec2f(dxRow[x] / m, dyRow[x] / m);
            }
        }
        return field;
    };

    auto sampleDir = [](const cv::Mat& field, int ix, int iy) -> cv::Vec2f
    {
        if ((unsigned)ix >= (unsigned)field.cols || (unsigned)iy >= (unsigned)field.rows)
            return cv::Vec2f(0.f, 0.f);
        return field.ptr<cv::Vec2f>(iy)[ix];
    };

    // ---- Pyramid levels: geometric, ratio ~3x per level, from a small
    // coarse target up to full resolution. REAL BUG FOUND on production
    // images: the original version jumped straight from one heavily
    // downsampled coarse level (~220px) to full resolution in a single
    // step. On a real camera frame (2448x2048 measured), that's a ~11x
    // scale jump, and the fine-pass search window scales with the
    // INVERSE of that jump -- so the window this needed to cover ballooned
    // to roughly +/-56px per axis, i.e. tens of thousands of
    // position x angle combinations at full resolution with the full
    // 500-point model. Measured directly: 8-9 SECONDS per frame instead
    // of the <100ms target. Fixed by chaining enough intermediate levels
    // (ratio ~3x each) that the window carried between any two
    // CONSECUTIVE levels stays small and bounded, regardless of how large
    // the original search image is -- the number of levels adapts
    // automatically (more levels for a bigger image), not a fixed count.
    // REAL BUG FOUND on production images (root-caused via
    // debugGradientScoreAtLevel(): at the coarse level's own exact
    // conditions, the TRUE pose scored only 0.093 while the search's
    // WRONG pick scored 0.275 -- a genuinely STRONGER spurious peak, not
    // a search failure). Cause: a fixed 6deg coarse angle step combined
    // with a large blur meant to "cover" the resulting position slop. On
    // an object whose model points reach ~1000px from the rotation
    // center, a 6deg step moves the farthest points ~1000*sin(6deg)=~105px
    // in ORIGINAL-image terms -- so the blur kernel needed to paper over
    // that gap (15px, on a coarse image only ~220px wide) was large
    // enough to blur the object's actual shape into near-uselessness,
    // letting an accidental combination of a few leftover points outscore
    // the real match. The correct fix is a smaller angle step sized to
    // the model's own radius (so far-out points never skip more than a
    // couple of pixels between adjacent angle samples), not a bigger blur
    // to cover a coarse step that was too wide to begin with -- the blur
    // stays small and constant, only there for ordinary pixel/edge
    // softness tolerance, not to compensate for angular step size.
    double maxPointRadius = 1.0;
    for (const auto& p : ref_gradient_points_coarse_)
        maxPointRadius = std::max(maxPointRadius, std::sqrt((double)p.pos.x * p.pos.x + (double)p.pos.y * p.pos.y));

    double coarseScale0 = std::min(1.0, 220.0 / (double)std::max(claheRegion.cols, claheRegion.rows));
    // Target: no coarse-level model point should move more than ~2.5
    // level-0 pixels between adjacent angle samples.
    double targetLevel0PxTolerance = 2.5;
    double maxStepRad = std::asin(std::min(1.0, targetLevel0PxTolerance / std::max(1e-3, maxPointRadius * coarseScale0)));
    double coarseAngleStepDeg = std::max(0.75, std::min(8.0, maxStepRad * 180.0 / CV_PI));
    const int fixedBlurKernel = 5; // small, constant -- ordinary softness tolerance only, not angular coverage

    std::vector<double> levelScales;
    {
        double s = coarseScale0;
        levelScales.push_back(s);
        while (s < 1.0 - 1e-6)
        {
            s = std::min(1.0, s * 3.0);
            levelScales.push_back(s);
        }
    }

    double angleRangeDeg = std::max(1.0, std::min(180.0, params_.gradient_angle_search_range_deg));
    const int maxWindowHalfPx = 18; // hard safety cap -- see comment above

    auto tGradStart = std::chrono::high_resolution_clock::now();

    double bestAngle = 0.0, bestScore = -1.0;
    cv::Point2f bestCenter(0.f, 0.f);
    int prevPosStep = 0; // level 0 fills this in from its own scan step
    double prevAngleStep = coarseAngleStepDeg;

    for (size_t li = 0; li < levelScales.size(); li++)
    {
        double scale = levelScales[li];
        cv::Mat levelGray;
        if (scale < 1.0)
            cv::resize(claheRegion, levelGray, cv::Size(), scale, scale, cv::INTER_AREA);
        else
            levelGray = claheRegion;

        int blurKernel = fixedBlurKernel;
        cv::Mat field = buildDirField(levelGray, blurKernel);
        const std::vector<GradientModelPoint>& pts = (li == 0) ? ref_gradient_points_coarse_ : ref_gradient_points_;

        bool isFirstLevel = (li == 0);
        double angleHalfRange = isFirstLevel ? angleRangeDeg : prevAngleStep;
        double angleStep = isFirstLevel ? coarseAngleStepDeg : 1.0;

        int posStep = 1;
        int posHalfWindow;
        cv::Point2f centerAtThisLevel;
        if (isFirstLevel)
        {
            posStep = std::max(2, std::min(levelGray.cols, levelGray.rows) / 45);
            posHalfWindow = -1; // signals "scan the whole level image", not a window
            centerAtThisLevel = cv::Point2f(0.f, 0.f);
        }
        else
        {
            double ratio = scale / levelScales[li - 1];
            posHalfWindow = std::min(maxWindowHalfPx, (int)std::ceil((prevPosStep + 1) * ratio) + 2);
            centerAtThisLevel = cv::Point2f(bestCenter.x * (float)ratio, bestCenter.y * (float)ratio);
        }

        double levelBestScore = -1.0, levelBestAngle = bestAngle;
        cv::Point2f levelBestCenter = centerAtThisLevel;

        double aStart = bestAngle - angleHalfRange;
        double aEnd = isFirstLevel ? (bestAngle + angleHalfRange - 1e-6) : (bestAngle + angleHalfRange);
        for (double a = aStart; a <= aEnd; a += angleStep)
        {
            double rad = a * CV_PI / 180.0;
            double c = std::cos(rad), s = std::sin(rad);

            // Rotate the model once per angle -- reused across every
            // candidate position at this angle (this is what actually
            // avoids per-point trig cost at each candidate pose).
            std::vector<cv::Point2f> rotPos(pts.size());
            std::vector<cv::Point2f> rotDir(pts.size());
            for (size_t i = 0; i < pts.size(); i++)
            {
                const auto& p = pts[i];
                rotPos[i] = cv::Point2f((float)((p.pos.x * c - p.pos.y * s) * scale),
                                         (float)((p.pos.x * s + p.pos.y * c) * scale));
                rotDir[i] = cv::Point2f((float)(p.dir.x * c - p.dir.y * s),
                                         (float)(p.dir.x * s + p.dir.y * c));
            }

            int xLo, xHi, yLo, yHi, step;
            if (isFirstLevel)
            {
                xLo = 0; xHi = levelGray.cols; yLo = 0; yHi = levelGray.rows; step = posStep;
            }
            else
            {
                xLo = (int)centerAtThisLevel.x - posHalfWindow;
                xHi = (int)centerAtThisLevel.x + posHalfWindow + 1;
                yLo = (int)centerAtThisLevel.y - posHalfWindow;
                yHi = (int)centerAtThisLevel.y + posHalfWindow + 1;
                step = 1;
            }

            for (int cy = yLo; cy < yHi; cy += step)
            {
                for (int cx = xLo; cx < xHi; cx += step)
                {
                    double sum = 0.0;
                    for (size_t i = 0; i < rotPos.size(); i++)
                    {
                        int ix = (int)std::lround(cx + rotPos[i].x);
                        int iy = (int)std::lround(cy + rotPos[i].y);
                        cv::Vec2f imgDir = sampleDir(field, ix, iy);
                        sum += (double)(rotDir[i].x * imgDir[0] + rotDir[i].y * imgDir[1]);
                    }
                    double score = sum / (double)rotPos.size();
                    if (score > levelBestScore)
                    {
                        levelBestScore = score;
                        levelBestAngle = a;
                        levelBestCenter = cv::Point2f((float)cx, (float)cy);
                    }
                }
            }
        }

        if (levelBestScore < -0.5) // level found nothing at all (shouldn't happen, safety only)
            break;

        bestScore = levelBestScore;
        bestAngle = levelBestAngle;
        bestCenter = levelBestCenter;
        prevPosStep = isFirstLevel ? posStep : 1;
        prevAngleStep = angleStep * 3.0; // next level's carried angle uncertainty, shrinks each level

        std::cout << "[GRADIENT_LEVEL_DEBUG] level=" << li << " scale=" << scale
                  << " blurKernel=" << blurKernel << " levelGray=" << levelGray.cols << "x" << levelGray.rows
                  << " posHalfWindow=" << posHalfWindow << " angleHalfRange=" << angleHalfRange
                  << " angleStep=" << angleStep << " -> bestScore=" << bestScore
                  << " bestAngle=" << bestAngle << " bestCenter=" << bestCenter << std::endl;
    }

    if (bestScore < 0.0)
        return result;

    auto tGradEnd = std::chrono::high_resolution_clock::now();
    std::cout << "[GRADIENT_TIMING_DEBUG] levels=" << levelScales.size()
              << " final_score=" << bestScore << " angle=" << bestAngle
              << " time=" << std::chrono::duration_cast<std::chrono::milliseconds>(tGradEnd - tGradStart).count() << "ms"
              << std::endl;

    double combinedScore = std::max(0.0, std::min(1.0, bestScore)) * 100.0;
    if (combinedScore < params_.gradient_min_match_score)
        return result;

    cv::Point2f centerFull((float)(searchRoi.x + bestCenter.x), (float)(searchRoi.y + bestCenter.y));

    // No scale search in this version -- see CHANGES.md. Same matrix-build
    // convention as locateContour(): rotate+scale around the shared
    // reference pivot, then translate so that pivot lands at the detected
    // center.
    cv::Mat M = cv::getRotationMatrix2D(ref_contour_center_, -bestAngle, 1.0);
    M.at<double>(0, 2) += (centerFull.x - ref_contour_center_.x);
    M.at<double>(1, 2) += (centerFull.y - ref_contour_center_.y);

    result.found = true;
    result.angle_deg = bestAngle;   // AKAZE's sense, as in locateContour()
    result.scale = 1.0;
    result.confidence = combinedScore;
    result.matrix = M;

    return result;
}


double FixtureLocator::debugGradientScoreAt(const cv::Mat& testGray, cv::Point2f centerLocal, double angleDeg) const
{
    if (ref_gradient_points_.empty())
        return -1.0;

    cv::Ptr<cv::CLAHE> clahe = cv::createCLAHE(params_.patch_clahe_clip_limit,
                                                cv::Size(std::max(1, params_.patch_clahe_tile_size),
                                                         std::max(1, params_.patch_clahe_tile_size)));
    cv::Mat claheRegion;
    clahe->apply(testGray, claheRegion);

    cv::Mat dx, dy, mag;
    cv::Sobel(claheRegion, dx, CV_32F, 1, 0, 3);
    cv::Sobel(claheRegion, dy, CV_32F, 0, 1, 3);
    cv::magnitude(dx, dy, mag);

    double rad = angleDeg * CV_PI / 180.0;
    double c = std::cos(rad), s = std::sin(rad);
    double sum = 0.0;
    int usedCount = 0;
    for (const auto& p : ref_gradient_points_)
    {
        double rx = (p.pos.x * c - p.pos.y * s) + centerLocal.x;
        double ry = (p.pos.x * s + p.pos.y * c) + centerLocal.y;
        int ix = (int)std::lround(rx), iy = (int)std::lround(ry);
        if (ix < 0 || iy < 0 || ix >= mag.cols || iy >= mag.rows) continue;
        float m = mag.at<float>(iy, ix);
        if (m < 1.0f) continue;
        double imgDx = dx.at<float>(iy, ix) / m, imgDy = dy.at<float>(iy, ix) / m;
        double rdx = p.dir.x * c - p.dir.y * s, rdy = p.dir.x * s + p.dir.y * c;
        sum += rdx * imgDx + rdy * imgDy;
        usedCount++;
    }
    std::cout << "[GRADIENT_DEBUG_SCORE] center=" << centerLocal << " angle=" << angleDeg
              << " used=" << usedCount << "/" << ref_gradient_points_.size()
              << " score=" << (sum / (double)ref_gradient_points_.size()) << std::endl;
    return sum / (double)ref_gradient_points_.size();
}


double FixtureLocator::debugGradientScoreAtLevel(const cv::Mat& testGray, cv::Point2f centerFullRes, double angleDeg,
                                                  double scale, int blurKernel, bool useCoarseSet) const
{
    const std::vector<GradientModelPoint>& pts = useCoarseSet ? ref_gradient_points_coarse_ : ref_gradient_points_;
    if (pts.empty())
        return -1.0;

    cv::Ptr<cv::CLAHE> clahe = cv::createCLAHE(params_.patch_clahe_clip_limit,
                                                cv::Size(std::max(1, params_.patch_clahe_tile_size),
                                                         std::max(1, params_.patch_clahe_tile_size)));
    cv::Mat claheRegion;
    clahe->apply(testGray, claheRegion);

    cv::Mat levelGray;
    if (scale < 1.0)
        cv::resize(claheRegion, levelGray, cv::Size(), scale, scale, cv::INTER_AREA);
    else
        levelGray = claheRegion;

    cv::Mat dx, dy, mag;
    cv::Sobel(levelGray, dx, CV_32F, 1, 0, 3);
    cv::Sobel(levelGray, dy, CV_32F, 0, 1, 3);
    if (blurKernel >= 3)
    {
        cv::GaussianBlur(dx, dx, cv::Size(blurKernel, blurKernel), 0);
        cv::GaussianBlur(dy, dy, cv::Size(blurKernel, blurKernel), 0);
    }
    cv::magnitude(dx, dy, mag);

    cv::Point2f centerLevel(centerFullRes.x * (float)scale, centerFullRes.y * (float)scale);
    double rad = angleDeg * CV_PI / 180.0;
    double c = std::cos(rad), s = std::sin(rad);
    double sum = 0.0;
    int usedCount = 0;
    for (const auto& p : pts)
    {
        double rx = (p.pos.x * c - p.pos.y * s) * scale + centerLevel.x;
        double ry = (p.pos.x * s + p.pos.y * c) * scale + centerLevel.y;
        int ix = (int)std::lround(rx), iy = (int)std::lround(ry);
        if (ix < 0 || iy < 0 || ix >= mag.cols || iy >= mag.rows) continue;
        float m = mag.at<float>(iy, ix);
        if (m < 1.0f) continue;
        double imgDx = dx.at<float>(iy, ix) / m, imgDy = dy.at<float>(iy, ix) / m;
        double rdx = p.dir.x * c - p.dir.y * s, rdy = p.dir.x * s + p.dir.y * c;
        sum += rdx * imgDx + rdy * imgDy;
        usedCount++;
    }
    double score = sum / (double)pts.size();
    std::cout << "[GRADIENT_DEBUG_LEVEL_SCORE] centerLevel=" << centerLevel << " angle=" << angleDeg
              << " scale=" << scale << " blur=" << blurKernel << " coarse=" << useCoarseSet
              << " used=" << usedCount << "/" << pts.size() << " score=" << score << std::endl;
    return score;
}


FixtureLocator::FragmentCountResult FixtureLocator::countContourFragments(
    const cv::Mat& testImage, const cv::Rect& searchRoi, int thresholdOverrideVal) const
{
    FragmentCountResult out;

    cv::Mat gray = toGray(testImage);
    cv::Rect sRoi = searchRoi;
    if (sRoi.width <= 0 || sRoi.height <= 0)
        sRoi = cv::Rect(0, 0, gray.cols, gray.rows);
    sRoi &= cv::Rect(0, 0, gray.cols, gray.rows);
    if (sRoi.width <= 0 || sRoi.height <= 0)
        return out;

    cv::Mat region = gray(sRoi);

    // Same binarization call locateContour() itself uses -- not a
    // reimplementation, so "what the panel shows" and "what locate()
    // actually sees" can never silently drift apart.
    cv::Mat bin;
    thresholdWithOverride(region, bin, thresholdOverrideVal);
    out.thresholdApplied = (thresholdOverrideVal == 0) ? -1.0 /* auto -- Otsu picks its own, not surfaced by cv::threshold's overload used here */
                                                        : (double)thresholdOverrideVal;

    cv::Mat kernel = cv::getStructuringElement(cv::MORPH_RECT, cv::Size(params_.contour_morph_close_kernel_size, params_.contour_morph_close_kernel_size));
    cv::morphologyEx(bin, bin, cv::MORPH_CLOSE, kernel, cv::Point(-1, -1), 1);

    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(bin.clone(), contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);

    double minAreaRatio = params_.min_scale * params_.min_scale;
    double maxAreaRatio = params_.max_scale * params_.max_scale;

    out.totalFragments = (int)contours.size();
    for (auto& c : contours)
    {
        double a = std::abs(cv::contourArea(c));
        if (a > out.largestArea) out.largestArea = a;
        if (a >= 200.0) out.significantFragments++;
        double areaRatio = a / std::max(ref_contour_area_, 1.0);
        if (areaRatio >= minAreaRatio && areaRatio <= maxAreaRatio)
            out.inRangeCandidates++;
    }
    return out;
}


cv::Mat FixtureLocator::renderSegmentationPreview(const cv::Mat& image, const cv::Rect& roi, int thresholdVal)
{
    cv::Mat display;
    if (image.channels() == 1)
        cv::cvtColor(image, display, cv::COLOR_GRAY2BGR);
    else if (image.channels() == 4)
        cv::cvtColor(image, display, cv::COLOR_BGRA2BGR);
    else
        display = image.clone();

    cv::Rect r = roi;
    r &= cv::Rect(0, 0, display.cols, display.rows);
    if (r.width < 4 || r.height < 4)
        return display;

    cv::Mat gray;
    cv::Mat roiRegion = display(r);
    cv::cvtColor(roiRegion, gray, cv::COLOR_BGR2GRAY);

    cv::Mat bin;
    thresholdWithOverride(gray, bin, thresholdVal);

    // Preview-only static function -- no access to params_, and this is
    // a live diagnostic overlay (not the real matching path), so it's
    // fine to leave at the original fixed 3x3: showing the RAW,
    // un-adjusted segmentation here is actually more useful for
    // diagnosing exactly the kind of fragmentation issue that led to
    // contour_morph_close_kernel_size existing in the first place.
    cv::Mat kernel = cv::getStructuringElement(cv::MORPH_RECT, cv::Size(3, 3));
    cv::morphologyEx(bin, bin, cv::MORPH_CLOSE, kernel, cv::Point(-1, -1), 1);

    // Green tint over every foreground pixel -- direct visual answer to
    // "what is this threshold actually grabbing". Blended, not solid, so
    // the underlying image detail (dust, edges, texture) stays visible
    // through it -- same reason a reference tool's own green overlay is
    // translucent rather than a flat fill.
    cv::Mat overlayRoi = display(r);
    cv::Mat greenLayer(r.size(), CV_8UC3, cv::Scalar(0, 220, 0));
    cv::Mat blended;
    cv::addWeighted(overlayRoi, 0.65, greenLayer, 0.35, 0, blended);
    blended.copyTo(overlayRoi, bin);

    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(bin.clone(), contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);

    // Outline the single LARGEST contour (not "best match" -- this preview
    // has no reference to match against, and pure size is the honest,
    // assumption-free signal at this stage) in yellow, plus a cyan arrow
    // from its centroid to its farthest boundary point as a fast,
    // approximate "which end looks distinctive" cue -- not a substitute
    // for a real Test Run, just a quick visual sanity check while dialing
    // in the threshold value itself.
    if (!contours.empty())
    {
        size_t bestIdx = 0;
        double bestArea = -1.0;
        for (size_t i = 0; i < contours.size(); i++)
        {
            double a = std::abs(cv::contourArea(contours[i]));
            if (a > bestArea) { bestArea = a; bestIdx = i; }
        }

        std::vector<cv::Point> shifted = contours[bestIdx];
        for (auto& pt : shifted) pt += r.tl();

        std::vector<std::vector<cv::Point>> toDraw = { shifted };
        cv::drawContours(display, toDraw, 0, cv::Scalar(0, 255, 255), 2, cv::LINE_AA);

        cv::Moments m = cv::moments(shifted);
        if (m.m00 > 1e-6)
        {
            cv::Point2f centroid((float)(m.m10 / m.m00), (float)(m.m01 / m.m00));
            cv::Point farthest = shifted[0];
            double bestDist = -1.0;
            for (const auto& pt : shifted)
            {
                double d = (pt.x - centroid.x) * (pt.x - centroid.x) + (pt.y - centroid.y) * (pt.y - centroid.y);
                if (d > bestDist) { bestDist = d; farthest = pt; }
            }
            cv::circle(display, centroid, 6, cv::Scalar(0, 0, 255), -1, cv::LINE_AA);
            cv::arrowedLine(display, centroid, farthest, cv::Scalar(255, 255, 0), 2, cv::LINE_AA, 0, 0.08);
        }
    }

    cv::rectangle(display, r, cv::Scalar(255, 128, 0), 2);

    std::string label = "threshold=" + (thresholdVal == 0 ? std::string("auto/Otsu") : std::to_string(thresholdVal)) +
                         "  fragments=" + std::to_string(contours.size());
    int baseline = 0;
    cv::Size textSize = cv::getTextSize(label, cv::FONT_HERSHEY_SIMPLEX, 0.6, 2, &baseline);
    cv::rectangle(display, cv::Point(r.x, r.y - textSize.height - 10),
                  cv::Point(r.x + textSize.width + 8, r.y - 2), cv::Scalar(0, 0, 0), -1);
    cv::putText(display, label, cv::Point(r.x + 4, r.y - 8), cv::FONT_HERSHEY_SIMPLEX, 0.6,
                cv::Scalar(0, 255, 255), 2, cv::LINE_AA);

    return display;
}


FixtureTransform FixtureLocator::locatePatch(const cv::Mat& testGray, const cv::Rect& searchRoi) const
{
    FixtureTransform result;
    result.method_used = "PATCH";

    if (ref_gray_crop_.empty() || cached_patch_variants_.empty())
        return result;

    auto tStart = std::chrono::high_resolution_clock::now();

    cv::Mat searchRegion = testGray(searchRoi);
    cv::Mat enhanced;
    // CLAHE, not Otsu-binary -- see the Params comment on
    // patch_clahe_clip_limit for why. Same enhancement applied to both the
    // learned reference (buildPatchVariants(), from ref_gray_crop_) and
    // every test frame here, so they're on equal footing for NCC.
    cv::Ptr<cv::CLAHE> clahe = cv::createCLAHE(params_.patch_clahe_clip_limit,
                                                cv::Size(std::max(1, params_.patch_clahe_tile_size),
                                                         std::max(1, params_.patch_clahe_tile_size)));
    clahe->apply(searchRegion, enhanced);

    // ---- Coarse pass: every cached (angle, scale) variant, parallelized,
    // run at PYRAMID resolution (see Params comment on patch_use_pyramid)
    // if enabled -- falls back to full-res cached_patch_variants_ if the
    // pyramid set wasn't built (e.g. an older saved fixture) or is empty.
    // Each variant's matchTemplate+minMaxLoc is independent (read-only
    // inputs, per-index local result), so this is a pure max-reduction --
    // ported directly from the reference tool's patch-pyramid matcher,
    // same parallel_for_-over-candidate-indices pattern already used
    // elsewhere in this file (searchBestAngleChamfer's angle sweep). ----
    bool usePyramid = params_.patch_use_pyramid && !cached_patch_variants_pyramid_.empty();
    double pyrScale = 1.0;
    cv::Mat coarseBin = enhanced;

    if (usePyramid)
    {
        pyrScale = params_.patch_pyramid_scale;
        if (pyrScale <= 0.05 || pyrScale > 1.0)
            pyrScale = 0.5;
        cv::resize(enhanced, coarseBin, cv::Size(), pyrScale, pyrScale, cv::INTER_NEAREST);
    }

    const std::vector<PatchVariant>& coarseVariants = usePyramid ? cached_patch_variants_pyramid_ : cached_patch_variants_;
    int n = (int)coarseVariants.size();
    std::vector<double> variantScores(n, -1.0);
    std::vector<cv::Point> variantLocs(n);

    cv::parallel_for_(cv::Range(0, n), [&](const cv::Range& range)
    {
        cv::Mat localResult;
        for (int i = range.start; i < range.end; i++)
        {
            const cv::Mat& templ = coarseVariants[i].patch;
            if (templ.empty() || templ.cols >= coarseBin.cols || templ.rows >= coarseBin.rows)
                continue;

            cv::matchTemplate(coarseBin, templ, localResult, cv::TM_CCOEFF_NORMED);
            double minVal, maxVal;
            cv::Point minLoc, maxLoc;
            cv::minMaxLoc(localResult, &minVal, &maxVal, &minLoc, &maxLoc);

            variantScores[i] = maxVal;
            variantLocs[i] = maxLoc;
        }
    });

    int coarseBestIdx = -1;
    double coarseBestScore = -1.0;
    for (int i = 0; i < n; i++)
    {
        if (variantScores[i] > coarseBestScore)
        {
            coarseBestScore = variantScores[i];
            coarseBestIdx = i;
        }
    }

    if (coarseBestIdx < 0)
    {
        std::cout << "[PATCH_SCORE_DEBUG] no variant fit the search region "
                  << "(all " << n << " templates >= " << coarseBin.cols << "x" << coarseBin.rows
                  << " -- search region too small relative to the learned patch/scale range)"
                  << std::endl;
        return result;
    }

    double coarseAngle = coarseVariants[coarseBestIdx].angle;
    double coarseScale = coarseVariants[coarseBestIdx].scale;
    // Rough match location + centerOffset, both found at pyramid
    // resolution if pyramid was used -- rescale back to full-res enhanced
    // coordinates before handing off to the fine pass, which always runs
    // at full resolution over a small crop.
    cv::Point2f coarseCenterOffset = coarseVariants[coarseBestIdx].centerOffset;
    cv::Point coarseLoc = variantLocs[coarseBestIdx];
    cv::Size coarseSize = coarseVariants[coarseBestIdx].patch.size();
    if (usePyramid)
    {
        coarseLoc = cv::Point(cvRound(coarseLoc.x / pyrScale), cvRound(coarseLoc.y / pyrScale));
        coarseSize = cv::Size(cvRound(coarseSize.width / pyrScale), cvRound(coarseSize.height / pyrScale));
        coarseCenterOffset = cv::Point2f(coarseCenterOffset.x / (float)pyrScale, coarseCenterOffset.y / (float)pyrScale);
    }

    auto tCoarseEnd = std::chrono::high_resolution_clock::now();
    std::cout << "[PATCH_SUBSTAGE_DEBUG] coarse_pass=" << std::chrono::duration_cast<std::chrono::milliseconds>(tCoarseEnd - tStart).count()
              << "ms n_variants=" << n << " usePyramid=" << usePyramid << std::endl;

    // ---- Fine pass: refine angle/scale around the coarse best, matched
    // against a PADDED CROP around the coarse match location instead of
    // the whole search region -- same "padded region" pattern already
    // used for CONTOUR's distance-transform step, for the same reason:
    // the true match is already known to be near here, no need to keep
    // paying for the full search area on every fine candidate. ----
    int pad = std::max(coarseSize.width, coarseSize.height) / 2 + 20;
    cv::Rect fineRegion(coarseLoc.x - pad, coarseLoc.y - pad,
                        coarseSize.width + 2 * pad, coarseSize.height + 2 * pad);
    fineRegion &= cv::Rect(0, 0, enhanced.cols, enhanced.rows);
    if (fineRegion.width <= 0 || fineRegion.height <= 0)
        fineRegion = cv::Rect(0, 0, enhanced.cols, enhanced.rows);
    cv::Mat fineBin = enhanced(fineRegion);

    cv::Point2f refCenterInCropLocal(ref_contour_center_.x - ref_roi_.x,
                                     ref_contour_center_.y - ref_roi_.y);

    std::vector<double> scaleValues;
    for (double sc = coarseScale - params_.patch_fine_scale_range;
         sc <= coarseScale + params_.patch_fine_scale_range + 1e-6;
         sc += params_.patch_fine_scale_step)
        scaleValues.push_back(sc);

    std::vector<double> angleOffsets;
    for (double da = -params_.patch_fine_angle_range;
         da <= params_.patch_fine_angle_range + 1e-6;
         da += params_.patch_fine_angle_step)
        angleOffsets.push_back(da);

    int nS = (int)scaleValues.size();
    int nA = (int)angleOffsets.size();
    int nTotal = std::max(1, nS * nA);

    std::vector<double> fineScores(nTotal, -1.0);
    std::vector<cv::Point> fineLocs(nTotal);
    std::vector<cv::Point2f> fineCenterOffsets(nTotal);

    cv::parallel_for_(cv::Range(0, nTotal), [&](const cv::Range& range)
    {
        cv::Mat localResult;
        for (int idx = range.start; idx < range.end; idx++)
        {
            int si = idx / nA;
            int ai = idx % nA;
            double sc = scaleValues[si];
            double angle = coarseAngle + angleOffsets[ai];

            cv::Mat scaled;
            cv::resize(ref_gray_crop_, scaled, cv::Size(), sc, sc, cv::INTER_LINEAR);
            if (scaled.cols < 5 || scaled.rows < 5)
                continue;

            cv::Point2f scaledCenterPt(refCenterInCropLocal.x * (float)sc, refCenterInCropLocal.y * (float)sc);

            // Same safe-inscribed-rectangle fix as buildPatchVariants() --
            // see its comment for the full rationale (this is the exact
            // code path that regressed to 89-124s/frame on real hardware
            // before this fix).
            const double kSafeCropFraction = 1.0 / std::sqrt(2.0);
            cv::Size safeSize(std::max(5, (int)std::round(scaled.cols * kSafeCropFraction)),
                              std::max(5, (int)std::round(scaled.rows * kSafeCropFraction)));

            cv::Point2f pivot(scaled.cols / 2.0f, scaled.rows / 2.0f);
            cv::Mat M = cv::getRotationMatrix2D(pivot, angle, 1.0);
            M.at<double>(0, 2) += (safeSize.width / 2.0 - pivot.x);
            M.at<double>(1, 2) += (safeSize.height / 2.0 - pivot.y);

            cv::Mat finalPatch;
            cv::warpAffine(scaled, finalPatch, M, safeSize, cv::INTER_LINEAR, cv::BORDER_REPLICATE);

            cv::Point2f rotatedCenterPt;
            rotatedCenterPt.x = (float)(M.at<double>(0, 0) * scaledCenterPt.x + M.at<double>(0, 1) * scaledCenterPt.y + M.at<double>(0, 2));
            rotatedCenterPt.y = (float)(M.at<double>(1, 0) * scaledCenterPt.x + M.at<double>(1, 1) * scaledCenterPt.y + M.at<double>(1, 2));

            if (finalPatch.cols >= fineBin.cols || finalPatch.rows >= fineBin.rows)
                continue;

            cv::matchTemplate(fineBin, finalPatch, localResult, cv::TM_CCOEFF_NORMED);
            double minVal, maxVal;
            cv::Point minLoc, maxLoc;
            cv::minMaxLoc(localResult, &minVal, &maxVal, &minLoc, &maxLoc);

            fineScores[idx] = maxVal;
            fineLocs[idx] = maxLoc;
            fineCenterOffsets[idx] = rotatedCenterPt; // no crop shift -- see buildPatchVariants()
        }
    });

    double bestScore = coarseBestScore;
    double bestAngle = coarseAngle;
    double bestScale = coarseScale;
    // Matched reference-center point, in enhanced/searchRegion-local coords --
    // starts from the coarse pass's own tracked offset, refined below if
    // the fine pass finds something better.
    cv::Point2f bestCenterInBin((float)(coarseLoc.x + coarseCenterOffset.x),
                                (float)(coarseLoc.y + coarseCenterOffset.y));

    for (int idx = 0; idx < nTotal; idx++)
    {
        if (fineScores[idx] > bestScore)
        {
            int si = idx / nA;
            int ai = idx % nA;
            bestScore = fineScores[idx];
            bestScale = scaleValues[si];
            bestAngle = coarseAngle + angleOffsets[ai];
            bestCenterInBin = cv::Point2f((float)(fineRegion.x + fineLocs[idx].x + fineCenterOffsets[idx].x),
                                          (float)(fineRegion.y + fineLocs[idx].y + fineCenterOffsets[idx].y));
        }
    }

    auto tEnd = std::chrono::high_resolution_clock::now();
    std::cout << "[PATCH_TIMING_DEBUG] variants=" << n
              << " coarseScore=" << coarseBestScore << " fineScore=" << bestScore
              << " angle=" << bestAngle << " scale=" << bestScale
              << " time=" << std::chrono::duration_cast<std::chrono::milliseconds>(tEnd - tStart).count() << "ms"
              << std::endl;

    double scorePercent = std::max(0.0, std::min(100.0, bestScore * 100.0));
    bool accepted = scorePercent >= params_.patch_min_match_score;

    std::cout << "[PATCH_SCORE_DEBUG] score=" << scorePercent
              << " threshold=" << params_.patch_min_match_score
              << " accepted=" << (accepted ? 1 : 0) << std::endl;

    if (!accepted)
        return result;

    if (bestScale < params_.min_scale || bestScale > params_.max_scale)
        return result;

    // centerFull is the point in the FULL test image that corresponds to
    // ref_contour_center_ -- same pivot every other method (AKAZE,
    // CONTOUR) uses, so downstream transformRect()/transformRotatedRect()
    // calls on any confirmed ROI produce consistent results regardless of
    // which method actually found the fixture this frame.
    cv::Point2f centerFull(bestCenterInBin.x + searchRoi.x, bestCenterInBin.y + searchRoi.y);

    // The template that matched is the reference turned by +bestAngle
    // (getRotationMatrix2D's sense), so base -> test is that same turn.
    // It used to be -bestAngle here: the reported angle was right but the
    // matrix -- which moves the ROIs -- turned the other way (a part at 40
    // degrees put the ROIs 80 degrees off).
    cv::Mat M = cv::getRotationMatrix2D(ref_contour_center_, bestAngle, bestScale);
    M.at<double>(0, 2) += (centerFull.x - ref_contour_center_.x);
    M.at<double>(1, 2) += (centerFull.y - ref_contour_center_.y);

    result.found = true;
    result.angle_deg = -bestAngle;   // = atan2(M10, M00), AKAZE's sense
    result.scale = bestScale;
    result.confidence = scorePercent;
    result.matrix = M;

    return result;
}


FixtureTransform FixtureLocator::locateCoarseToFine(const cv::Mat& testImage, const cv::Rect& sRoi) const
{
    FixtureTransform result;

    // ---- Pass 1: cheap, wide, rough ----
    // Full sRoi area, but detected at an aggressive downscale -- just
    // enough to get an approximate fix on where the part is.
    cv::Mat coarseGray = toGray(testImage(sRoi));
    cv::Rect coarseLocalRoi(0, 0, coarseGray.cols, coarseGray.rows);
    FixtureTransform coarse = locateAkaze(coarseGray, coarseLocalRoi, params_.akaze_coarse_prescale);
    if (getenv("CONTOUR_STAGE_TIMING_DEBUG"))
        std::cout << "[AKAZE_CTF_DEBUG] coarse pass: found=" << coarse.found
                  << " conf=" << coarse.confidence << std::endl;
    if (!coarse.found)
        return result; // caller falls back to the normal full-precision single pass over all of sRoi

    // coarse.matrix maps base-image coords -> coarseGray-local coords.
    // Recover the approximate test-image location of the learned ROI's
    // own center, to anchor a small, precise pass-2 window around it.
    cv::Point2f baseCenter((float)ref_roi_.x + ref_roi_.width * 0.5f,
                           (float)ref_roi_.y + ref_roi_.height * 0.5f);
    cv::Point2f approxLocal = transformPoint(coarse, baseCenter);
    cv::Point2f approxFull = approxLocal + cv::Point2f((float)sRoi.x, (float)sRoi.y);

    // ---- Pass 2: precise, small, tight ----
    // Normal akaze_detect_scale (full configured precision), but over a
    // crop sized to the part itself (padded), not the whole original
    // search area -- this is the actual payoff.
    int padX = std::max(60, (int)std::lround(ref_roi_.width * params_.akaze_coarse_to_fine_pad_mult));
    int padY = std::max(60, (int)std::lround(ref_roi_.height * params_.akaze_coarse_to_fine_pad_mult));
    cv::Rect refineRoi((int)approxFull.x - padX, (int)approxFull.y - padY, 2 * padX, 2 * padY);
    refineRoi &= cv::Rect(0, 0, testImage.cols, testImage.rows);
    if (refineRoi.width < 10 || refineRoi.height < 10)
        return result;

    cv::Mat refineGray = toGray(testImage(refineRoi));
    cv::Rect refineLocalRoi(0, 0, refineGray.cols, refineGray.rows);
    FixtureTransform refined = locateAkaze(refineGray, refineLocalRoi); // no override -> normal akaze_detect_scale
    if (!refined.found)
        return result; // rough fix existed but the tight window missed -- let the caller fall back to a full search

    refined.matrix.at<double>(0, 2) += refineRoi.x;
    refined.matrix.at<double>(1, 2) += refineRoi.y;
    return refined;
}


FixtureTransform FixtureLocator::locate(const cv::Mat& testImage, const cv::Rect& searchRoi) const
{
    FixtureTransform result;
    if (!learned_ || testImage.empty())
        return result;

    // PERF: crop to the search ROI BEFORE converting to grayscale, not
    // after. toGray() previously ran on the full testImage every call --
    // paying for a full-frame BGR->gray conversion even though only the
    // (much smaller) searchRoi crop was ever used downstream. cv::Rect
    // sub-views are just a header (no pixel copy), so cropping first is
    // free; the conversion itself is what costs time, and now it only
    // runs over the actual search area.
    cv::Rect sRoi = searchRoi;
    if (sRoi.width <= 0 || sRoi.height <= 0)
        sRoi = cv::Rect(0, 0, testImage.cols, testImage.rows);
    sRoi &= cv::Rect(0, 0, testImage.cols, testImage.rows);

    if (sRoi.width <= 0 || sRoi.height <= 0)
        return result;

    // ADAPTIVE METHOD MEMORY: if CONTOUR was the method that actually
    // worked last time for THIS fixture, try it FIRST and skip AKAZE
    // (both the coarse-to-fine pass below AND the single-pass attempt)
    // entirely. See the header comment on last_successful_method_ for the
    // measured impact and the safety-net behavior on a failed frame.
    cv::Mat grayEarly;
    if (last_successful_method_ == "CONTOUR" && !akaze_has_worked_)
    {
        // REAL GAP FOUND from production data: fixtureLocate stayed ~150ms
        // higher than CONTOUR_ANGLE_SEARCH_TIMING_DEBUG even after the
        // distance-transform fix cut that timer's own cost by 41% -- the
        // gap itself didn't move at all, meaning it was never INSIDE
        // locateContour() to begin with. This toGray() call, run on the
        // full search region BEFORE locateContour() is even entered, was
        // never individually timed. Instrumenting directly instead of
        // guessing again.
        auto tGrayStart = std::chrono::high_resolution_clock::now();
        grayEarly = toGray(testImage(sRoi));
        auto tGrayEnd = std::chrono::high_resolution_clock::now();
        if (getenv("CONTOUR_STAGE_TIMING_DEBUG"))
            std::cout << "[LOCATE_TOGRAY_DEBUG] sRoi=" << sRoi.width << "x" << sRoi.height
                      << " toGray="
                      << std::chrono::duration_cast<std::chrono::milliseconds>(tGrayEnd - tGrayStart).count()
                      << "ms" << std::endl;

        cv::Rect localRoiEarly(0, 0, grayEarly.cols, grayEarly.rows);

        FixtureTransform contourFirst = locateContour(grayEarly, localRoiEarly);

        if (contourFirst.found)
        {
            contourFirst.matrix.at<double>(0, 2) += sRoi.x;
            contourFirst.matrix.at<double>(1, 2) += sRoi.y;
            last_successful_method_ = "CONTOUR";
            return contourFirst;
        }
        // Falls through -- CONTOUR failed this frame despite being the
        // remembered method. grayEarly is reused below (as `gray`)
        // instead of being recomputed.
    }
    else if (last_successful_method_ == "GRADIENT" && !akaze_has_worked_)
    {
        // Same adaptive-skip pattern as CONTOUR above, extended for the
        // new method -- a fixture where GRADIENT is the one that actually
        // works shouldn't keep paying for a full AKAZE attempt every
        // frame either.
        grayEarly = toGray(testImage(sRoi));
        cv::Rect localRoiEarly(0, 0, grayEarly.cols, grayEarly.rows);

        FixtureTransform gradientFirst = locateGradient(grayEarly, localRoiEarly);

        if (gradientFirst.found)
        {
            gradientFirst.matrix.at<double>(0, 2) += sRoi.x;
            gradientFirst.matrix.at<double>(1, 2) += sRoi.y;
            last_successful_method_ = "GRADIENT";
            return gradientFirst;
        }
        // Falls through to the full normal order on failure -- same
        // safety net as CONTOUR's early-exit path.
    }

    // ---- Multi-scale (coarse-to-fine) path: only worth it when the
    // REFINE CROP would actually end up meaningfully smaller than the
    // full search area -- not just when the search area is bigger than
    // the learned ROI (that comparison can be misleading: the learned
    // Fixture ROI is itself the whole part, which can be sizeable, so
    // "1.5x the part's own size" can come out close to the full search
    // area anyway, especially once clamped to image bounds -- in which
    // case two passes cost MORE than one, for nothing). Compute the
    // padded refine-window size the same way locateCoarseToFine() will,
    // BEFORE paying for the coarse pass, and only proceed if it's
    // genuinely smaller (<50% of the search area). Otherwise skip
    // straight to the single pass below -- correct in both directions:
    // never worse than single-pass, only better when it can actually
    // shrink the search.
    if (params_.akaze_coarse_to_fine && ref_roi_.width > 0 && ref_roi_.height > 0)
    {
        int padX = std::max(60, (int)std::lround(ref_roi_.width * params_.akaze_coarse_to_fine_pad_mult));
        int padY = std::max(60, (int)std::lround(ref_roi_.height * params_.akaze_coarse_to_fine_pad_mult));
        double anticipatedRefineArea = (double)(2 * padX) * (double)(2 * padY);

        if (anticipatedRefineArea < 0.5 * (double)sRoi.area())
        {
            FixtureTransform ctf = locateCoarseToFine(testImage, sRoi);
            if (ctf.found)
            {
                last_successful_method_ = "AKAZE"; akaze_has_worked_ = true;
                return ctf;
            }
            // Falls through to the normal single-pass search below on
            // failure -- e.g. pass 1 found nothing, or pass 2's tight
            // window missed. Costs a bit extra on that failure path, but
            // still gets a full, correct attempt rather than giving up.
        }
    }

    cv::Mat gray = !grayEarly.empty() ? grayEarly : toGray(testImage(sRoi));

    // From here on, `gray` IS the cropped region (local coords starting at
    // 0,0) -- pass it as its own full extent, and keep sRoi only for the
    // offset back into full test-image coordinates that locateAkaze() /
    // locateContour() already apply internally.
    cv::Rect localRoi(0, 0, gray.cols, gray.rows);

    // REVERTED (real bug found via user testing): the "run both
    // concurrently" version below always paid for locateContour()'s full
    // cost -- even when AKAZE succeeds and its result is used instead --
    // because contourResult was computed unconditionally before checking
    // akazeResult. That was a reasonable optimization for a dataset where
    // AKAZE usually FAILS (so CONTOUR was needed nearly every frame
    // anyway, and overlapping the two was a real win) -- but it's actively
    // harmful for a dataset where AKAZE usually SUCCEEDS (confirmed
    // directly: a part with clear AKAZE-friendly texture was measured at
    // ~3.8 seconds per frame, entirely explained by CONTOUR's rotation
    // search running every time for a result that was never used). Back to
    // the simple, safe default: try AKAZE first, only pay for CONTOUR if
    // AKAZE actually fails.
    FixtureTransform akazeResult = locateAkaze(gray, localRoi);
    if (akazeResult.found)
    {
        // `gray` is already the crop -- shift the matrix's translation
        // back into full test-image coordinates (locateAkaze computed
        // everything relative to the crop's own 0,0 since we passed
        // localRoi, not the true offset, to avoid a second redundant
        // crop-and-convert).
        akazeResult.matrix.at<double>(0, 2) += sRoi.x;
        akazeResult.matrix.at<double>(1, 2) += sRoi.y;
        last_successful_method_ = "AKAZE"; akaze_has_worked_ = true;
        return akazeResult;
    }

    // GRADIENT: tried after AKAZE, before CONTOUR -- see the Params
    // comment on gradient_use_fallback for why. It's a strict superset of
    // what CONTOUR can discriminate (every edge, not just the outer
    // silhouette, plus direction) at comparable search cost once its own
    // coarse-to-fine pass is in, so there's little reason to try the
    // weaker method first once this exists.
    FixtureTransform gradientResult = locateGradient(gray, localRoi);

    if (gradientResult.found)
    {
        gradientResult.matrix.at<double>(0, 2) += sRoi.x;
        gradientResult.matrix.at<double>(1, 2) += sRoi.y;
        last_successful_method_ = "GRADIENT";
        return gradientResult;
    }

    FixtureTransform contourResult = locateContour(gray, localRoi);

    if (contourResult.found)
    {
        contourResult.matrix.at<double>(0, 2) += sRoi.x;
        contourResult.matrix.at<double>(1, 2) += sRoi.y;
        last_successful_method_ = "CONTOUR";
        return contourResult;
    }

    // PATCH: last-resort fallback, tried after CONTOUR fails (or is
    // disabled by the rotational symmetry guard). Multi-scale/rotation NCC
    // template match against the reference's own pixel pattern -- doesn't
    // need AKAZE's local keypoints or CONTOUR's clean single-silhouette
    // match, so it tolerates the two failure modes that broke both of
    // those on real hardware: a learn ROI that doesn't match what
    // findContours isolates as a standalone shape, and low image contrast
    // that keeps Otsu from cleanly segmenting the part at all.
    if (params_.patch_use_fallback)
    {
        FixtureTransform patchResult = locatePatch(gray, localRoi);
        if (patchResult.found)
        {
            patchResult.matrix.at<double>(0, 2) += sRoi.x;
            patchResult.matrix.at<double>(1, 2) += sRoi.y;
            last_successful_method_ = "PATCH";
            return patchResult;
        }
    }

    return result;
}

FixtureTransform FixtureLocator::locateWith(const std::string& method, const cv::Mat& testImage,
                                            const cv::Rect& searchRoi) const
{
    FixtureTransform result;
    result.method_used = method;
    if (!learned_ || testImage.empty())
        return result;
    // The same crop-then-grey preparation locate() uses.
    cv::Rect sRoi = searchRoi;
    if (sRoi.width <= 0 || sRoi.height <= 0)
        sRoi = cv::Rect(0, 0, testImage.cols, testImage.rows);
    sRoi &= cv::Rect(0, 0, testImage.cols, testImage.rows);
    if (sRoi.width <= 0 || sRoi.height <= 0)
        return result;
    // AKAZE: the same coarse-to-fine shortcut locate() takes, so running the
    // methods one by one (sv_fixture's checked method order) costs no more
    // than the built-in cascade.
    if (method == "AKAZE" && params_.akaze_coarse_to_fine && ref_roi_.width > 0 && ref_roi_.height > 0)
    {
        const int padX = std::max(60, (int)std::lround(ref_roi_.width * params_.akaze_coarse_to_fine_pad_mult));
        const int padY = std::max(60, (int)std::lround(ref_roi_.height * params_.akaze_coarse_to_fine_pad_mult));
        if ((double)(2 * padX) * (double)(2 * padY) < 0.5 * (double)sRoi.area())
        {
            FixtureTransform ctf = locateCoarseToFine(testImage, sRoi);
            if (ctf.found)
            {
                ctf.method_used = "AKAZE";
                return ctf;
            }
        }
    }
    const cv::Mat gray = toGray(testImage(sRoi));
    const cv::Rect localRoi(0, 0, gray.cols, gray.rows);

    if (method == "AKAZE")         result = locateAkaze(gray, localRoi);
    else if (method == "CONTOUR")  result = locateContour(gray, localRoi);
    else if (method == "GRADIENT") result = locateGradient(gray, localRoi);
    else if (method == "PATCH")    result = params_.patch_use_fallback ? locatePatch(gray, localRoi) : result;
    if (result.found && !result.matrix.empty()) {
        result.matrix.at<double>(0, 2) += sRoi.x;
        result.matrix.at<double>(1, 2) += sRoi.y;
    }
    return result;
}

bool FixtureLocator::contourDisabledAsSymmetric() const
{
    return ref_contour_rotationally_symmetric_ && !params_.contour_allow_symmetric;
}


cv::Point2f FixtureLocator::transformPoint(const FixtureTransform& t, const cv::Point2f& basePt)
{
    if (!t.found || t.matrix.empty())
        return basePt;

    double x = t.matrix.at<double>(0, 0) * basePt.x + t.matrix.at<double>(0, 1) * basePt.y + t.matrix.at<double>(0, 2);
    double y = t.matrix.at<double>(1, 0) * basePt.x + t.matrix.at<double>(1, 1) * basePt.y + t.matrix.at<double>(1, 2);

    return cv::Point2f((float)x, (float)y);
}


std::vector<cv::Point2f> FixtureLocator::transformPoints(const FixtureTransform& t, const std::vector<cv::Point2f>& basePts)
{
    std::vector<cv::Point2f> out;
    out.reserve(basePts.size());
    for (auto& p : basePts)
        out.push_back(transformPoint(t, p));
    return out;
}


cv::RotatedRect FixtureLocator::transformRect(const FixtureTransform& t, const cv::Rect& baseRect)
{
    if (!t.found)
        return cv::RotatedRect(cv::Point2f((float)baseRect.x + baseRect.width * 0.5f,
                                           (float)baseRect.y + baseRect.height * 0.5f),
                               cv::Size2f((float)baseRect.width, (float)baseRect.height), 0.0f);

    cv::Point2f baseCenter((float)baseRect.x + baseRect.width * 0.5f,
                           (float)baseRect.y + baseRect.height * 0.5f);
    cv::Point2f testCenter = transformPoint(t, baseCenter);

    cv::Size2f testSize((float)(baseRect.width * t.scale), (float)(baseRect.height * t.scale));

    return cv::RotatedRect(testCenter, testSize, (float)t.angle_deg);
}


cv::RotatedRect FixtureLocator::transformRotatedRect(const FixtureTransform& t, const cv::RotatedRect& baseRect)
{
    if (!t.found)
        return baseRect;

    cv::Point2f testCenter = transformPoint(t, baseRect.center);
    cv::Size2f testSize((float)(baseRect.size.width * t.scale), (float)(baseRect.size.height * t.scale));
    float testAngle = baseRect.angle + (float)t.angle_deg;

    return cv::RotatedRect(testCenter, testSize, testAngle);
}


FixtureTransform FixtureLocator::flipTransform180(const FixtureTransform& t) const
{
    FixtureTransform out;
    if (!t.found || t.matrix.empty())
        return out;

    // Where ref_contour_center_ actually landed under the found transform
    // -- this is the real-world pivot point we need to preserve. Reusing
    // transformPoint() rather than re-deriving it keeps this consistent
    // with every other place in the codebase that reads a found
    // transform's position.
    cv::Point2f centerFull = transformPoint(t, ref_contour_center_);

    // The same pose turned 180 degrees about that pivot: compose the turn with
    // the found matrix, so it is right whichever method (and angle sign) found it.
    cv::Mat M;
    t.matrix.convertTo(M, CV_64F);
    M = M.clone();
    for (int c = 0; c < 3; ++c) { M.at<double>(0, c) = -M.at<double>(0, c); M.at<double>(1, c) = -M.at<double>(1, c); }
    M.at<double>(0, 2) += 2.0 * centerFull.x;
    M.at<double>(1, 2) += 2.0 * centerFull.y;
    const double flippedAngleDeg = std::atan2(M.at<double>(1, 0), M.at<double>(0, 0)) * 180.0 / CV_PI;

    out.found = true;
    out.angle_deg = flippedAngleDeg;
    out.scale = t.scale;
    out.confidence = t.confidence; // caller re-scores via the real tiebreak signal, this is just a starting label
    out.matrix = M;
    out.method_used = t.method_used + "+flip180";
    return out;
}


bool FixtureLocator::save(const std::string& path) const
{
    if (!learned_)
        return false;

    cv::FileStorage fs(path, cv::FileStorage::WRITE);
    if (!fs.isOpened())
        return false;

    fs << "ref_roi" << ref_roi_;
    fs << "akaze_keypoints" << akaze_keypoints_;
    fs << "akaze_descriptors" << akaze_descriptors_;
    fs << "ref_contour" << ref_contour_;
    fs << "ref_contour_area" << ref_contour_area_;
    fs << "ref_contour_center" << ref_contour_center_;
    fs << "ref_orientation_crop" << ref_orientation_crop_;
    fs << "ref_gray_crop" << ref_gray_crop_;

    fs << "p_akaze_threshold" << params_.akaze_threshold;
    fs << "p_akaze_ratio_test" << (double)params_.akaze_ratio_test;
    fs << "p_akaze_min_inliers" << params_.akaze_min_inliers;
    fs << "p_akaze_min_inlier_ratio" << params_.akaze_min_inlier_ratio;
    fs << "p_akaze_octaves" << params_.akaze_octaves;
    fs << "p_akaze_octave_layers" << params_.akaze_octave_layers;
    fs << "p_akaze_detect_scale" << params_.akaze_detect_scale;
    fs << "p_akaze_coarse_to_fine" << (int)(params_.akaze_coarse_to_fine ? 1 : 0);
    fs << "p_akaze_coarse_to_fine_area_ratio" << params_.akaze_coarse_to_fine_area_ratio;
    fs << "p_akaze_coarse_prescale" << params_.akaze_coarse_prescale;
    fs << "p_akaze_coarse_to_fine_pad_mult" << params_.akaze_coarse_to_fine_pad_mult;
    fs << "p_contour_angle_coarse_step" << params_.contour_angle_coarse_step;
    fs << "p_contour_angle_fine_range" << params_.contour_angle_fine_range;
    fs << "p_contour_angle_fine_step" << params_.contour_angle_fine_step;
    fs << "p_contour_min_match_score" << params_.contour_min_match_score;
    fs << "p_contour_threshold_val" << params_.contour_threshold_val;
    fs << "p_contour_morph_close_kernel_size" << params_.contour_morph_close_kernel_size;
    fs << "p_min_scale" << params_.min_scale;
    fs << "p_max_scale" << params_.max_scale;
    fs << "p_contour_use_chamfer_angle_search" << (int)(params_.contour_use_chamfer_angle_search ? 1 : 0);
    fs << "p_contour_chamfer_max_dist_px" << params_.contour_chamfer_max_dist_px;
    fs << "p_contour_chamfer_sample_points" << params_.contour_chamfer_sample_points;
    fs << "p_contour_curvature_weight" << params_.contour_curvature_weight;
    fs << "p_contour_angle_search_range_deg" << params_.contour_angle_search_range_deg;

    // NEW in this revision (GRADIENT method) -- persisted immediately,
    // not "re-tested and hoped-for" (see PATCH's own save/load bug note
    // just below for why that lesson is being applied proactively here).
    fs << "p_gradient_use_fallback" << (int)(params_.gradient_use_fallback ? 1 : 0);
    fs << "p_gradient_angle_search_range_deg" << params_.gradient_angle_search_range_deg;
    fs << "p_gradient_min_match_score" << params_.gradient_min_match_score;

    // BUG FOUND VIA TESTING: none of these were being persisted at all --
    // a saved fixture with patch_use_fallback explicitly enabled would
    // silently revert to the (now-default-off) value on load(), with
    // locatePatch() never even being attempted for the reloaded instance
    // despite cached_patch_variants_ being correctly rebuilt. Caught by
    // patch_gray_roundtrip's save/load test failing outright.
    fs << "p_patch_use_fallback" << (int)(params_.patch_use_fallback ? 1 : 0);
    fs << "p_patch_coarse_angle_step" << params_.patch_coarse_angle_step;
    fs << "p_patch_angle_search_range_deg" << params_.patch_angle_search_range_deg;
    fs << "p_patch_scale_min" << params_.patch_scale_min;
    fs << "p_patch_scale_max" << params_.patch_scale_max;
    fs << "p_patch_coarse_scale_step" << params_.patch_coarse_scale_step;
    fs << "p_patch_fine_angle_range" << params_.patch_fine_angle_range;
    fs << "p_patch_fine_angle_step" << params_.patch_fine_angle_step;
    fs << "p_patch_fine_scale_range" << params_.patch_fine_scale_range;
    fs << "p_patch_fine_scale_step" << params_.patch_fine_scale_step;
    fs << "p_patch_min_match_score" << params_.patch_min_match_score;
    fs << "p_patch_use_pyramid" << (int)(params_.patch_use_pyramid ? 1 : 0);
    fs << "p_patch_pyramid_scale" << params_.patch_pyramid_scale;
    fs << "p_patch_clahe_clip_limit" << params_.patch_clahe_clip_limit;
    fs << "p_patch_clahe_tile_size" << params_.patch_clahe_tile_size;

    fs.release();
    return true;
}


bool FixtureLocator::load(const std::string& path)
{
    cv::FileStorage fs(path, cv::FileStorage::READ);
    if (!fs.isOpened())
        return false;

    fs["ref_roi"] >> ref_roi_;
    fs["akaze_keypoints"] >> akaze_keypoints_;
    fs["akaze_descriptors"] >> akaze_descriptors_;
    fs["ref_contour"] >> ref_contour_;
    fs["ref_contour_area"] >> ref_contour_area_;
    fs["ref_contour_center"] >> ref_contour_center_;
    fs["ref_orientation_crop"] >> ref_orientation_crop_;
    if (!fs["ref_gray_crop"].empty())
        fs["ref_gray_crop"] >> ref_gray_crop_;

    double ratioTmp = params_.akaze_ratio_test;
    fs["p_akaze_threshold"] >> params_.akaze_threshold;
    fs["p_akaze_ratio_test"] >> ratioTmp;
    params_.akaze_ratio_test = (float)ratioTmp;
    fs["p_akaze_min_inliers"] >> params_.akaze_min_inliers;
    fs["p_akaze_min_inlier_ratio"] >> params_.akaze_min_inlier_ratio;
    // New in this revision -- guard so older saved .yml files (without
    // these keys) still load cleanly instead of leaving params_ zeroed.
    if (!fs["p_akaze_octaves"].empty())
        fs["p_akaze_octaves"] >> params_.akaze_octaves;
    if (!fs["p_akaze_octave_layers"].empty())
        fs["p_akaze_octave_layers"] >> params_.akaze_octave_layers;
    if (!fs["p_akaze_detect_scale"].empty())
        fs["p_akaze_detect_scale"] >> params_.akaze_detect_scale;
    if (!fs["p_akaze_coarse_to_fine"].empty())
    {
        int v = 1;
        fs["p_akaze_coarse_to_fine"] >> v;
        params_.akaze_coarse_to_fine = (v != 0);
    }
    if (!fs["p_akaze_coarse_to_fine_area_ratio"].empty())
        fs["p_akaze_coarse_to_fine_area_ratio"] >> params_.akaze_coarse_to_fine_area_ratio;
    if (!fs["p_akaze_coarse_prescale"].empty())
        fs["p_akaze_coarse_prescale"] >> params_.akaze_coarse_prescale;
    if (!fs["p_akaze_coarse_to_fine_pad_mult"].empty())
        fs["p_akaze_coarse_to_fine_pad_mult"] >> params_.akaze_coarse_to_fine_pad_mult;
    fs["p_contour_angle_coarse_step"] >> params_.contour_angle_coarse_step;
    fs["p_contour_angle_fine_range"] >> params_.contour_angle_fine_range;
    fs["p_contour_angle_fine_step"] >> params_.contour_angle_fine_step;
    fs["p_contour_min_match_score"] >> params_.contour_min_match_score;
    if (!fs["p_contour_threshold_val"].empty())
        fs["p_contour_threshold_val"] >> params_.contour_threshold_val;
    if (!fs["p_contour_morph_close_kernel_size"].empty())
        fs["p_contour_morph_close_kernel_size"] >> params_.contour_morph_close_kernel_size;
    fs["p_min_scale"] >> params_.min_scale;
    fs["p_max_scale"] >> params_.max_scale;
    if (!fs["p_contour_use_chamfer_angle_search"].empty())
    {
        int v = 1;
        fs["p_contour_use_chamfer_angle_search"] >> v;
        params_.contour_use_chamfer_angle_search = (v != 0);
    }
    if (!fs["p_contour_chamfer_max_dist_px"].empty())
        fs["p_contour_chamfer_max_dist_px"] >> params_.contour_chamfer_max_dist_px;
    if (!fs["p_contour_chamfer_sample_points"].empty())
        fs["p_contour_chamfer_sample_points"] >> params_.contour_chamfer_sample_points;
    if (!fs["p_contour_curvature_weight"].empty())
        fs["p_contour_curvature_weight"] >> params_.contour_curvature_weight;
    if (!fs["p_contour_angle_search_range_deg"].empty())
        fs["p_contour_angle_search_range_deg"] >> params_.contour_angle_search_range_deg;

    if (!fs["p_gradient_use_fallback"].empty())
    {
        int v = 1;
        fs["p_gradient_use_fallback"] >> v;
        params_.gradient_use_fallback = (v != 0);
    }
    if (!fs["p_gradient_angle_search_range_deg"].empty())
        fs["p_gradient_angle_search_range_deg"] >> params_.gradient_angle_search_range_deg;
    if (!fs["p_gradient_min_match_score"].empty())
        fs["p_gradient_min_match_score"] >> params_.gradient_min_match_score;

    // Matching save()'s addition -- guarded the same way as the other
    // "new in this revision" keys above, so an older saved .yml without
    // these still loads cleanly (falling back to the struct defaults).
    if (!fs["p_patch_use_fallback"].empty())
    {
        int v = 0;
        fs["p_patch_use_fallback"] >> v;
        params_.patch_use_fallback = (v != 0);
    }
    if (!fs["p_patch_coarse_angle_step"].empty())
        fs["p_patch_coarse_angle_step"] >> params_.patch_coarse_angle_step;
    if (!fs["p_patch_angle_search_range_deg"].empty())
        fs["p_patch_angle_search_range_deg"] >> params_.patch_angle_search_range_deg;
    if (!fs["p_patch_scale_min"].empty())
        fs["p_patch_scale_min"] >> params_.patch_scale_min;
    if (!fs["p_patch_scale_max"].empty())
        fs["p_patch_scale_max"] >> params_.patch_scale_max;
    if (!fs["p_patch_coarse_scale_step"].empty())
        fs["p_patch_coarse_scale_step"] >> params_.patch_coarse_scale_step;
    if (!fs["p_patch_fine_angle_range"].empty())
        fs["p_patch_fine_angle_range"] >> params_.patch_fine_angle_range;
    if (!fs["p_patch_fine_angle_step"].empty())
        fs["p_patch_fine_angle_step"] >> params_.patch_fine_angle_step;
    if (!fs["p_patch_fine_scale_range"].empty())
        fs["p_patch_fine_scale_range"] >> params_.patch_fine_scale_range;
    if (!fs["p_patch_fine_scale_step"].empty())
        fs["p_patch_fine_scale_step"] >> params_.patch_fine_scale_step;
    if (!fs["p_patch_min_match_score"].empty())
        fs["p_patch_min_match_score"] >> params_.patch_min_match_score;
    if (!fs["p_patch_use_pyramid"].empty())
    {
        int v = 1;
        fs["p_patch_use_pyramid"] >> v;
        params_.patch_use_pyramid = (v != 0);
    }
    if (!fs["p_patch_pyramid_scale"].empty())
        fs["p_patch_pyramid_scale"] >> params_.patch_pyramid_scale;
    if (!fs["p_patch_clahe_clip_limit"].empty())
        fs["p_patch_clahe_clip_limit"] >> params_.patch_clahe_clip_limit;
    if (!fs["p_patch_clahe_tile_size"].empty())
        fs["p_patch_clahe_tile_size"] >> params_.patch_clahe_tile_size;

    rebuildChamferPoints();
    detectRotationalSymmetry();
    buildPatchVariants();
    buildGradientModel();

    fs.release();

    learned_ = (!akaze_descriptors_.empty() && akaze_keypoints_.size() >= 4) ||
               (!ref_contour_.empty()) ||
               (!cached_patch_variants_.empty()) ||
               (!ref_gradient_points_.empty());

    return learned_;
}


cv::Mat FixtureLocator::contourBinary(const cv::Mat& roiGray, int thresholdVal, int morphKernel)
{
    cv::Mat bin;
    if (roiGray.empty()) return bin;
    thresholdWithOverride(roiGray, bin, thresholdVal);
    const int k = std::max(1, morphKernel);
    cv::Mat kernel = cv::getStructuringElement(cv::MORPH_RECT, cv::Size(k, k));
    cv::morphologyEx(bin, bin, cv::MORPH_CLOSE, kernel, cv::Point(-1, -1), 1);
    return bin;
}
