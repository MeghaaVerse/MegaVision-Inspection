#include "CodeRegionProposer.h"
#include <algorithm>
#include <thread>
#include <vector>

std::vector<CodeRegionProposer::Candidate>
CodeRegionProposer::proposeRegions(const cv::Mat& grayFullRes, const Params& params)
{
    std::vector<Candidate> out;
    if (grayFullRes.empty()) return out;

    // 1. Downscale for analysis only; decode later still crops full-res.
    // See header comment: analysisMaxDim=2400 is a measured floor, not a
    // speed/accuracy dial to be turned freely -- below ~1200 this
    // technique finds ZERO candidates on a real test image, not degraded
    // ones, because the bar-pitch signal it depends on is gone entirely.
    double scale = 1.0;
    cv::Mat analysisImg = grayFullRes;
    int longSide = std::max(grayFullRes.cols, grayFullRes.rows);
    if (longSide > params.analysisMaxDim) {
        scale = static_cast<double>(params.analysisMaxDim) / longSide;
        cv::resize(grayFullRes, analysisImg, cv::Size(), scale, scale, cv::INTER_AREA);
    }

    // 2. Local intensity variance via box filter: var = E[x^2] - E[x]^2.
    // NOT gradient magnitude -- see header comment on why that failed
    // against a real image (screw terminals / housing seams are just as
    // gradient-dense as a barcode). Variance at a window sized to the bar
    // pitch is what actually separates them: a barcode's fine, tight-pitch
    // bars keep variance high and SOLID across the whole label; a screw or
    // seam is only high-variance right at its own thin edge.
    //
    // PERF FIX (2026-09-08): this step (convertTo + 2x blur + multiply +
    // subtract + sqrt) is genuinely LOCAL per-pixel math -- each output
    // pixel only depends on a varianceWindow-sized neighborhood, no
    // whole-image dependency -- so it's split across horizontal strips,
    // each computed on its own thread, with enough padding on each strip
    // to make every pixel's box-filter neighborhood fully available
    // (no edge-effect discrepancy vs the single-threaded version). Each
    // thread writes only its own disjoint row-range of the shared output
    // matrix (via a sub-matrix view) -- never overlapping writes, and the
    // only shared reads are the immutable analysisImg, safe for
    // concurrent access. Deliberately does NOT parallelize normalize/
    // threshold/morphology/connectedComponents below -- normalize with
    // NORM_MINMAX depends on the image's GLOBAL min/max (tiling it would
    // give each strip a different, inconsistent brightness scale, which
    // could shift the Otsu threshold's behavior at strip boundaries --
    // exactly the kind of accuracy risk this project spent hours chasing
    // down already) and connectedComponents needs whole-image context by
    // definition. Those stay single-threaded and byte-identical to the
    // already-validated behavior.
    cv::Mat stdDev(analysisImg.size(), CV_32F);
    {
        unsigned int hwThreads = std::thread::hardware_concurrency();
        if (hwThreads == 0) hwThreads = 4;
        int numStrips = static_cast<int>(std::min<unsigned int>(hwThreads, 4));
        numStrips = std::max(1, std::min(numStrips, analysisImg.rows));

        // Padding: box filter window needs (window-1)/2 extra rows on each
        // side of a strip for every pixel in the strip's OWN range to see
        // its full neighborhood, same as the single-threaded version would
        // have. A little extra margin beyond the strict minimum costs
        // nothing meaningful (recomputing a handful of extra rows) and
        // guards against any off-by-one in this reasoning.
        int pad = params.varianceWindow; // generous: window/2 would be the strict minimum
        cv::Size winSize(params.varianceWindow, params.varianceWindow);

        int stripHeight = (analysisImg.rows + numStrips - 1) / numStrips;
        std::vector<std::thread> stripWorkers;
        for (int s = 0; s < numStrips; s++) {
            int rowStart = s * stripHeight;
            int rowEnd = std::min(analysisImg.rows, rowStart + stripHeight);
            if (rowStart >= rowEnd) continue;

            int padStart = std::max(0, rowStart - pad);
            int padEnd = std::min(analysisImg.rows, rowEnd + pad);

            stripWorkers.emplace_back([&analysisImg, &stdDev, winSize,
                                        rowStart, rowEnd, padStart, padEnd]() {
                // Read a padded strip (read-only view into the shared
                // input -- safe, concurrent reads of overlapping regions
                // across threads are fine, only writes must stay disjoint).
                cv::Mat paddedStrip = analysisImg(cv::Range(padStart, padEnd), cv::Range::all());
                cv::Mat stripF;
                paddedStrip.convertTo(stripF, CV_32F);

                cv::Mat mean, meanSq, sq;
                cv::blur(stripF, mean, winSize);
                cv::multiply(stripF, stripF, sq);
                cv::blur(sq, meanSq, winSize);
                cv::Mat variance = meanSq - mean.mul(mean);
                cv::max(variance, 0.0, variance);
                cv::Mat stripStdDev;
                cv::sqrt(variance, stripStdDev);

                // Copy only this strip's CORE (unpadded) rows into their
                // correct absolute position in the shared output -- each
                // thread's target rows [rowStart, rowEnd) are disjoint
                // from every other thread's, so this write is safe with
                // no synchronization needed.
                int coreOffsetInStrip = rowStart - padStart;
                cv::Mat coreRows = stripStdDev(cv::Range(coreOffsetInStrip,
                                                          coreOffsetInStrip + (rowEnd - rowStart)),
                                                cv::Range::all());
                cv::Mat dest = stdDev(cv::Range(rowStart, rowEnd), cv::Range::all());
                coreRows.copyTo(dest);
            });
        }
        for (auto& t : stripWorkers) t.join();
    }
    cv::Mat stdDev8;
    cv::normalize(stdDev, stdDev8, 0, 255, cv::NORM_MINMAX, CV_8U);

    // 3. Otsu threshold -- per-image split, matching this codebase's
    // existing Phase 1 convention, rather than a fixed magic number.
    cv::Mat mask;
    cv::threshold(stdDev8, mask, 0, 255, cv::THRESH_BINARY | cv::THRESH_OTSU);

    // 4. OPEN first (large kernel) to erode away thin, sparse edge traces
    // from screws/seams -- confirmed by direct sweep that smaller open
    // kernels let those survive as false-positive candidates. THEN close
    // (smaller kernel) to re-solidify the surviving barcode blob for
    // clean connected-component extraction. Order matters here: opening
    // before closing is what actually kills the thin traces; closing
    // first would just bridge them into the same problem the old
    // gradient-magnitude approach had.
    cv::Mat openK = cv::getStructuringElement(cv::MORPH_RECT,
                        cv::Size(params.openKernel, params.openKernel));
    cv::morphologyEx(mask, mask, cv::MORPH_OPEN, openK);
    cv::Mat closeK = cv::getStructuringElement(cv::MORPH_RECT,
                         cv::Size(params.closeKernel, params.closeKernel));
    cv::morphologyEx(mask, mask, cv::MORPH_CLOSE, closeK);

    // 5. Connected components -> candidate boxes, in ANALYSIS resolution.
    cv::Mat labels, stats, centroids;
    int n = cv::connectedComponentsWithStats(mask, labels, stats, centroids, 8);
    double analysisArea = static_cast<double>(analysisImg.cols) * analysisImg.rows;
    double minArea = params.minAreaFraction * analysisArea;
    double maxArea = params.maxAreaFraction * analysisArea;

    std::vector<cv::Rect> boxesAnalysisRes;
    for (int i = 1; i < n; i++) { // label 0 = background
        double area = stats.at<int>(i, cv::CC_STAT_AREA);
        if (area < minArea || area > maxArea) continue;
        boxesAnalysisRes.emplace_back(stats.at<int>(i, cv::CC_STAT_LEFT),
                                       stats.at<int>(i, cv::CC_STAT_TOP),
                                       stats.at<int>(i, cv::CC_STAT_WIDTH),
                                       stats.at<int>(i, cv::CC_STAT_HEIGHT));
    }

    // 6. Merge candidates close/overlapping in analysis space (safety net
    // for 2D codes that could fragment into 2+ blobs -- not exercised by
    // the 1D-barcode validation, where every candidate was already one
    // clean component).
    boxesAnalysisRes = mergeOverlapping(boxesAnalysisRes, params.mergeDistanceFraction);

    // BUGFIX (found 2026-09-07 during real-hardware timing investigation,
    // before it was reproduced -- code-review finding, not yet confirmed
    // against a debug overlay): mergeOverlapping can chain-combine several
    // individually-valid-sized components into one much larger box --
    // e.g. a housing-seam trace bridging two nearby components pulls them
    // together, and the merge loop keeps absorbing anything that then
    // overlaps the growing box. The maxArea filter above runs BEFORE this
    // merge step, so a merged box was never re-checked against it -- it
    // could end up spanning a huge region undetected. That then feeds the
    // "2x upscale + binary" decode variant, which does a full-resolution
    // cv::resize on whatever crop it's handed; on an oversized merged
    // candidate that's a large, genuinely slow operation, and directly
    // explains why real-hardware total time blew up (61s) even though
    // Phase 3's own localization stayed fast (279ms) and the earlier
    // DataMatrix bug was already removed. Re-filtering by the SAME
    // maxArea here, after merging, drops anything that grew past it --
    // a merged blob that big is essentially never a single real code
    // anyway.
    {
        std::vector<cv::Rect> sizeCheckedBoxes;
        for (const auto& r : boxesAnalysisRes) {
            double mergedArea = static_cast<double>(r.width) * r.height;
            if (mergedArea > maxArea) continue;
            sizeCheckedBoxes.push_back(r);
        }
        boxesAnalysisRes = sizeCheckedBoxes;
    }

    // 7. Scale back to full resolution and pad for the decoder's quiet-zone
    // requirement.
    for (auto& r : boxesAnalysisRes) {
        cv::Rect full(static_cast<int>(r.x / scale), static_cast<int>(r.y / scale),
                       static_cast<int>(r.width / scale), static_cast<int>(r.height / scale));

        int padX = std::max(params.minPaddingPx, static_cast<int>(full.width * params.paddingFraction));
        int padY = std::max(params.minPaddingPx, static_cast<int>(full.height * params.paddingFraction));
        int x0 = std::max(0, full.x - padX);
        int y0 = std::max(0, full.y - padY);
        int x1 = std::min(grayFullRes.cols, full.x + full.width + padX);
        int y1 = std::min(grayFullRes.rows, full.y + full.height + padY);
        if (x1 <= x0 || y1 <= y0) continue;

        Candidate c;
        c.box = cv::Rect(x0, y0, x1 - x0, y1 - y0);
        out.push_back(c);
    }

    return out;
}

std::vector<cv::Rect> CodeRegionProposer::mergeOverlapping(std::vector<cv::Rect> boxes,
                                                             double mergeDistanceFraction)
{
    bool mergedAny = true;
    while (mergedAny) {
        mergedAny = false;
        for (size_t i = 0; i < boxes.size() && !mergedAny; i++) {
            for (size_t j = i + 1; j < boxes.size(); j++) {
                double smallerDim = std::min(std::min(boxes[i].width, boxes[i].height),
                                              std::min(boxes[j].width, boxes[j].height));
                int margin = static_cast<int>(smallerDim * mergeDistanceFraction);
                cv::Rect expanded = boxes[i];
                expanded.x -= margin;
                expanded.y -= margin;
                expanded.width += margin * 2;
                expanded.height += margin * 2;
                if ((expanded & boxes[j]).area() > 0) {
                    boxes[i] = boxes[i] | boxes[j];
                    boxes.erase(boxes.begin() + j);
                    mergedAny = true;
                    break;
                }
            }
        }
    }
    return boxes;
}
