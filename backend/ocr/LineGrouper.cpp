#include "LineGrouper.h"

#include <algorithm>
#include <chrono>
#include <cmath>

namespace linegroup {

const char *whyName(Why w)
{
    switch (w) {
    case Why::Ok:            return "ok";
    case Why::EmptyInput:    return "empty input";
    case Why::NoComponents:  return "nothing component-shaped in the region";
    case Why::NoLine:        return "no group of components forms a line";
    case Why::TextTooSmall:  return "the characters are too small to resolve";
    case Why::RegionTooLarge: return "the region is far larger than a line of text";
    }
    return "?";
}

namespace {

double medianOf(std::vector<double> v)
{
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

/*
 * The median weighted by ink, not by component count.
 *
 * A plain median asks "what is the middle component?", which is the wrong
 * question when most components are noise. Measured: upscaling a textured scene
 * produced 896 components of which 859 were specks six pixels or smaller. The
 * median height came out at 4 px, every real character was then more than three
 * times that and was thrown away as structure, and a scene that read perfectly
 * at 1x produced sixteen fragments at 2x.
 *
 * Weighting by area asks instead "where is half the ink?", and ink is what the
 * characters have and the specks do not: 859 specks of a few pixels each carry
 * less ink than one character.
 *
 * But plain area weighting fails at the other end, and did: one disc outline
 * carries more ink than every character together, so the median became the
 * DISC -- 521 px where the characters are 24 -- and then every character was
 * too small instead of too big. Count-median is swamped by many tiny things;
 * area-median by one enormous thing.
 *
 * So no single component may be worth more than a fixed share of the total.
 * The disc still counts, it simply cannot outvote the marking on its own, and
 * the population that actually decides is the one with both numbers and
 * substance -- which is the characters.
 */
double inkWeightedMedian(std::vector<std::pair<double, double>> valueAndArea,
                         double maxShare = 0.10)
{
    if (valueAndArea.empty()) return 0.0;
    std::sort(valueAndArea.begin(), valueAndArea.end(),
              [](const std::pair<double, double> &a, const std::pair<double, double> &b) {
                  return a.first < b.first;
              });
    double raw = 0;
    for (const auto &p : valueAndArea) raw += p.second;
    /* no one component outvotes the rest */
    const double cap = raw * maxShare;
    for (auto &p : valueAndArea) p.second = std::min(p.second, cap);

    double total = 0;
    for (const auto &p : valueAndArea) total += p.second;
    if (total <= 0) return valueAndArea[valueAndArea.size() / 2].first;
    double run = 0;
    for (const auto &p : valueAndArea) {
        run += p.second;
        if (run >= total * 0.5) return p.first;
    }
    return valueAndArea.back().first;
}

/* Spread as a fraction of the middle, robust to one odd member. */
double spreadOf(std::vector<double> v)
{
    if (v.size() < 2) return 0.0;
    std::sort(v.begin(), v.end());
    const double med = v[v.size() / 2];
    if (med <= 1e-9) return 0.0;
    std::vector<double> dev;
    for (double x : v) dev.push_back(std::fabs(x - med));
    std::sort(dev.begin(), dev.end());
    return dev[dev.size() / 2] / med;
}

double verticalOverlap(const cv::Rect &a, const cv::Rect &b)
{
    const int top = std::max(a.y, b.y);
    const int bot = std::min(a.y + a.height, b.y + b.height);
    const int over = bot - top;
    if (over <= 0) return 0.0;
    return double(over) / double(std::min(a.height, b.height));
}

} // namespace

cv::Mat inkOf(const cv::Mat &grey, double backgroundStrokes)
{
    if (grey.empty()) return cv::Mat();
    cv::Mat g = grey;
    if (g.channels() == 3) cv::cvtColor(g, g, cv::COLOR_BGR2GRAY);
    else if (g.channels() == 4) cv::cvtColor(g, g, cv::COLOR_BGRA2GRAY);

    /*
     * A wide blur done the cheap way: shrink, blur a little, grow back.
     *
     * Blurring at full size with a kernel of several hundred pixels cost
     * SIXTY-EIGHT SECONDS on one frame -- the cost of a Gaussian grows with its
     * kernel, and a background estimate needs a very wide one. Downscaling
     * first makes the same low-pass cost almost nothing, and a background has
     * no fine detail to lose by definition.
     */
    /*
     * The background, by a BOX filter rather than a Gaussian.
     *
     * A Gaussian costs more the wider it gets, and a background estimate needs
     * a very wide one: at full size it reached SIXTY-EIGHT SECONDS on one
     * frame. Shrinking the image first made it cheap but changed the answer --
     * measured, it cost half the readings -- so the approximation was not free.
     *
     * A box filter is computed by running sums and costs the same whatever its
     * width, so this is exact at its own definition and fast at any kernel. A
     * box is a cruder low-pass than a Gaussian, which matters for an image and
     * does not for an illumination estimate: that is smooth by nature, and what
     * is subtracted from it is thresholded immediately afterwards.
     */
    /*
     * The background, by THREE successive box filters.
     *
     * The estimate's fidelity turned out to matter, which was not obvious.
     * Measured on the development frames, with everything else identical:
     *
     *   exact Gaussian      6 readings, best quality -- and 68 SECONDS on a frame
     *   shrink-blur-grow    3 readings, and the answer changed: half were lost
     *   one box filter      3 readings, fragments, but fast
     *
     * So a cheap approximation is not free: it is a different background, and a
     * different background is a different threshold. Three box filters in
     * succession converge on a Gaussian -- the standard result -- while each is
     * computed by running sums and so costs the same at any width. That buys
     * the Gaussian's shape at the box filter's price.
     */
    auto background = [](const cv::Mat &src, int kernel) {
        const int k = std::max(3, (kernel / 3) | 1);
        cv::Mat bg = src, tmp;
        for (int pass = 0; pass < 3; ++pass) {
            cv::blur(bg, tmp, cv::Size(k, k), cv::Point(-1, -1), cv::BORDER_REPLICATE);
            bg = tmp.clone();
        }
        return bg;
    };

    auto threshold = [&](const cv::Mat &src, int kernel) {
        cv::Mat diff, flat, bin;
        if (kernel > 1) {
            const cv::Mat bg = background(src, kernel);
            cv::subtract(src, bg, diff, cv::noArray(), CV_16S);
            diff.convertTo(flat, CV_8U, 1.0, 128.0);
        } else {
            flat = src;
        }
        cv::threshold(flat, bin, 0, 255, cv::THRESH_BINARY | cv::THRESH_OTSU);
        if (cv::countNonZero(bin) > int(bin.total()) / 2) cv::bitwise_not(bin, bin);
        return bin;
    };

    /*
     * First pass with a deliberately LARGE kernel. It can only take out
     * illumination -- far too wide to hollow a stroke -- so whatever survives
     * is marking, and its thickness is a safe estimate of the stroke.
     */
    const int wide = std::max(31, (std::max(g.rows, g.cols) / 2) | 1);
    const cv::Mat rough = threshold(g, wide);
    if (cv::countNonZero(rough) < 8) return rough;

    cv::Mat dist;
    cv::distanceTransform(rough, dist, cv::DIST_L2, 3);
    const double stroke = std::max(1.0, 2.0 * cv::mean(dist, rough)[0]);

    /*
     * Second pass at a scale set by that stroke. Wide enough that the stroke
     * survives, narrow enough to follow a gradient across the part -- and it
     * does not care how tall or wide the region is, which is the whole point.
     */
    const int k = std::max(15, int(std::lround(backgroundStrokes * stroke)) | 1);
    return threshold(g, k);
}

Result group(const cv::Mat &ink, const Params &p)
{
    const auto t0 = std::chrono::steady_clock::now();
    Result r;
    auto finish = [&](Why w, const std::string &d) {
        r.why = w; r.detail = d; r.ok = false;
        r.ms = std::chrono::duration<double, std::milli>(
                   std::chrono::steady_clock::now() - t0).count();
        return r;
    };

    if (ink.empty() || ink.type() != CV_8UC1)
        return finish(Why::EmptyInput, "no ink image");
    if (cv::countNonZero(ink) < 8)
        return finish(Why::NoComponents, "no marking in the region");

    /*
     * Refuse the hopeless cases before spending the time on them. Counting
     * pixels is free; the multi-scale trial that follows is not.
     */
    /*
     * How much of the picture is this region? A detector box round a line of
     * text is a small part of a frame; a whole frame is all of it. The caller
     * knows the frame size and says; when it does not, only the cost ceiling
     * applies.
     */
    if (p.frameArea > 0
        && double(ink.total()) > p.maxFrameFraction * p.frameArea) {
        r.regionFrameFraction = double(ink.total()) / p.frameArea;
        return finish(Why::RegionTooLarge,
            cv::format("this region is %.0f%% of the frame (limit %.0f%%). This "
                       "finds lines INSIDE a text region, so it expects a detector "
                       "box or an operator's ROI. HINT: enable the text detector so "
                       "it proposes boxes.",
                       r.regionFrameFraction * 100, p.maxFrameFraction * 100));
    }

    if (double(ink.total()) > p.maxRegionPixels)
        return finish(Why::RegionTooLarge,
                      cv::format("%.1f megapixels exceeds the cost ceiling of %.0f MP",
                                 double(ink.total()) / 1e6, p.maxRegionPixels / 1e6));

    /*
     * TWO PASSES, because the first attempt measured the stroke width over the
     * whole region -- structure included -- and got a figure belonging to the
     * disc rather than to the marking. The close kernel built from it then
     * merged the entire scene into a handful of components: 13 where there
     * should have been a hundred and fifty, and no line at all.
     *
     * So: label once untouched, throw away what is obviously not marking, take
     * the scale from WHAT IS LEFT, and only then close.
     */
    cv::Mat work = ink;
    {
        cv::Mat l0, s0, c0;
        const int n0 = cv::connectedComponentsWithStats(ink, l0, s0, c0, 8);
        std::vector<std::pair<double, double>> ext;
        for (int i = 1; i < n0; ++i)
            if (s0.at<int>(i, cv::CC_STAT_AREA) > 2)
                ext.push_back({ double(std::max(s0.at<int>(i, cv::CC_STAT_WIDTH),
                                                s0.at<int>(i, cv::CC_STAT_HEIGHT))),
                                double(s0.at<int>(i, cv::CC_STAT_AREA)) });
        cv::Mat marking = ink;
        if (ext.size() >= 3) {
            const double cap = inkWeightedMedian(ext) * p.structureExtentOverMedian;
            cv::Mat keep = cv::Mat::zeros(ink.size(), CV_8U);
            for (int y = 0; y < l0.rows; ++y) {
                const int *lab = l0.ptr<int>(y);
                uchar *k = keep.ptr<uchar>(y);
                for (int x = 0; x < l0.cols; ++x) {
                    if (lab[x] <= 0) continue;
                    const double e = std::max(s0.at<int>(lab[x], cv::CC_STAT_WIDTH),
                                              s0.at<int>(lab[x], cv::CC_STAT_HEIGHT));
                    if (e <= cap) k[x] = 255;
                }
            }
            if (cv::countNonZero(keep) > 8) marking = keep;
        }

        cv::Mat dist;
        cv::distanceTransform(marking, dist, cv::DIST_L2, 3);
        r.strokePx = 2.0 * cv::mean(dist, marking)[0];
        const int kh = std::max(1, int(std::lround(p.closeStrokes * r.strokePx)) | 1);
        const int kw = std::max(1, int(std::lround(p.closeStrokes * p.closeHorizontalFrac
                                                   * r.strokePx)) | 1);
        if (kh > 1 || kw > 1)
            cv::morphologyEx(ink, work, cv::MORPH_CLOSE,
                             cv::getStructuringElement(cv::MORPH_ELLIPSE,
                                                       cv::Size(kw, kh)));
    }

    cv::Mat labels, stats, centroids;
    const int n = cv::connectedComponentsWithStats(work, labels, stats, centroids, 8);
    if (n <= 1) return finish(Why::NoComponents, "no components");

    for (int i = 1; i < n; ++i) {
        Component c;
        c.box  = cv::Rect(stats.at<int>(i, cv::CC_STAT_LEFT),
                          stats.at<int>(i, cv::CC_STAT_TOP),
                          stats.at<int>(i, cv::CC_STAT_WIDTH),
                          stats.at<int>(i, cv::CC_STAT_HEIGHT));
        c.area = stats.at<int>(i, cv::CC_STAT_AREA);
        r.components.push_back(c);
    }

    /* ── the scale ───────────────────────────────────────────────────────────
     *
     * Not a statistic. Every single statistic tried here failed on a different
     * mixture, and each failure was measured: a count median is swamped by many
     * tiny specks (896 components, 859 of them six pixels or smaller, median 4
     * px, every real character then thrown out as structure), and an
     * area-weighted median is swamped by one enormous component (a disc outline
     * carries more ink than every character together, median 521 px, every real
     * character then thrown out as noise). Capping each component's vote fixed
     * both ends on two scenes out of three and broke the middle one.
     *
     * The honest formulation is not "guess the character height" but "the
     * character height is the one at which the components form lines". So a few
     * candidate scales are tried -- the quartiles of the height distribution and
     * the ink-weighted median, which are cheap and between them bracket any
     * plausible answer -- and the one that groups the most components into lines
     * wins. A wrong scale groups almost nothing, which is exactly what makes it
     * recognisable.
     */
    std::vector<double> candidates;
    {
        std::vector<std::pair<double, double>> hgt;
        std::vector<double> plain;
        for (const Component &c : r.components) {
            if (c.area <= 2) continue;
            hgt.push_back({ double(c.box.height), double(c.area) });
            plain.push_back(double(c.box.height));
        }
        if (plain.size() < size_t(p.minComponents))
            return finish(Why::NoComponents, "too few components to find a scale");
        std::sort(plain.begin(), plain.end());
        candidates.push_back(plain[plain.size() / 4]);
        candidates.push_back(plain[plain.size() / 2]);
        candidates.push_back(plain[(3 * plain.size()) / 4]);
        candidates.push_back(inkWeightedMedian(hgt));

        /*
         * Inside a tight text band the band's own height is a measurement of
         * the text height, so it supplies candidates no quantile of the
         * component heights can: where the marking is dotted, every quantile
         * sits on a dot. Fragment-sized candidates are then dropped, because a
         * four-pixel character inside a fifty-pixel text box is not a small
         * character.
         */
        /*
         * Region-relative candidates. ADDED for any region, because selection
         * is by the longest line and an extra candidate can only win by
         * explaining more of the image. Only a region known to be a tight text
         * band also gets the FLOOR, which excludes fragment-sized candidates
         * -- that exclusion needs the region to measure the text, and an
         * operator's ROI does not.
         */
        if (p.bandHeightPx > 0 && (p.addRegionScaleCandidates || p.regionIsTextBand)) {
            const std::vector<double> &fr = p.regionIsTextBand
                                          ? p.bandScaleFractions
                                          : p.regionScaleFractions;
            for (double f : fr)
                candidates.push_back(std::floor(p.bandHeightPx * f));
        }
        if (p.regionIsTextBand && p.bandHeightPx > 0) {
            const double floorPx = p.bandHeightPx * p.minHeightOverBand;
            candidates.erase(std::remove_if(candidates.begin(), candidates.end(),
                                            [&](double c) { return c < floorPx; }),
                             candidates.end());
        }

        std::sort(candidates.begin(), candidates.end());
        candidates.erase(std::unique(candidates.begin(), candidates.end()),
                         candidates.end());
        if (candidates.empty())
            return finish(Why::TextTooSmall,
                          "every candidate character height was a small fraction of "
                          "the text band's own height, so each one is a fragment of a "
                          "character rather than a character");
    }

    auto attempt = [&](double scale) {
    {
        const double medExt = scale;
        r.medianHeightPx = scale;
        r.droppedAsStructure = 0;
        r.droppedBySize = 0;
        for (Component &c : r.components) { c.kept = true; c.droppedBecause.clear(); }
        r.lines.clear();

        for (Component &c : r.components) {
            const double e = std::max(c.box.width, c.box.height);
            if (e > medExt * p.structureExtentOverMedian) {
                c.kept = false;
                c.droppedBecause = "far larger than the marking's own components";
                ++r.droppedAsStructure;
            } else if (c.box.height < r.medianHeightPx * p.minHeightRatio
                    || c.box.height > r.medianHeightPx * p.maxHeightRatio) {
                c.kept = false;
                c.droppedBecause = "height unlike the other components";
                ++r.droppedBySize;
            }
        }
    }

    /* ── group into lines by vertical overlap ──────────────────────────── */
    std::vector<int> order;
    for (size_t i = 0; i < r.components.size(); ++i)
        if (r.components[i].kept) order.push_back(int(i));
    if (int(order.size()) < p.minComponents) return;

    std::sort(order.begin(), order.end(), [&](int a, int b) {
        return r.components[size_t(a)].box.x < r.components[size_t(b)].box.x;
    });

    std::vector<std::vector<int>> groups;
    for (int idx : order) {
        const cv::Rect &box = r.components[size_t(idx)].box;
        int best = -1;
        double bestOverlap = p.minVerticalOverlap;
        for (size_t g = 0; g < groups.size(); ++g) {
            /* against the LAST member, so a line that drifts across the frame
             * is followed rather than broken by its own first character */
            const cv::Rect &last = r.components[size_t(groups[g].back())].box;
            const double ov = verticalOverlap(box, last);
            if (ov >= bestOverlap) { bestOverlap = ov; best = int(g); }
        }
        if (best < 0) groups.push_back({ idx });
        else          groups[size_t(best)].push_back(idx);
    }

    /* ── split on big gaps, then measure ───────────────────────────────── */
    for (const std::vector<int> &g : groups) {
        if (int(g.size()) < p.minComponents) continue;

        std::vector<double> gaps;
        for (size_t i = 1; i < g.size(); ++i) {
            const cv::Rect &a = r.components[size_t(g[i - 1])].box;
            const cv::Rect &b = r.components[size_t(g[i])].box;
            gaps.push_back(double(b.x + b.width / 2) - double(a.x + a.width / 2));
        }
        const double pitch = gaps.empty() ? 0.0 : medianOf(gaps);

        std::vector<std::vector<int>> pieces{ { g.front() } };
        for (size_t i = 1; i < g.size(); ++i) {
            if (pitch > 1e-6 && gaps[i - 1] > pitch * p.maxGapInPitches)
                pieces.push_back({});
            pieces.back().push_back(g[i]);
        }

        for (const std::vector<int> &piece : pieces) {
            if (int(piece.size()) < p.minComponents) continue;
            if (int(r.lines.size()) >= p.maxLines) break;

            Line L;
            L.members = piece;
            std::vector<double> h, gg, bottoms;
            cv::Rect box = r.components[size_t(piece.front())].box;
            for (size_t i = 0; i < piece.size(); ++i) {
                const cv::Rect &b = r.components[size_t(piece[i])].box;
                box |= b;
                h.push_back(b.height);
                bottoms.push_back(b.y + b.height);
                if (i) {
                    const cv::Rect &a = r.components[size_t(piece[i - 1])].box;
                    gg.push_back(double(b.x + b.width / 2) - double(a.x + a.width / 2));
                }
            }
            L.box           = box;
            L.medianHeight  = medianOf(h);
            L.pitch         = medianOf(gg);
            L.pitchJitter   = spreadOf(gg);
            L.heightSpread  = spreadOf(h);
            L.baselineDrift = L.medianHeight > 1e-6
                            ? spreadOf(bottoms) * medianOf(bottoms) / L.medianHeight : 0.0;
            L.charCount     = int(piece.size());
            /*
             * Width in pitches, which survives two characters touching: a
             * component count would say one where the pitch says two.
             */
            L.estimatedChars = L.pitch > 1e-6
                             ? int(std::lround(double(box.width) / L.pitch)) : L.charCount;

            /*
             * The test scattered texture cannot pass. Characters are laid out
             * at a regular pitch; marks that merely happen to share a height
             * are not evenly spaced, and no number of them makes them so.
             */
            if (L.pitchJitter > p.maxPitchJitter) continue;

            r.lines.push_back(L);
        }
    }

    };

    {
        /*
         * EVERY plausible line is kept, not just the best scale's.
         *
         * Picking one scale and discarding the rest throws away a row that only
         * exists at another scale -- two rows marked at different character
         * sizes is an ordinary thing on a part, and the smaller one would
         * vanish. Selection is not this module's job: the caller picks by
         * matching against an expected string, which is the only selector that
         * cannot be fooled by a crisp row carrying the wrong text. So all
         * candidates come back, ordered best-first, and the caller decides.
         */
        std::vector<Line> all;
        std::vector<double> lineScale;
        int bestStructure = 0, bestSize = 0, bestScore = -1;
        double bestScale = 0;
        /* How scattered the best scale's line was, for the tie-break above. */
        double bestIrregularity = 1e18;
        for (double scale : candidates) {
            if (scale < 2) continue;
            attempt(scale);
            int longest = 0;
            for (const Line &L : r.lines) longest = std::max(longest, int(L.members.size()));
            /*
             * The LONGEST line decides which scale is "the" scale, reported for
             * diagnostics. Counting grouped components rewards the wrong thing:
             * at a speck-sized scale noise fragments into sixteen little lines
             * of two or three members, which totals more than one real line of
             * thirteen. A line of text is long; noise that lines up is not.
             */
            /*
             * Among scales that group about as many components, prefer the one
             * whose line is most REGULAR.
             *
             * Length alone cannot separate two scales that both gather every
             * character: measured on a laser-marked tube whose confirmed
             * marking is "A451S 194 B", a region of 99 px settled on a
             * 79 px scale and read "94B", while the same row in a region of
             * 84 px settled on 29 px and read the whole string. Both lines had
             * nine members. What differs is their consistency -- characters of
             * one marking share a height and a pitch, and a line assembled at
             * the wrong scale pads itself with whatever else fitted, so its
             * heights and gaps scatter.
             *
             * `heightSpread` and `pitchJitter` are already measured per line
             * and are both fractions of that line's own median, so comparing
             * them across scales is comparing like with like.
             */
            double irregularity = 1e18;
            for (const Line &L : r.lines)
                if (int(L.members.size()) == longest)
                    irregularity = std::min(irregularity,
                                            L.heightSpread + L.pitchJitter);

            const bool clearlyLonger = longest > bestScore + 1;
            const bool comparable = longest >= bestScore - 1 && longest > 0;
            if (clearlyLonger
                || (comparable && irregularity < bestIrregularity - 1e-9)) {
                bestScore = std::max(bestScore, longest);
                bestScale = scale;
                bestIrregularity = irregularity;
                bestStructure = r.droppedAsStructure;
                bestSize = r.droppedBySize;
            }
            for (const Line &L : r.lines) { all.push_back(L); lineScale.push_back(scale); }
        }

        /*
         * The same row found at two scales is one candidate, not two. Two lines
         * whose boxes mostly coincide are merged, keeping whichever explained
         * more components.
         */
        std::vector<Line> keep;
        std::vector<double> keptScale;
        std::vector<int> order2(all.size());
        for (size_t i = 0; i < order2.size(); ++i) order2[i] = int(i);
        std::sort(order2.begin(), order2.end(), [&](int x, int y) {
            return all[size_t(x)].members.size() > all[size_t(y)].members.size();
        });
        for (int idx : order2) {
            const Line &L = all[size_t(idx)];
            const double lScale = lineScale[size_t(idx)];
            bool dup = false;
            for (size_t k = 0; k < keep.size(); ++k) {
                const Line &K = keep[k];
                const cv::Rect inter = L.box & K.box;
                const double smaller = double(std::min(L.box.area(), K.box.area()));
                if (smaller <= 0 || double(inter.area()) / smaller <= 0.6) continue;

                /*
                 * Overlapping, but are they the SAME LINE?
                 *
                 * Only if they were found at a comparable scale. Two readings
                 * of one patch of ink at 18 px and at 72 px are not one line
                 * seen twice -- they are a fragmented interpretation and a
                 * character-sized one, and the fragmented one has far more
                 * members, so sorting by member count kept it and threw the
                 * real row away.
                 *
                 * Measured on a laser-marked tube: an operator's ROI 30 px
                 * taller than the text read "V1M3893384" at 72 px when the
                 * region was tight and returned nothing at all when it was
                 * not, because the 18 px interpretation won the dedup. Scales
                 * within a factor of two are the same line; further apart,
                 * both survive and the caller picks by match or by which one
                 * actually recognises.
                 */
                const double hi = std::max(lScale, keptScale[k]);
                const double lo = std::min(lScale, keptScale[k]);
                if (lo > 0 && hi / lo >= 2.0) continue;

                dup = true;
                break;
            }
            if (!dup && int(keep.size()) < p.maxLines) {
                keep.push_back(L);
                keptScale.push_back(lineScale[size_t(idx)]);
            }
        }
        /*
         * Too small to read is NOT a short line. A character a few pixels tall
         * produces a line whose characters the recogniser cannot resolve, and
         * the result downstream looks exactly like MISSING characters on a good
         * part. Said plainly instead.
         *
         * PER LINE, on the scale that line was actually found at.
         *
         * This used to test the single winning scale and, if it was too small,
         * throw away EVERY line -- including lines found at a perfectly
         * readable scale. Measured on the development split it is the dominant
         * failure: 36 of 75 detector boxes were refused TEXT_TOO_SMALL, and
         * their median component height was 8% of the box height while a
         * usable box's was 56%. A tiny scale had produced a marginally longer
         * line of fragments and taken the real row down with it. A line's own
         * scale is the only thing that says whether that line can be read.
         */
        {
            std::vector<Line> big;
            std::vector<double> bigScale;
            double largestDropped = 0;
            for (size_t i = 0; i < keep.size(); ++i) {
                if (keptScale[i] >= p.minCharHeightPx) {
                    big.push_back(keep[i]);
                    bigScale.push_back(keptScale[i]);
                } else {
                    largestDropped = std::max(largestDropped, keptScale[i]);
                }
            }
            if (big.empty() && !keep.empty()) {
                r.why = Why::TextTooSmall;
                r.detail = cv::format("characters are about %.0f px tall; below %.0f px "
                                      "the recogniser cannot resolve them, and a partial "
                                      "read would look like missing characters",
                                      largestDropped, p.minCharHeightPx);
                r.ok = false;
                r.medianHeightPx = largestDropped;
                r.ms = std::chrono::duration<double, std::milli>(
                           std::chrono::steady_clock::now() - t0).count();
                return r;
            }
            keep = big;
            keptScale = bigScale;
            /* Report the scale of a line that survived, not of one that did not. */
            if (!keptScale.empty()
                && (bestScale < p.minCharHeightPx
                    || std::find(keptScale.begin(), keptScale.end(), bestScale)
                           == keptScale.end()))
                bestScale = *std::max_element(keptScale.begin(), keptScale.end());
        }

        r.lines = keep;
        r.lineScale = keptScale;

        r.medianHeightPx     = bestScale;
        r.droppedAsStructure = bestStructure;
        r.droppedBySize      = bestSize;
        r.scalesTried        = int(candidates.size());
    }

    if (r.lines.empty())
        return finish(Why::NoLine,
                      "components were found, but none of them are spaced and "
                      "sized like characters on a line");

    std::sort(r.lines.begin(), r.lines.end(),
              [](const Line &a, const Line &b) { return a.medianHeight > b.medianHeight; });

    r.ok  = true;
    r.why = Why::Ok;
    r.ms  = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t0).count();
    return r;
}

cv::Mat annotate(const cv::Mat &ink, const Result &r)
{
    cv::Mat out;
    if (ink.empty()) return out;
    cv::cvtColor(ink, out, cv::COLOR_GRAY2BGR);
    for (const Component &c : r.components)
        if (!c.kept) cv::rectangle(out, c.box, cv::Scalar(60, 60, 60), 1);
    for (size_t i = 0; i < r.lines.size(); ++i) {
        for (int m : r.lines[i].members)
            cv::rectangle(out, r.components[size_t(m)].box, cv::Scalar(0, 150, 255), 1);
        cv::rectangle(out, r.lines[i].box, cv::Scalar(0, 220, 0), 2);
    }
    return out;
}

} // namespace linegroup
