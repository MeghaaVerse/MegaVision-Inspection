#include "CharSegment.h"

#include "LineGrouper.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <numeric>

namespace charseg {

const char *whyName(Why w)
{
    switch (w) {
    case Why::Ok:          return "OK";
    case Why::EmptyInput:  return "EMPTY_INPUT";
    case Why::NoInk:       return "NO_INK";
    case Why::NoCells:     return "NO_CELLS";
    case Why::TooFewCells: return "TOO_FEW_CELLS";
    case Why::Degenerate:  return "DEGENERATE";
    }
    return "?";
}

const char *originName(Origin o)
{
    switch (o) {
    case Origin::Component: return "component";
    case Origin::Merged:    return "merged";
    case Origin::Split:     return "split";
    }
    return "?";
}

namespace {

using Clock = std::chrono::steady_clock;

double median(std::vector<double> v)
{
    if (v.empty()) return 0;
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

/*
 * The row's stroke width, from the distance transform of its own ink.
 *
 * The same measurement LineGrouper takes, and for the same reason: every
 * kernel below is expressed in stroke widths, so that a marking photographed
 * at twice the magnification is treated identically rather than being closed
 * by a kernel half as wide as its strokes.
 */
double strokeWidthOf(const cv::Mat &ink)
{
    cv::Mat dist;
    cv::distanceTransform(ink, dist, cv::DIST_L2, 3);
    std::vector<double> peaks;
    for (int y = 0; y < dist.rows; ++y) {
        const float *d = dist.ptr<float>(y);
        for (int x = 0; x < dist.cols; ++x)
            if (d[x] > 0.5f) peaks.push_back(double(d[x]));
    }
    if (peaks.empty()) return 1.0;
    /* The upper quartile, not the median: most ink pixels are on the way to a
     * ridge, and only the ridge measures the half-width. */
    std::sort(peaks.begin(), peaks.end());
    return std::max(1.0, 2.0 * peaks[(3 * peaks.size()) / 4]);
}

/* Horizontal overlap of two boxes, as a fraction of the narrower one. */
double hOverlap(const cv::Rect &a, const cv::Rect &b)
{
    const int lo = std::max(a.x, b.x);
    const int hi = std::min(a.x + a.width, b.x + b.width);
    const int narrower = std::min(a.width, b.width);
    return narrower > 0 ? std::max(0, hi - lo) / double(narrower) : 0.0;
}

/*
 * The ink column profile of one cell, used to find where two characters touch.
 *
 * Counting ink per column is deliberately crude: a valley between two
 * characters is a structural gap, and anything cleverer (a trained cut model,
 * a shape prior) would need part knowledge this layer is not allowed to have.
 */
std::vector<double> columnInk(const cv::Mat &ink, const cv::Rect &box)
{
    std::vector<double> col(size_t(box.width), 0.0);
    for (int y = box.y; y < box.y + box.height; ++y) {
        const uchar *p = ink.ptr<uchar>(y);
        for (int x = 0; x < box.width; ++x)
            if (p[box.x + x]) col[size_t(x)] += 1.0;
    }
    return col;
}

/*
 * Where to cut a cell that is too wide, in order of how good the cut is.
 *
 * A candidate is a local minimum of the column profile that falls below
 * `valleyDepth` of the cell's mean column ink, and that leaves both pieces at
 * least `minPx` wide. They come back deepest-first, so taking the first k is
 * taking the k best cuts.
 */
std::vector<int> valleys(const std::vector<double> &col, double valleyDepth, int minPx)
{
    if (col.size() < size_t(2 * minPx + 1)) return {};
    const double mean = std::accumulate(col.begin(), col.end(), 0.0) / double(col.size());
    if (mean <= 0) return {};
    const double limit = mean * valleyDepth;

    std::vector<int> cand;
    for (int x = minPx; x + minPx < int(col.size()); ++x) {
        if (col[size_t(x)] > limit) continue;
        /* A true local minimum, not a point on a slope. */
        if (col[size_t(x)] > col[size_t(x - 1)] || col[size_t(x)] > col[size_t(x + 1)])
            continue;
        cand.push_back(x);
    }
    /* Deepest first; a tie goes to the one nearer the middle, which is where a
     * pair of equal-width characters touch. */
    const double mid = col.size() / 2.0;
    std::sort(cand.begin(), cand.end(), [&](int a, int b) {
        if (col[size_t(a)] != col[size_t(b)]) return col[size_t(a)] < col[size_t(b)];
        return std::abs(a - mid) < std::abs(b - mid);
    });
    /* Cuts closer together than minPx describe the same gap. */
    std::vector<int> out;
    for (int x : cand) {
        bool near = false;
        for (int k : out) if (std::abs(k - x) < minPx) { near = true; break; }
        if (!near) out.push_back(x);
    }
    return out;
}

/* The ink-tight box of a slice, so a split cell is as tight as a plain one. */
cv::Rect tighten(const cv::Mat &ink, cv::Rect box)
{
    box &= cv::Rect(0, 0, ink.cols, ink.rows);
    if (box.width <= 0 || box.height <= 0) return box;
    int x0 = box.x + box.width, x1 = box.x - 1, y0 = box.y + box.height, y1 = box.y - 1;
    for (int y = box.y; y < box.y + box.height; ++y) {
        const uchar *p = ink.ptr<uchar>(y);
        for (int x = box.x; x < box.x + box.width; ++x) {
            if (!p[x]) continue;
            x0 = std::min(x0, x); x1 = std::max(x1, x);
            y0 = std::min(y0, y); y1 = std::max(y1, y);
        }
    }
    if (x1 < x0 || y1 < y0) return cv::Rect();
    return cv::Rect(x0, y0, x1 - x0 + 1, y1 - y0 + 1);
}

} // namespace

Result segment(const cv::Mat &rowGrey, const Params &p)
{
    Result r;
    const auto t0 = Clock::now();
    auto finish = [&](Why w, const std::string &detail) {
        r.ok = false; r.why = w; r.detail = detail;
        r.ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        return r;
    };

    if (rowGrey.empty() || rowGrey.cols < 4 || rowGrey.rows < 4)
        return finish(Why::EmptyInput, "the row is empty or smaller than a character");

    cv::Mat grey = rowGrey;
    if (grey.channels() == 3) cv::cvtColor(grey, grey, cv::COLOR_BGR2GRAY);

    /*
     * The ink image comes from LineGrouper, unchanged and on purpose: the
     * binarisation contract was the one defect in this area that cost real
     * readings, and having two implementations of it would let them drift
     * apart. CHAR mode and LINE mode must see the same ink or a disagreement
     * between them means nothing.
     */
    r.ink = linegroup::inkOf(grey, p.backgroundStrokes);
    if (r.ink.empty() || cv::countNonZero(r.ink) < 4)
        return finish(Why::NoInk, "no ink in the row");

    r.strokePx = strokeWidthOf(r.ink);

    /*
     * ---- 1. fragments into characters -----------------------------------
     *
     * Closed vertically by a stroke-derived kernel, taller than it is wide so
     * that the gap between characters survives while the gap between two
     * impacts of one stroke does not.
     */
    const int kv = std::max(1, int(std::lround(r.strokePx * p.mergeStrokes)));
    const int kh = std::max(1, int(std::lround(kv * p.mergeHorizontalFrac)));
    cv::Mat closed;
    cv::morphologyEx(r.ink, closed, cv::MORPH_CLOSE,
                     cv::getStructuringElement(cv::MORPH_RECT, cv::Size(kh, kv)));

    cv::Mat labels, stats, centroids;
    const int n = cv::connectedComponentsWithStats(closed, labels, stats, centroids, 8);
    if (n <= 1) return finish(Why::NoCells, "no connected ink after closing");

    struct Blob { cv::Rect box; int area; };
    std::vector<Blob> blobs;
    for (int i = 1; i < n; ++i) {
        const cv::Rect b(stats.at<int>(i, cv::CC_STAT_LEFT),
                         stats.at<int>(i, cv::CC_STAT_TOP),
                         stats.at<int>(i, cv::CC_STAT_WIDTH),
                         stats.at<int>(i, cv::CC_STAT_HEIGHT));
        blobs.push_back({ b, stats.at<int>(i, cv::CC_STAT_AREA) });
    }
    std::sort(blobs.begin(), blobs.end(),
              [](const Blob &a, const Blob &b) { return a.box.x < b.box.x; });

    /*
     * ---- 2. specks out --------------------------------------------------
     *
     * Relative to the median blob area, so a pit on a large marking and a pit
     * on a small one are both pits.
     */
    {
        std::vector<double> areas;
        for (const Blob &b : blobs) areas.push_back(double(b.area));
        const double medArea = median(areas);
        std::vector<Blob> kept;
        for (const Blob &b : blobs) {
            if (medArea > 0 && b.area < medArea * p.minAreaOverMedian) { ++r.droppedSpecks; continue; }
            if (b.box.width < p.minCellPx || b.box.height < p.minCellPx) { ++r.droppedSpecks; continue; }
            kept.push_back(b);
        }
        blobs.swap(kept);
    }
    if (blobs.empty()) return finish(Why::NoCells, "every component was a speck");

    /*
     * ---- 3. stacked fragments joined ------------------------------------
     *
     * Two blobs that sit over each other are one character: the dot and the
     * stem of an i, the bar and the bowl of a broken 4. Closing cannot always
     * do this because the vertical gap may be wider than a stroke, so it is
     * done on the boxes, where the test is a horizontal overlap rather than a
     * distance in pixels.
     */
    std::vector<Cell> cells;
    {
        std::vector<bool> used(blobs.size(), false);
        for (size_t i = 0; i < blobs.size(); ++i) {
            if (used[i]) continue;
            cv::Rect box = blobs[i].box;
            int parts = 1;
            bool grew = true;
            used[i] = true;
            while (grew) {
                grew = false;
                for (size_t j = 0; j < blobs.size(); ++j) {
                    if (used[j]) continue;
                    if (hOverlap(box, blobs[j].box) < p.minHorizontalOverlap) continue;
                    box |= blobs[j].box;
                    used[j] = true;
                    ++parts;
                    grew = true;
                }
            }
            Cell c;
            c.box = box;
            c.parts = parts;
            c.origin = parts > 1 ? Origin::Merged : Origin::Component;
            if (parts > 1) { ++r.merges; c.note = cv::format("%d fragments joined", parts); }
            cells.push_back(c);
        }
        std::sort(cells.begin(), cells.end(),
                  [](const Cell &a, const Cell &b) { return a.box.x < b.box.x; });
    }

    /*
     * ---- 4. the row's own scale -----------------------------------------
     *
     * Pitch from the gaps between centres, which is what a split is judged
     * against. With one cell there is no pitch, and its own width stands in --
     * a single-character marking is a real case and must not divide by zero.
     */
    auto measure = [&]() {
        std::vector<double> w, h, pitch;
        for (const Cell &c : cells) { w.push_back(c.box.width); h.push_back(c.box.height); }
        for (size_t i = 1; i < cells.size(); ++i)
            pitch.push_back((cells[i].box.x + cells[i].box.width / 2.0)
                          - (cells[i - 1].box.x + cells[i - 1].box.width / 2.0));
        r.medianWidth  = median(w);
        r.medianHeight = median(h);
        r.medianPitch  = pitch.empty() ? r.medianWidth : median(pitch);
    };
    measure();
    if (r.medianPitch <= 0) return finish(Why::Degenerate, "the row has no measurable pitch");

    /*
     * ---- 5. touching characters split -----------------------------------
     *
     * A cell wider than splitWidthOverPitch pitches is cut at the deepest
     * valleys of its own ink profile. How many cuts: enough to bring the cell
     * down to about one pitch each, which is a measurement of the row and not
     * a guess about the string.
     */
    {
        std::vector<Cell> out;
        /*
         * One character's width, from the row's height. Not from the pitch:
         * see the header -- the pitch is derived from the gaps between cells
         * and so cannot say that a cell holds two characters.
         */
        const double cellW = r.medianHeight > 0
                           ? r.medianHeight * p.glyphWidthOverHeight
                           : r.medianPitch;
        const int minPx = std::max(p.minCellPx,
                                   int(std::lround(cellW * p.minCellOverCell)));
        for (const Cell &c : cells) {
            const double wop = cellW > 0 ? c.box.width / cellW : 0.0;
            if (wop <= p.splitWidthOverCell || int(out.size()) >= p.maxCells) {
                Cell k = c; k.widthOverPitch = wop; out.push_back(k);
                continue;
            }
            const int want = std::max(1, int(std::lround(wop))) - 1;   // cuts needed
            std::vector<int> v = valleys(columnInk(r.ink, c.box), p.valleyDepth, minPx);
            if (v.empty()) {
                Cell k = c; k.widthOverPitch = wop;
                k.note = cv::format("%.2f characters wide and no valley to cut it at", wop);
                out.push_back(k);
                continue;
            }
            if (int(v.size()) > want) v.resize(size_t(want));
            std::sort(v.begin(), v.end());

            int from = 0;
            for (size_t i = 0; i <= v.size(); ++i) {
                const int to = (i < v.size()) ? v[i] : c.box.width;
                cv::Rect piece(c.box.x + from, c.box.y, to - from, c.box.height);
                piece = tighten(r.ink, piece);
                if (piece.width >= p.minCellPx && piece.height >= p.minCellPx) {
                    Cell k;
                    k.box = piece;
                    k.origin = Origin::Split;
                    k.widthOverPitch = piece.width / cellW;
                    k.note = cv::format("split from a %.2f-character cell", wop);
                    out.push_back(k);
                    ++r.splits;
                }
                from = to;
            }
        }
        cells.swap(out);
        std::sort(cells.begin(), cells.end(),
                  [](const Cell &a, const Cell &b) { return a.box.x < b.box.x; });
        measure();
    }

    /*
     * ---- 6. count-guided, within what the image supports -----------------
     *
     * When the expected count is known and segmentation came out with MORE
     * cells than that, the narrowest adjacent pair whose union is still about
     * one pitch wide is rejoined -- which undoes an over-eager split, never an
     * honest gap. When it came out with FEWER, the widest cell is cut again at
     * its next-best valley.
     *
     * Both directions only rearrange boundaries inside existing ink. Nothing
     * here can add a cell where the row is blank, which is the whole reason a
     * missing character still reads as missing: if it could, a count hint
     * would manufacture the very evidence the verdict depends on.
     */
    if (p.expectedCount > 0) {
        for (int guard = 0; guard < p.maxCells && int(cells.size()) > p.expectedCount; ++guard) {
            const double cellW = r.medianHeight > 0
                               ? r.medianHeight * p.glyphWidthOverHeight : r.medianPitch;
            int bestAt = -1; double bestW = 1e18;
            for (size_t i = 1; i < cells.size(); ++i) {
                const cv::Rect u = cells[i - 1].box | cells[i].box;
                const double wop = cellW > 0 ? u.width / cellW : 0.0;
                if (wop > p.splitWidthOverCell) continue;       // a real gap: leave it
                if (wop < bestW) { bestW = wop; bestAt = int(i); }
            }
            if (bestAt < 0) break;
            Cell m;
            m.box = cells[size_t(bestAt) - 1].box | cells[size_t(bestAt)].box;
            m.origin = Origin::Merged;
            m.parts = cells[size_t(bestAt) - 1].parts + cells[size_t(bestAt)].parts;
            m.widthOverPitch = cellW > 0 ? m.box.width / cellW : 0.0;
            m.note = "rejoined toward the expected count";
            cells[size_t(bestAt) - 1] = m;
            cells.erase(cells.begin() + bestAt);
            ++r.merges;
        }
        for (int guard = 0; guard < p.maxCells && int(cells.size()) < p.expectedCount; ++guard) {
            const double cellW = r.medianHeight > 0
                               ? r.medianHeight * p.glyphWidthOverHeight : r.medianPitch;
            int widest = -1; double wmax = 0;
            for (size_t i = 0; i < cells.size(); ++i)
                if (cellW > 0 && cells[i].box.width / cellW > wmax) {
                    wmax = cells[i].box.width / cellW; widest = int(i);
                }
            if (widest < 0 || wmax < 1.15) break;   // nothing wide enough to be two
            const Cell c = cells[size_t(widest)];
            const int minPx = std::max(p.minCellPx,
                                       int(std::lround(cellW * p.minCellOverCell)));
            /* A looser valley than step 5, because the count says there IS a
             * boundary here; still a valley in this cell's own ink. */
            std::vector<int> v = valleys(columnInk(r.ink, c.box), 1.0, minPx);
            if (v.empty()) break;
            const int at = v.front();
            cv::Rect a = tighten(r.ink, cv::Rect(c.box.x, c.box.y, at, c.box.height));
            cv::Rect b = tighten(r.ink, cv::Rect(c.box.x + at, c.box.y,
                                                 c.box.width - at, c.box.height));
            if (a.width < p.minCellPx || b.width < p.minCellPx) break;
            Cell ca, cb;
            ca.box = a; cb.box = b;
            ca.origin = cb.origin = Origin::Split;
            ca.note = cb.note = "cut toward the expected count";
            ca.widthOverPitch = cellW > 0 ? a.width / cellW : 0.0;
            cb.widthOverPitch = cellW > 0 ? b.width / cellW : 0.0;
            cells[size_t(widest)] = ca;
            cells.insert(cells.begin() + widest + 1, cb);
            ++r.splits;
        }
        std::sort(cells.begin(), cells.end(),
                  [](const Cell &a, const Cell &b) { return a.box.x < b.box.x; });
        measure();
        r.reachedExpected = int(cells.size()) == p.expectedCount;
    }

    if (int(cells.size()) > p.maxCells) cells.resize(size_t(p.maxCells));

    for (Cell &c : cells) {
        const cv::Mat sub = r.ink(c.box & cv::Rect(0, 0, r.ink.cols, r.ink.rows));
        c.inkFraction = sub.empty() ? 0.0 : cv::countNonZero(sub) / double(sub.total());
        c.widthOverPitch = r.medianHeight > 0
                         ? c.box.width / (r.medianHeight * p.glyphWidthOverHeight)
                         : 0.0;
    }

    r.cells = cells;
    r.ok = !cells.empty();
    r.why = r.ok ? Why::Ok : Why::NoCells;
    if (!r.ok) r.detail = "nothing in the row segmented into a character";
    r.ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    return r;
}

cv::Mat annotate(const cv::Mat &rowGrey, const Result &r)
{
    if (rowGrey.empty()) return cv::Mat();
    cv::Mat vis;
    if (rowGrey.channels() == 1) cv::cvtColor(rowGrey, vis, cv::COLOR_GRAY2BGR);
    else                         vis = rowGrey.clone();
    for (size_t i = 0; i < r.cells.size(); ++i) {
        const Cell &c = r.cells[i];
        const cv::Scalar col = c.origin == Origin::Split  ? cv::Scalar(0, 160, 255)
                             : c.origin == Origin::Merged ? cv::Scalar(255, 160, 0)
                                                          : cv::Scalar(0, 220, 0);
        cv::rectangle(vis, c.box, col, 1);
        // Numbered from 1, as the teach page's cell table is.
        cv::putText(vis, std::to_string(i + 1), cv::Point(c.box.x, std::max(10, c.box.y - 2)),
                    cv::FONT_HERSHEY_SIMPLEX, 0.35, col, 1);
    }
    return vis;
}

} // namespace charseg
