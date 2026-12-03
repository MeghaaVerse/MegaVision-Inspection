#include "GlyphBoxes.h"

#include <algorithm>
#include <chrono>
#include <cmath>

namespace glyphbox {

const char *whyName(GlyphWhy w)
{
    switch (w) {
    case GlyphWhy::Found:         return "found";
    case GlyphWhy::NoInkInWindow: return "no-ink";
    case GlyphWhy::InkNotOnSlice: return "off-slice";
    case GlyphWhy::BelowNoise:    return "below-noise";
    case GlyphWhy::TooSmall:      return "too-small";
    case GlyphWhy::OutsideRow:    return "outside";
    }
    return "?";
}

const char *evidenceName(Evidence e)
{
    switch (e) {
    case Evidence::Measured:      return "measured";
    case Evidence::NoInk:         return "NO-INK";
    case Evidence::Obscured:      return "obscured";
    case Evidence::NotMeasurable: return "not-measurable";
    }
    return "?";
}

/* Every reason maps to exactly one state, in one place. */
static Evidence evidenceFor(GlyphWhy w)
{
    switch (w) {
    case GlyphWhy::Found:         return Evidence::Measured;
    case GlyphWhy::NoInkInWindow: return Evidence::NoInk;
    case GlyphWhy::BelowNoise:    return Evidence::NoInk;
    case GlyphWhy::InkNotOnSlice: return Evidence::Obscured;
    /*
     * A box too small to measure is not "we could not look" -- it is "there is
     * nothing there". Measured on a real part: a character faded to 20% came
     * back TooSmall, and calling that NotMeasurable would have excused it.
     */
    case GlyphWhy::TooSmall:      return Evidence::NoInk;
    case GlyphWhy::OutsideRow:    return Evidence::NotMeasurable;
    }
    return Evidence::NotMeasurable;
}

int Row::countWith(Evidence e) const
{
    int n = 0;
    for (const Glyph &g : glyphs) if (g.evidence == e) ++n;
    return n;
}

int Row::foundCount() const
{
    int n = 0;
    for (const Glyph &g : glyphs) if (g.found) ++n;
    return n;
}

namespace {

double medianOf(std::vector<double> v)
{
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

/*
 * The row, straightened.
 *
 * The detector returns a quad, which on a rotated or slightly curved part is not
 * a rectangle. Warping it to an upright strip means every later step -- profiles,
 * boxes, stroke widths -- is plain axis-aligned work, and the result is mapped
 * back through the same transform at the end, so the boxes land on the part
 * where the ink is rather than where an axis-aligned approximation would put it.
 *
 * The strip's height is fixed and its width follows the quad's aspect, so a
 * character's shape is preserved and a stroke width in strip pixels is
 * comparable between rows of different sizes.
 */
/*
 * The detector's four corners, put in a known order.
 *
 * MEASURED, not assumed: on a rotated frame this detector returned
 * (291,499) (291,437) (945,441) (945,503) -- the same rectangle as always, but
 * starting one corner round, so the FIRST edge was the 62 px side rather than
 * the 654 px one. Taking the order on trust rectified that row into an 8 px wide
 * strip and lost nine characters out of thirteen, on a frame that READ
 * PERFECTLY. A verdict built on that would have failed a good part.
 *
 * The cyclic order is kept (so the quad is never mirrored); only the starting
 * corner moves, chosen so the first edge is the long one and runs in reading
 * direction.
 */
std::vector<cv::Point2f> orderedCorners(const std::vector<cv::Point> &quad)
{
    std::vector<cv::Point2f> q;
    for (const cv::Point &p : quad) q.push_back(cv::Point2f(p));

    int bestShift = 0;
    double bestScore = -1e18;
    for (int shift = 0; shift < 4; ++shift) {
        const cv::Point2f a = q[size_t(shift)];
        const cv::Point2f b = q[size_t((shift + 1) % 4)];
        const cv::Point2f c = q[size_t((shift + 2) % 4)];
        const double e0 = cv::norm(b - a), e1 = cv::norm(c - b);
        if (e0 < e1) continue;                       // first edge must be the long one
        // of the two that qualify, take the one running left-to-right
        // (or top-to-bottom for a near-vertical row)
        const cv::Point2f d = b - a;
        const double score = std::fabs(d.x) >= std::fabs(d.y) ? d.x : d.y;
        if (score > bestScore) { bestScore = score; bestShift = shift; }
    }
    std::vector<cv::Point2f> out;
    for (int i = 0; i < 4; ++i) out.push_back(q[size_t((bestShift + i) % 4)]);
    return out;
}

bool rectifyRow(const cv::Mat &frame, const std::vector<cv::Point> &quad,
                int stripHeight, cv::Mat *strip, cv::Mat *inverse, bool *reordered)
{
    if (quad.size() < 4 || stripHeight < 8) return false;

    const std::vector<cv::Point2f> q4 = orderedCorners(quad);
    if (reordered)
        *reordered = cv::norm(q4[0] - cv::Point2f(quad[0])) > 1.0;
    const cv::Point2f tl(q4[0]), tr(q4[1]), br(q4[2]), bl(q4[3]);
    const double wTop = cv::norm(tr - tl), wBot = cv::norm(br - bl);
    const double hL   = cv::norm(bl - tl), hR   = cv::norm(br - tr);
    const double w = 0.5 * (wTop + wBot), h = 0.5 * (hL + hR);
    if (w < 4 || h < 4) return false;

    const int H = stripHeight;
    const int W = std::max(8, int(std::lround(double(H) * w / h)));

    const cv::Point2f src[4] = { tl, tr, br, bl };
    const cv::Point2f dst[4] = { {0, 0}, {float(W), 0}, {float(W), float(H)}, {0, float(H)} };
    const cv::Mat M = cv::getPerspectiveTransform(src, dst);

    cv::Mat grey;
    if (frame.channels() == 3)      cv::cvtColor(frame, grey, cv::COLOR_BGR2GRAY);
    else if (frame.channels() == 4) cv::cvtColor(frame, grey, cv::COLOR_BGRA2GRAY);
    else                            grey = frame;

    cv::warpPerspective(grey, *strip, M, cv::Size(W, H),
                        cv::INTER_LINEAR, cv::BORDER_REPLICATE);
    *inverse = M.inv();
    return !strip->empty();
}

/*
 * The row's ink, decided once for the whole row.
 *
 * Which class is ink is decided by COUNT, not by brightness: marking is a
 * minority of a row's area whether it is laser-dark on steel or bright on black
 * rubber, so the minority class is the ink. This is the only assumption here
 * about what a part looks like, and it holds for both polarities.
 */
void inkOfRow(const cv::Mat &strip, Params::Binarize how,
              cv::Mat *ink, bool *inkIsDark, double *thresholdOut)
{
    cv::Mat work = strip;
    if (how == Params::Binarize::FlattenOtsu) {
        /*
         * Flatten first: estimate the background with a blur wider than a
         * character and subtract it. On a curved part one end of a row can be
         * darker than the ink at the other end, and a single global threshold
         * then takes the dark end for ink and loses the characters in it.
         */
        const int k = std::max(3, (strip.rows | 1));   // odd, about a row height
        cv::Mat bg;
        cv::GaussianBlur(strip, bg, cv::Size(k, k), 0);
        cv::Mat diff;
        cv::subtract(strip, bg, diff, cv::noArray(), CV_16S);
        diff.convertTo(work, CV_8U, 1.0, 128.0);
    }

    cv::Mat bin;
    const double t = cv::threshold(work, bin, 0, 255,
                                   cv::THRESH_BINARY | cv::THRESH_OTSU);
    // bin marks the BRIGHT class; ink is whichever class is the minority
    const int bright = cv::countNonZero(bin);
    const bool darkIsInk = bright >= int(bin.total()) / 2;
    if (darkIsInk) cv::bitwise_not(bin, bin);

    *ink          = bin;
    *inkIsDark    = darkIsInk;
    *thresholdOut = t;
}

/* Ink pixels per column, over a rectangle. */
std::vector<int> columnProfile(const cv::Mat &ink, const cv::Rect &r)
{
    std::vector<int> p(size_t(r.width), 0);
    for (int x = 0; x < r.width; ++x)
        p[size_t(x)] = cv::countNonZero(ink(cv::Rect(r.x + x, r.y, 1, r.height)));
    return p;
}

std::vector<int> rowProfile(const cv::Mat &ink, const cv::Rect &r)
{
    std::vector<int> p(size_t(r.height), 0);
    for (int y = 0; y < r.height; ++y)
        p[size_t(y)] = cv::countNonZero(ink(cv::Rect(r.x, r.y + y, r.width, 1)));
    return p;
}

/*
 * Grow outwards from `start` while the profile says there is ink, tolerating a
 * gap of up to `gapTol` entries.
 *
 * Growing from the centre rather than trimming from the edges is what makes this
 * work without knowing the font: a slice edge can fall in the middle of a wide
 * character or far outside a narrow one, but the centre of a slice is on the
 * character the recogniser fired for. Trimming inwards from the edges would
 * instead latch on to whichever neighbour leaned into the window.
 */
void growRun(const std::vector<int> &prof, int start, int floor, int gapTol,
             int *lo, int *hi)
{
    const int n = int(prof.size());
    *lo = *hi = start;
    int gap = 0;
    for (int i = start - 1; i >= 0; --i) {
        if (prof[size_t(i)] >= floor) { *lo = i; gap = 0; }
        else if (++gap > gapTol)      break;
    }
    gap = 0;
    for (int i = start + 1; i < n; ++i) {
        if (prof[size_t(i)] >= floor) { *hi = i; gap = 0; }
        else if (++gap > gapTol)      break;
    }
}

int profileFloorOf(const std::vector<int> &prof, double fraction)
{
    const int peak = prof.empty() ? 0 : *std::max_element(prof.begin(), prof.end());
    if (peak <= 0) return 0;
    return std::max(1, int(std::lround(double(peak) * fraction)));
}

} // namespace

Row tighten(const cv::Mat &frame,
            const std::vector<cv::Point> &rowQuad,
            const std::vector<cv::Vec2f> &slices,
            const Params &p)
{
    const auto t0 = std::chrono::steady_clock::now();
    Row row;
    row.glyphs.resize(slices.size());   // one entry per slice, always

    if (frame.empty()) { row.why = "empty frame"; return row; }

    cv::Mat inverse;
    if (!rectifyRow(frame, rowQuad, p.stripHeight, &row.strip, &inverse,
                    &row.quadReordered)) {
        row.why = "row quad cannot be rectified";
        return row;
    }
    inkOfRow(row.strip, p.binarize, &row.ink, &row.inkIsDark, &row.rowThreshold);
    row.ok = true;

    const int W = row.strip.cols, H = row.strip.rows;

    /*
     * This row's text band. Everything below is confined to it, so a box cannot
     * reach into the line above or below through the detector's vertical slack.
     */
    row.textBand = cv::Rect(0, 0, W, H);
    if (p.confineToTextBand) {
        const std::vector<int> prof = rowProfile(row.ink, cv::Rect(0, 0, W, H));
        const int floor = profileFloorOf(prof, p.profileFloor);
        if (floor > 0) {
            int peak = 0, at = 0;
            for (int y = 0; y < int(prof.size()); ++y)
                if (prof[size_t(y)] > peak) { peak = prof[size_t(y)]; at = y; }
            int ylo, yhi;
            growRun(prof, at, floor, std::max(0, p.bandGapPx), &ylo, &yhi);
            if (yhi > ylo) row.textBand = cv::Rect(0, ylo, W, yhi - ylo + 1);
        }
    }

    // a slice width in strip pixels: the median of what was handed in, so a
    // single odd slice cannot set the scale for the row
    double pitch = 0;
    {
        std::vector<double> w;
        for (const cv::Vec2f &s : slices)
            if (s[1] > s[0]) w.push_back(double(s[1] - s[0]) * W);
        pitch = medianOf(w);
        if (pitch < 2) pitch = double(W) / std::max<size_t>(1, slices.size());
    }
    const int gapTol = std::max(1, int(std::lround(pitch * p.gapTolerance)));

    /*
     * The surface's own variation, measured where there is no ink and inside
     * this row's band only, so the lighting falloff outside the text does not
     * inflate it.
     */
    {
        cv::Mat notInk;
        cv::bitwise_not(row.ink(row.textBand), notInk);
        if (cv::countNonZero(notInk) > 16) {
            cv::Scalar m, sd;
            cv::meanStdDev(row.strip(row.textBand), m, sd, notInk);
            row.backgroundSigma = sd[0];
        }
    }

    for (size_t i = 0; i < slices.size(); ++i) {
        Glyph &g = row.glyphs[i];
        const cv::Vec2f &s = slices[i];
        if (!(s[1] > s[0])) { g.why = GlyphWhy::OutsideRow; continue; }

        // the window: the slice, grown by expandSlices on each side
        const double cx = 0.5 * (double(s[0]) + double(s[1])) * W;
        const double half = 0.5 * double(s[1] - s[0]) * W + p.expandSlices * pitch;
        int x0 = int(std::floor(cx - half)), x1 = int(std::ceil(cx + half));
        x0 = std::max(0, x0);
        x1 = std::min(W, x1);
        if (x1 - x0 < p.minSide) { g.why = GlyphWhy::OutsideRow; continue; }
        g.window = cv::Rect(x0, row.textBand.y, x1 - x0, row.textBand.height);

        const std::vector<int> cols = columnProfile(row.ink, g.window);
        const int cFloor = profileFloorOf(cols, p.profileFloor);
        if (cFloor == 0) { g.why = GlyphWhy::NoInkInWindow; continue; }

        /*
         * Start from the column nearest the slice centre that actually holds
         * ink. The centre itself can land in the hole of an O or between the two
         * strokes of an H, so a few columns of slack is needed -- but the search
         * never leaves the window, which is what stops a neighbour being adopted
         * when the expected character is simply absent.
         */
        const int cCentre = std::min(g.window.width - 1,
                                     std::max(0, int(std::lround(cx)) - x0));
        int start = -1;
        for (int d = 0; d < g.window.width; ++d) {
            const int a = cCentre - d, b = cCentre + d;
            if (a >= 0 && cols[size_t(a)] >= cFloor)                 { start = a; break; }
            if (b < g.window.width && cols[size_t(b)] >= cFloor)     { start = b; break; }
        }
        if (start < 0) { g.why = GlyphWhy::NoInkInWindow; continue; }

        int lo, hi;
        growRun(cols, start, cFloor, gapTol, &lo, &hi);
        const cv::Rect colBand(x0 + lo, row.textBand.y, hi - lo + 1, row.textBand.height);

        /*
         * The ink has to be WHERE THE RECOGNISER FIRED, not merely somewhere in
         * the window. The window deliberately reaches into both neighbours so a
         * wide character is not cut in half -- which means that when a character
         * is absent, the nearest ink in its window belongs to the character next
         * to it. Boxing that would turn a missing character into a measured,
         * healthy-looking one: a false PASS built by the geometry itself.
         *
         * So the run must overlap the slice. When it does not, that is reported
         * as off-slice and no box is produced.
         */
        {
            const double sliceW = std::max(1.0, double(s[1] - s[0]) * W);
            const int c0 = std::max(0, int(std::floor(cx - p.centreZone * sliceW)));
            const int c1 = std::min(W, int(std::ceil (cx + p.centreZone * sliceW)));
            const cv::Rect centre(c0, row.textBand.y, std::max(1, c1 - c0),
                                  row.textBand.height);
            if ((colBand & centre).width <= 0) { g.why = GlyphWhy::InkNotOnSlice; continue; }
        }

        // and now the vertical extent, inside those columns only
        const std::vector<int> rows = rowProfile(row.ink, colBand);
        const int rFloor = profileFloorOf(rows, p.profileFloor);
        if (rFloor == 0) { g.why = GlyphWhy::NoInkInWindow; continue; }
        int rStart = -1;
        {
            int peak = 0;
            for (int y = 0; y < int(rows.size()); ++y)
                if (rows[size_t(y)] > peak) { peak = rows[size_t(y)]; rStart = y; }
        }
        int ylo, yhi;
        growRun(rows, rStart, rFloor, gapTol, &ylo, &yhi);

        cv::Rect box(colBand.x, row.textBand.y + ylo, colBand.width, yhi - ylo + 1);
        box &= cv::Rect(0, 0, W, H);
        if (box.width < p.minSide || box.height < p.minSide) {
            g.why = GlyphWhy::TooSmall;
            continue;
        }

        g.box   = box;
        g.found = true;
        g.why   = GlyphWhy::Found;
        g.fillX = double(box.width)  / double(g.window.width);
        g.fillY = double(box.height) / double(std::max(1, row.textBand.height));

        // ── the measurements, all against the ROW's one threshold ───────────
        const cv::Mat gInk  = row.ink(box);
        const cv::Mat gGrey = row.strip(box);
        const int on = cv::countNonZero(gInk);
        if (on == 0) { g.found = false; g.why = GlyphWhy::NoInkInWindow; continue; }

        g.inkArea = double(on) / double(gInk.total());

        cv::Mat notInk;
        cv::bitwise_not(gInk, notInk);
        if (cv::countNonZero(notInk) > 0)
            g.contrast = std::fabs(cv::mean(gGrey, notInk)[0] - cv::mean(gGrey, gInk)[0]);

        /*
         * Marking, or an artefact of the threshold? Decided here, before any
         * ratio is computed, so a speck never takes part in the row's medians.
         */
        if (row.backgroundSigma > 0 && g.contrast < p.minSnr * row.backgroundSigma) {
            g.found = false;
            g.why   = GlyphWhy::BelowNoise;
            g.inkArea = g.contrast = 0;
            continue;
        }

        cv::Mat dist;
        cv::distanceTransform(gInk, dist, cv::DIST_L2, 3);
        g.strokeWidth = 2.0 * cv::mean(dist, gInk)[0];

        // the box, back on the part
        {
            std::vector<cv::Point2f> c = {
                {float(box.x),             float(box.y)},
                {float(box.x + box.width), float(box.y)},
                {float(box.x + box.width), float(box.y + box.height)},
                {float(box.x),             float(box.y + box.height)} };
            std::vector<cv::Point2f> back;
            cv::perspectiveTransform(c, back, inverse);
            for (const cv::Point2f &q : back)
                g.quad.push_back(cv::Point(int(std::lround(q.x)), int(std::lround(q.y))));
        }
    }

    /*
     * One place where the state is set, so no path can leave a glyph without
     * one and no caller has to infer it from `found`.
     */
    for (Glyph &g : row.glyphs) g.evidence = evidenceFor(g.why);

    {
        std::vector<double> a, c, s, w;
        for (const Glyph &g : row.glyphs)
            if (g.found) {
                a.push_back(g.inkArea); c.push_back(g.contrast);
                s.push_back(g.strokeWidth); w.push_back(double(g.box.width));
            }
        row.medianArea     = medianOf(a);
        row.medianContrast = medianOf(c);
        row.medianStroke   = medianOf(s);
        row.medianWidth    = medianOf(w);
    }

    row.ms = std::chrono::duration<double, std::milli>(
                 std::chrono::steady_clock::now() - t0).count();
    return row;
}

cv::Mat annotate(const Row &row)
{
    cv::Mat out;
    if (row.strip.empty()) return out;
    cv::cvtColor(row.strip, out, cv::COLOR_GRAY2BGR);
    for (const Glyph &g : row.glyphs) {
        if (g.window.width > 0)
            cv::rectangle(out, g.window, cv::Scalar(60, 60, 60), 1);
        if (!g.found) continue;
        // a box that fills its window may have been cut off by it: say so in colour
        const bool clipped = g.fillX > 0.95;
        cv::rectangle(out, g.box,
                      clipped ? cv::Scalar(0, 140, 255) : cv::Scalar(0, 220, 0), 1);
    }
    return out;
}

} // namespace glyphbox
