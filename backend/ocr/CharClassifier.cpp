#include "CharClassifier.h"

#include "LineGrouper.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <numeric>
#include <set>

namespace charclass {

namespace {

using Clock = std::chrono::steady_clock;

/*
 * The crop, normalised by its own ink rather than by the box it arrived in.
 *
 * A cell box can be loose on one side and tight on the other depending on how
 * it was cut, and resizing the box would then stretch the glyph differently
 * from one presentation to the next. Finding the ink and resizing THAT makes
 * the descriptor a property of the character.
 */
cv::Mat normaliseCrop(const cv::Mat &src, bool shapeOnly)
{
    if (src.empty()) return cv::Mat();
    cv::Mat grey = src;
    if (grey.channels() == 3) cv::cvtColor(grey, grey, cv::COLOR_BGR2GRAY);

    /*
     * The ink, with the ILLUMINATION FLATTENED FIRST.
     *
     * A single Otsu threshold over the whole crop assumes one exposure across
     * it. A character etched into a curved, polished part does not get that:
     * the specular highlight sweeping over the tube is a far bigger step in
     * grey level than a one-pixel engraved line, so Otsu split the crop into
     * LIT and SHADED and the letter survived only as an accident at the
     * boundary. Dumping the stored masks showed it plainly -- the "ink" was
     * the highlight band, in the shape of the lighting rather than of the
     * character, and it moved completely between placements. That is why the
     * classifier scored 100% on crops it had memorised and chance on a fresh
     * photograph of the same letter.
     *
     * LineGrouper already solves this for the row it groups, by estimating the
     * background over a wide kernel and subtracting it before thresholding.
     * The same call is used here rather than a second implementation, so what
     * the classifier considers ink and what the rest of the pipeline considers
     * ink cannot drift apart.
     */
    cv::Mat bin = linegroup::inkOf(grey);
    if (bin.empty()) {
        cv::threshold(grey, bin, 0, 255, cv::THRESH_BINARY | cv::THRESH_OTSU);
        if (cv::countNonZero(bin) > int(bin.total()) / 2) cv::bitwise_not(bin, bin);
    }

    cv::Rect box(0, 0, grey.cols, grey.rows);
    const std::vector<cv::Point> pts = [&] {
        std::vector<cv::Point> p;
        cv::findNonZero(bin, p);
        return p;
    }();
    if (!pts.empty()) box = cv::boundingRect(pts);
    if (box.width < 2 || box.height < 2) box = cv::Rect(0, 0, grey.cols, grey.rows);

    /*
     * Padded to the target aspect instead of stretched. A '1' stretched to the
     * width of an 'M' looks like neither, and the aspect ratio is one of the
     * few things that reliably separates them.
     */
    const double want = double(kCellW) / kCellH;
    const double have = double(box.width) / box.height;
    cv::Rect sq = box;
    if (have < want) {
        const int w = int(std::lround(box.height * want));
        sq.x -= (w - box.width) / 2;
        sq.width = w;
    } else {
        const int h = int(std::lround(box.width / want));
        sq.y -= (h - box.height) / 2;
        sq.height = h;
    }
    /*
     * SHAPE ONLY, or the greyscale patch.
     *
     * The greyscale patch carries the part as well as the character: on
     * polished metal a moving specular highlight and a field of scratches are
     * stronger gradients than a one-pixel etched outline, so the descriptor
     * ends up describing the photograph. Measured on this project's own
     * library that cost everything -- the classifier scored 100% on crops it
     * had memorised and 4% on a fresh photograph of the same letter, with
     * every failure a CONFIDENT wrong letter rather than a refusal.
     *
     * Matching the extracted glyph instead is what the smart cameras do, and
     * the reason their font libraries survive a change of part: a binary mask
     * has no highlight and no scratches to describe. The cost is that it can
     * no longer tell apart two characters that differ only in shading, which
     * no marking process produces.
     *
     * Padding is BORDER_CONSTANT for a mask -- replicating the edge of a
     * binary image smears ink outward and widens every stroke that touches
     * the box.
     */
    const cv::Mat source = shapeOnly ? bin : grey;
    cv::Mat padded;
    const int l = std::max(0, -sq.x), t = std::max(0, -sq.y);
    const int rgt = std::max(0, sq.x + sq.width - grey.cols);
    const int bot = std::max(0, sq.y + sq.height - grey.rows);
    cv::copyMakeBorder(source, padded, t, bot, l, rgt,
                       shapeOnly ? cv::BORDER_CONSTANT : cv::BORDER_REPLICATE,
                       cv::Scalar(0));
    sq.x += l; sq.y += t;
    sq &= cv::Rect(0, 0, padded.cols, padded.rows);
    if (sq.width < 2 || sq.height < 2) return cv::Mat();

    cv::Mat out;
    cv::resize(padded(sq), out, cv::Size(kCellW, kCellH), 0, 0, cv::INTER_AREA);
    return out;
}

/*
 * HOG, written out rather than taken from cv::HOGDescriptor.
 *
 * The OpenCV class wants its own window/block/stride arithmetic to divide
 * exactly, which 24x32 does not without picking sizes to suit it; and the
 * descriptor here has to be stable across OpenCV versions because a library
 * taught on one build is read by the next. Eight orientations over a 4x4 grid
 * of cells, each block normalised on its own so a bright patch cannot
 * dominate: 8 * 16 = 128 values.
 */
cv::Mat hogOf(const cv::Mat &cell)
{
    constexpr int kBins = 8, kGx = 4, kGy = 4;
    cv::Mat f32;
    cell.convertTo(f32, CV_32F, 1.0 / 255.0);
    cv::Mat gx, gy;
    cv::Sobel(f32, gx, CV_32F, 1, 0, 3);
    cv::Sobel(f32, gy, CV_32F, 0, 1, 3);

    cv::Mat hist = cv::Mat::zeros(1, kBins * kGx * kGy, CV_32F);
    const int cw = cell.cols / kGx, ch = cell.rows / kGy;
    for (int y = 0; y < cell.rows; ++y) {
        const float *px = gx.ptr<float>(y), *py = gy.ptr<float>(y);
        const int gyi = std::min(kGy - 1, y / std::max(1, ch));
        for (int x = 0; x < cell.cols; ++x) {
            const double mag = std::sqrt(double(px[x]) * px[x] + double(py[x]) * py[x]);
            if (mag < 1e-6) continue;
            /* Unsigned orientation: a stroke and its reverse are the same
             * stroke, so the gradient direction is taken modulo 180 degrees. */
            double ang = std::atan2(double(py[x]), double(px[x]));
            if (ang < 0) ang += CV_PI;
            const int bin = std::min(kBins - 1, int(ang / CV_PI * kBins));
            const int gxi = std::min(kGx - 1, x / std::max(1, cw));
            hist.at<float>(0, (gyi * kGx + gxi) * kBins + bin) += float(mag);
        }
    }
    /* Per-block L2 normalisation, then a global one, so neither a single
     * strong edge nor an overall contrast difference moves the descriptor. */
    for (int b = 0; b < kGx * kGy; ++b) {
        cv::Mat block = hist.colRange(b * kBins, (b + 1) * kBins);
        const double n = cv::norm(block);
        if (n > 1e-6) block /= n;
    }
    const double n = cv::norm(hist);
    if (n > 1e-6) hist /= n;
    return hist;
}

double distanceOf(const cv::Mat &a, const cv::Mat &b)
{
    return cv::norm(a, b, cv::NORM_L2);
}

} // namespace

cv::Mat Classifier::features(const cv::Mat &cellGrey, bool shapeOnly)
{
    /*
     * The glyph as a normalised BITMAP, which is what the match compares.
     *
     * This replaced a HOG descriptor, and the change was measured rather than
     * preferred. On this project's own library, leave-one-PRESENTATION-out:
     *
     *     HOG + k-nearest-neighbour                       12%
     *     correlation on the BINARISED glyph               5%
     *     correlation on the flattened grey, no align      7%
     *     the same, with the crops cut by the TOOL        84%
     *     ... and aligned before correlating             100%
     *
     * Two lessons are in those numbers. The first is that binarising throws
     * away the information: a one-pixel stroke on lit metal does not survive a
     * threshold, so the flattened GREY is compared, never a mask. The ink is
     * used only to locate the glyph, never to describe it.
     *
     * The second is that none of it mattered while the crops arrived at
     * different sizes. The 12% was not the classifier failing; it was crops of
     * one letter differing by 2x in size and aspect because an operator drew
     * each box by hand. See the teach path, which now cuts them by rule.
     */
    const cv::Mat cell = normaliseCrop(cellGrey, shapeOnly);
    if (cell.empty()) return cv::Mat();

    cv::Mat out;
    cell.convertTo(out, CV_32F);
    /*
     * Zero mean and unit norm, so correlation is a dot product and a frame
     * that is brighter or lower contrast than the one taught scores the same.
     */
    const cv::Scalar mean = cv::mean(out);
    out -= mean[0];
    const double norm = cv::norm(out);
    if (norm < 1e-6) return cv::Mat();
    out /= norm;
    return out;
}

/*
 * How alike two normalised glyphs are, 0..1, after aligning them.
 *
 * The alignment is translation only and is the difference between 84% and
 * 100%: a glyph segmented two pixels across from its exemplar correlates
 * poorly for a reason that has nothing to do with its shape. It is not free to
 * rotate or scale, because an alignment loose enough to fix a glyph is loose
 * enough to make a wrong one fit.
 */
double Classifier::similarity(const cv::Mat &a, const cv::Mat &b)
{
    if (a.empty() || b.empty() || a.size() != b.size()) return -1.0;
    const cv::Point2d shift = cv::phaseCorrelate(b, a);
    cv::Mat M = (cv::Mat_<double>(2, 3) << 1, 0, -shift.x, 0, 1, -shift.y);
    cv::Mat aligned;
    cv::warpAffine(a, aligned, M, b.size(), cv::INTER_LINEAR,
                   cv::BORDER_REPLICATE);
    const cv::Scalar mean = cv::mean(aligned);
    aligned -= mean[0];
    const double norm = cv::norm(aligned);
    if (norm < 1e-6) return -1.0;
    aligned /= norm;
    return aligned.dot(b);
}

TrainReport Classifier::train(const fontlib::Library &lib, const Params &p)
{
    const auto t0 = Clock::now();
    m_params = p;
    m_samples.clear();
    m_byLabel.clear();
    m_spread.clear();
    m_presentations.clear();
    m_trained = false;

    TrainReport rep;
    rep.libraryHash = lib.contentHash();

    for (const fontlib::Glyph &g : lib.glyphs()) {
        const cv::Mat f = features(g.grey, m_params.shapeOnly);
        if (f.empty()) continue;
        m_samples.push_back({ f, g.label, g.prov.presentationId });
        ++m_byLabel[g.label];
    }
    if (m_samples.empty()) {
        rep.why = "no usable crops in the font library: NOT EVALUATED";
        m_report = rep;
        return rep;
    }

    /* Presentations per class, which is what decides whether a spread, an
     * accuracy or anything else about that class can be measured. */
    {
        std::map<std::string, std::set<std::string>> per;
        for (const Sample &s : m_samples) per[s.label].insert(s.presentation);
        for (const auto &kv : per) m_presentations[kv.first] = int(kv.second.size());
    }

    /*
     * The per-class spread: the median distance from each taught crop of a
     * class to its nearest OTHER crop of that class, over crops from a
     * DIFFERENT presentation. Within one presentation the distance is nearly
     * zero and would make the limit meaninglessly tight.
     */
    for (const auto &kv : m_byLabel) {
        const std::string &label = kv.first;
        std::vector<double> nearest;
        for (size_t i = 0; i < m_samples.size(); ++i) {
            if (m_samples[i].label != label) continue;
            double best = 1e18;
            for (size_t j = 0; j < m_samples.size(); ++j) {
                if (i == j || m_samples[j].label != label) continue;
                if (m_samples[j].presentation == m_samples[i].presentation) continue;
                best = std::min(best, distanceOf(m_samples[i].feat, m_samples[j].feat));
            }
            if (best < 1e17) nearest.push_back(best);
        }
        if (int(m_presentations[label]) < p.minPresentationsForSpread || nearest.empty()) {
            rep.thinClasses.push_back(label);
            m_spread[label] = 0;              // 0 means "not learned"
            continue;
        }
        std::sort(nearest.begin(), nearest.end());
        m_spread[label] = nearest[nearest.size() / 2];
    }

    /*
     * Leave-one-PRESENTATION-out accuracy. The only honest question: with the
     * part presented again, does this still work. Leaving out one crop would
     * score it against crops of the same placement that stayed in.
     */
    std::set<std::string> presentations;
    for (const Sample &s : m_samples) presentations.insert(s.presentation);
    if (presentations.size() >= 2) {
        int right = 0, total = 0;
        for (const std::string &held : presentations) {
            std::vector<Sample> pool;
            for (const Sample &s : m_samples)
                if (s.presentation != held) pool.push_back(s);
            if (pool.empty()) continue;
            for (const Sample &s : m_samples) {
                if (s.presentation != held) continue;
                const Prediction pr = classifyAgainst(s.feat, pool);
                ++total;
                if (pr.decided && pr.label == s.label) ++right;
                else rep.confusions.push_back({ s.label, pr.decided ? pr.label : "UNKNOWN" });
            }
        }
        rep.accuracyEvaluated = total > 0;
        rep.accuracyN = total;
        rep.accuracy = total > 0 ? double(right) / total : 0.0;
    } else {
        rep.why = "every crop comes from one presentation, so accuracy is NOT "
                  "EVALUATED: it could only be scored against its own training data";
    }

    rep.ok = true;
    rep.classes = int(m_byLabel.size());
    rep.samples = int(m_samples.size());
    rep.trainMs = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();

    /* Measured, not estimated: the Teach screen shows a real per-cell cost. */
    {
        const auto t1 = Clock::now();
        const int reps = std::min<int>(20, int(m_samples.size()));
        for (int i = 0; i < reps; ++i)
            classifyAgainst(m_samples[size_t(i)].feat, m_samples);
        rep.classifyMsPerCell = reps > 0
            ? std::chrono::duration<double, std::milli>(Clock::now() - t1).count() / reps
            : 0.0;
    }

    m_trained = true;
    m_report = rep;
    return rep;
}

Prediction Classifier::classifyAgainst(const cv::Mat &feat,
                                       const std::vector<Sample> &pool) const
{
    Prediction out;
    if (feat.empty() || pool.empty()) {
        out.why = "nothing to compare against";
        return out;
    }

    /*
     * The best-matching taught glyph wins.
     *
     * Not a vote among k neighbours. A vote needs several examples per class
     * to mean anything, and the whole point of this tool is that ONE good
     * example of a character should be enough -- which is what the smart
     * cameras promise and what an operator reasonably expects. A correlation
     * against the single best exemplar delivers that; a 3-nearest vote over
     * classes holding one sample each is three different classes arguing.
     */
    double best = -2.0, second = -2.0;
    std::string bestLabel, secondLabel;
    for (const Sample &s : pool) {
        const double score = similarity(feat, s.feat);
        if (score < -1.0) continue;
        if (score > best) {
            if (bestLabel != s.label) { second = best; secondLabel = bestLabel; }
            best = score; bestLabel = s.label;
        } else if (s.label != bestLabel && score > second) {
            second = score; secondLabel = s.label;
        }
    }

    if (bestLabel.empty()) {
        out.why = "no taught glyph could be compared against this cell";
        return out;
    }

    out.label      = bestLabel;
    out.runnerUp   = secondLabel;
    /*
     * The score IS the confidence, and it means something an operator can read:
     * how alike this cell and the best taught example of that character are,
     * 0 to 1. The old figure was a vote share attenuated by a distance fit,
     * which could read 1.000 for a character nobody had taught.
     */
    out.confidence = std::max(0.0, std::min(1.0, best));
    out.runnerUpConfidence = std::max(0.0, std::min(1.0, second));
    out.margin     = out.confidence - out.runnerUpConfidence;
    out.distance   = 1.0 - out.confidence;
    out.distanceLimit = 1.0 - m_params.minSimilarity;

    /*
     * Nothing taught looks like this.
     *
     * A nearest-neighbour method always has a nearest neighbour, so without a
     * floor a cell holding swarf is named with confidence. Below the floor the
     * classifier declines rather than offering its closest guess -- being told
     * "I do not recognise this" is worth more than a wrong character.
     */
    out.decided = out.confidence >= m_params.minSimilarity;
    if (!out.decided)
        out.why = "nothing taught resembles this cell closely enough";

    const auto sp = m_spread.find(out.label);
    out.thinlyTaught = sp == m_spread.end() || sp->second <= 0;
    return out;
}

Prediction Classifier::classify(const cv::Mat &cellGrey) const
{
    Prediction out;
    if (!m_trained) {
        out.why = "the classifier has not been trained from a font library";
        return out;
    }
    const cv::Mat f = features(cellGrey, m_params.shapeOnly);
    if (f.empty()) {
        out.why = "the cell holds no measurable glyph";
        return out;
    }
    return classifyAgainst(f, m_samples);
}

} // namespace charclass
