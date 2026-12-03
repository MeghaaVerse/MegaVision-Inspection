#ifndef OCR_ENGINE_BASE_H
#define OCR_ENGINE_BASE_H

/*  ocr_engine_base.h
 *  ─────────────────────────────────────────────────────────────────────────────
 *  OcrEngineBase — pure interface every OCR backend must implement.
 *
 *  Contract:
 *    1. initialize()  — load models, allocate sessions. Call once.
 *    2. runOCR()      — accepts a cropped BGR Mat, returns OcrRawResult.
 *                       Must be thread-safe (protect sessions with mutex).
 *    3. ~OcrEngineBase() — release all resources.
 *
 *  OcrRawResult carries raw boxes + texts + scores before any CharFilter
 *  or judge logic is applied. OcrTool consumes this struct and builds
 *  OcrRegionResult / OcrToolResult from it.
 *
 *  Why a separate raw result struct (not OcrToolResult directly)?
 *    The engine knows nothing about ROIs, fixtures, or judge methods.
 *    Keeping it dumb means swapping PaddleOCR for OpenVINO or Tesseract
 *    requires only a new subclass — OcrTool stays unchanged.
 */

#include <QString>
#include <algorithm>
#include <cstdlib>
#include <vector>
#include <string>
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

// ─────────────────────────────────────────────────────────────────────────────
// OcrRawResult — engine output before any tool-level processing
// ─────────────────────────────────────────────────────────────────────────────
struct OcrRawResult
{
    // Parallel vectors — index i is one detected text region
    std::vector<std::vector<cv::Point>> boxes;   // 4-point polygon per region
    std::vector<std::string>            texts;   // recognised string
    std::vector<std::vector<float>>     charScores; // confidence per character

    /*
     * Where each character sits inside its own detection crop, as a
     * {start, end} fraction of the crop's width.
     *
     * The recogniser is a CTC model: it reads the crop as a row of timesteps
     * and emits a character at the timestep where it saw one. That timestep
     * index IS a horizontal position -- it was simply being thrown away after
     * the character was appended. Keeping it is what lets the overlay box each
     * character separately, and lets an operator see which slice of pixels
     * produced which letter.
     *
     * Normalised to the crop rather than the padded canvas, so the caller does
     * not need to know the recogniser's input width or how much of it was
     * padding. Parallel to charScores: index i is one region, index j one
     * character of it.
     */
    std::vector<std::vector<cv::Vec2f>> charSpans;

    /*
     * The SECOND choice at each character's timestep, and its probability.
     *
     * A confidence on its own cannot separate a character the model is sure
     * of from one it guessed between two candidates: 0.61 for "2" reads very
     * differently when the runner-up is "3" at 0.33 than when it is "W" at
     * 0.002. The margin between the two is what industrial verification
     * judges on, and it is what catches 0/O/D and 1/I/L on stamped metal.
     *
     * Parallel to charScores: index i is one region, index j one character.
     * Empty string when the model offered no second candidate.
     */
    std::vector<std::vector<std::string>> charRunnerUp;
    std::vector<std::vector<float>>       charRunnerUpScores;

    /*
     * The recogniser's raw output grid, kept only when the caller asks for it.
     *
     * T timesteps by C classes, row-major, one entry per region. This is what
     * CtcAlign needs to score an EXPECTED string instead of reading an unknown
     * one, and it is the difference between "the reading disagrees" and "the
     * image disagrees, at position 7, by this margin".
     *
     * OFF by default: a 40 x 18385 grid is about 2.9 MB per region, and a
     * recipe that never aligns should not pay for it. Nothing is allocated and
     * no extra work is done when the flag is clear.
     *
     * `logitsAreProbabilities` says what the grid holds, so the aligner is told
     * rather than left to guess -- both engines emit a softmax, so it is true
     * for them, and CtcAlign verifies the claim rather than trusting it.
     *
     * `charTimesteps` is the timestep each emitted character fired at, which is
     * what binds a character to the ink underneath it.
     */
    std::vector<std::vector<float>> logits;        // per region, T*C row-major
    std::vector<int>                logitsT;       // per region
    std::vector<int>                logitsC;       // per region
    std::vector<std::vector<int>>   charTimesteps; // per region, per character
    bool logitsAreProbabilities = true;

    std::vector<float>                  scores;  // mean character confidence [0..1]

    // Timing breakdown (ms)
    double detTimeMs   = 0.0;
    double clsTimeMs   = 0.0;
    double recTimeMs   = 0.0;
    double totalTimeMs = 0.0;

    int count() const { return static_cast<int>(texts.size()); }
    bool empty() const { return texts.empty(); }
};

// ─────────────────────────────────────────────────────────────────────────────
// orderBoxCorners -- canonical TL, TR, BR, BL, shared by both engines.
//
// Detection builds every box from cv::minAreaRect -> rr.points(), whose first
// corner depends on the rectangle's angle: the same line of text comes back
// bottom-left first on one frame and top-left first on another. Nothing
// downstream re-sorted it, so the box was exported in whatever order the
// detector happened to produce.
//
// Recognition never noticed, because getRotatedCrop sorts its own copy before
// warping. The per-character overlay did: it walks each character's span along
// the top edge [0]->[1] and the bottom edge [3]->[2], so one rotation of the
// corner order turns that top edge into a SIDE edge, and every character cell
// comes out as a horizontal band across the whole string instead of a vertical
// slice -- a box filled with parallel lines, unlabelled because each band is a
// few pixels tall and drawCharBoxes skips text under 14 px. Which way it fell
// was luck, so two machines reading the same part drew different overlays.
//
// The same sum/difference trick getRotatedCrop already uses: top-left has the
// smallest x+y and bottom-right the largest; top-right has the largest x-y and
// bottom-left the smallest. A box whose corners do not resolve to four
// distinct indices is left exactly as it arrived -- guessing there would be
// worse than the detector's own order.
// ─────────────────────────────────────────────────────────────────────────────
inline void orderBoxCorners(std::vector<cv::Point> &box)
{
    if (box.size() != 4) return;

    int tl = 0, tr = 0, br = 0, bl = 0;
    int minSum  = box[0].x + box[0].y, maxSum  = minSum;
    int minDiff = box[0].x - box[0].y, maxDiff = minDiff;
    for (int i = 1; i < 4; ++i) {
        const int s = box[i].x + box[i].y;
        const int d = box[i].x - box[i].y;
        if (s < minSum)  { minSum  = s; tl = i; }
        if (s > maxSum)  { maxSum  = s; br = i; }
        if (d > maxDiff) { maxDiff = d; tr = i; }
        if (d < minDiff) { minDiff = d; bl = i; }
    }

    const int idx[4] = { tl, tr, br, bl };
    for (int a = 0; a < 4; ++a)
        for (int b = a + 1; b < 4; ++b)
            if (idx[a] == idx[b]) return;

    const std::vector<cv::Point> in = box;
    box[0] = in[tl]; box[1] = in[tr]; box[2] = in[br]; box[3] = in[bl];
}

// ─────────────────────────────────────────────────────────────────────────────
// sortBoxesReadingOrder -- reading order, shared by both engines.
//
// Detection returns boxes in contour-extraction order, which has nothing to do
// with where the text sits and changes as soon as the part moves. Recognising
// them in that order joined the words of one area differently from frame to
// frame ("XY789 AB1234" on one frame, "AB1234 XY789" on another), so a
// reference string could never match reliably.
//
// PaddleOCR's sorted_boxes(): top to bottom, then neighbours on the same line
// swapped into left-to-right order. One change: "same line" means the vertical
// centres are within half the shorter box's height. PaddleOCR compares the TOP
// edges against a fixed 10 px, which only holds for small text -- on the label
// frame the word boxes are ~70 px tall, their tops wander by more than 10 px
// along one line, and "8 bolts" was read after "match".
// ─────────────────────────────────────────────────────────────────────────────
inline void sortBoxesReadingOrder(std::vector<std::vector<cv::Point>> &boxes)
{
    // Twice the centre y, so it stays an integer.
    const auto centreY2 = [](const cv::Rect &r) { return 2 * r.y + r.height; };
    std::stable_sort(boxes.begin(), boxes.end(),
                     [&](const std::vector<cv::Point> &a, const std::vector<cv::Point> &b) {
                         const cv::Rect ra = cv::boundingRect(a), rb = cv::boundingRect(b);
                         return centreY2(ra) != centreY2(rb) ? centreY2(ra) < centreY2(rb)
                                                             : ra.x < rb.x;
                     });
    for (size_t i = 0; i + 1 < boxes.size(); ++i) {
        for (size_t j = i + 1; j-- > 0;) {          // j = i, i-1, ..., 0
            const cv::Rect a = cv::boundingRect(boxes[j]), b = cv::boundingRect(boxes[j + 1]);
            const bool sameLine =
                std::abs(centreY2(b) - centreY2(a)) < std::min(a.height, b.height);
            if (sameLine && b.x < a.x)
                std::swap(boxes[j], boxes[j + 1]);
            else
                break;
        }
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// textBandRows -- the rows a single line of text occupies, for bypass mode.
//
// With detection bypassed the operator's ROI goes straight to the recogniser,
// so any blank margin above or below the characters is squeezed into the
// model's 48 px input along with them and the glyphs lose height. Trimming to
// the band the text sits in gives the recogniser the full 48 px for the
// characters themselves.
//
// This used to pick the band by absolute brightness -- keep every row within
// 70% of the brightest row -- which silently assumes light characters on a
// dark ground. On a part marked dark-on-light it keeps the blank background
// and throws the characters away. Measured on a laser-marked tube, every ROI
// tried returned no text at all, while the same ROIs with the trim suppressed
// read the full part number at 0.99.
//
// Which way the ink runs is not knowable here, but "a row containing
// characters is a row that varies" holds either way: a blank margin is flat,
// a row crossing glyphs swings between ink and ground. So the band is chosen
// on per-row standard deviation, which reads the same on both polarities.
//
// Returns the full height whenever there is no band clearly worth trimming to.
// The recogniser copes with a loose crop; it cannot recover a character that
// was cropped off.
// ─────────────────────────────────────────────────────────────────────────────
inline cv::Rect textBandRows(const cv::Mat &image)
{
    const cv::Rect whole(0, 0, image.cols, image.rows);
    if (image.rows < 20) return whole;

    cv::Mat gray;
    if (image.channels() == 1) gray = image;
    else cv::cvtColor(image, gray, cv::COLOR_BGR2GRAY);

    std::vector<double> sd(gray.rows);
    for (int r = 0; r < gray.rows; ++r) {
        cv::Scalar m, s;
        cv::meanStdDev(gray.row(r), m, s);
        sd[r] = s[0];
    }

    const double peak = *std::max_element(sd.begin(), sd.end());
    if (peak < 5.0) return whole;        // nothing stands out; no band to find

    const double thresh = peak * 0.35;
    int r0 = 0, r1 = gray.rows - 1;
    for (int r = 0; r < gray.rows; ++r)      if (sd[r] >= thresh) { r0 = r; break; }
    for (int r = gray.rows - 1; r >= 0; --r) if (sd[r] >= thresh) { r1 = r; break; }

    const int pad = 8;
    r0 = std::max(0, r0 - pad);
    r1 = std::min(gray.rows - 1, r1 + pad);

    if (r1 - r0 < 10) return whole;
    return cv::Rect(0, r0, image.cols, r1 - r0 + 1);
}

// ─────────────────────────────────────────────────────────────────────────────
// OcrEngineBase
// ─────────────────────────────────────────────────────────────────────────────
class OcrEngineBase
{
public:
    virtual ~OcrEngineBase() = default;

    // Type key — must match OcrEngineFactory registration key.
    // Example: "paddle_ort", "openvino", "tesseract"
    virtual QString engineType() const = 0;

    // Load models / open sessions. Returns false on failure.
    virtual bool initialize() = 0;
    bool isInitialized() const { return m_initialized; }

    // Run OCR on a pre-cropped BGR image.
    // image must be CV_8UC3. Empty Mat → returns empty OcrRawResult.
    virtual OcrRawResult runOCR(const cv::Mat &image) = 0;

    // Optional: reconfigure thresholds without re-initializing.
    // Default implementations are no-ops — override as needed.
    virtual void setDetThreshold(float /*t*/) {}
    virtual void setBoxThreshold(float /*t*/) {}
    virtual void setRecThreshold(float /*t*/) {}
    virtual void setClsThreshold(float /*t*/) {}
    virtual void setUnclipRatio (float /*r*/) {}
    virtual void setMaxSideLen  (int   /*n*/) {}
    virtual void setUseClassification(bool /*b*/) {}
    virtual void setBypassDetection(bool /*b*/) {}

    // Recognition input width. false: every crop is squeezed or padded to the
    // model's stored 320 px (donor). true: PaddleOCR's rule -- height 48, width
    // from the crop's own aspect ratio, never narrower than 320 -- so a long
    // phrase keeps its letter spacing. Set before initialize().
    virtual void setRecDynamicWidth(bool /*b*/) {}
    // Where recognition crops come from. false: the contrast-stretched,
    // sharpened image detection ran on (donor). true: the untouched input, as
    // PaddleOCR does.
    virtual void setRecFromOriginal(bool /*b*/) {}

    /*
     * The characters a part may actually carry. Empty = the model's whole
     * dictionary, which is what this shipped with.
     *
     * The recogniser was trained with a PP-OCRv5 dictionary of 18,383 classes:
     * CJK, kana, fullwidth forms, punctuation, both letter cases. A part
     * stamped with "0-9 A-Z" can match exactly 36 of those, and the other
     * 18,347 can only ever be wrong -- yet they compete for the softmax at
     * every timestep. Measured on a clean synthetic marking, the runner-up for
     * "A" was "a", for "B" was "b", and for "2" was the FULLWIDTH "２". Those
     * are not the mistakes a stamped part makes; they are dictionary noise
     * crowding out the competitor that matters.
     *
     * Restricting the decode to the declared set does two things. The reading
     * gets more accurate, because a glyph can no longer be claimed by a class
     * the part could not be carrying. And the runner-up becomes meaningful:
     * with lowercase and fullwidth gone, the second choice for "0" is "O" or
     * "D" -- the confusion that actually threatens a verification, and the one
     * a confidence margin can be set against.
     *
     * Set before initialize() or after; it only rebuilds an index list.
     */
    virtual void setCharWhitelist(const std::string & /*chars*/) {}

    /*
     * Keep the raw recognition grid on the result. Off by default; turning it
     * on costs memory and nothing else.
     */
    virtual void setRetainLogits(bool /*on*/) {}

    /*
     * The class list the recogniser decodes into: index 0 is the CTC blank,
     * then the dictionary, then a space. Needed to turn an expected string into
     * the class ids CtcAlign works in. Empty before initialize().
     */
    virtual const std::vector<std::string> &charList() const
    {
        static const std::vector<std::string> none;
        return none;
    }

protected:
    bool m_initialized = false;
};

#endif // OCR_ENGINE_BASE_H
