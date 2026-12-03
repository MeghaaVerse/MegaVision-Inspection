#ifndef VIZBOT_OCR_READ_PIPELINE_H
#define VIZBOT_OCR_READ_PIPELINE_H

/*  ReadPipeline — the whole read path, in one place, as glue.
 *  ──────────────────────────────────────────────────────────────────────────
 *
 *  Every stage of this already existed and was tested on its own. What did not
 *  exist was the path: the stages were only ever joined inside an offline tool,
 *  and the production tool called none of them. So this is the join, and
 *  nothing else. It adds no algorithm, no threshold and no tuning -- it carries
 *  data across boundaries and records what happened at each one.
 *
 *      region  ->  detector  ->  per box: grouper  ->  candidates
 *              ->  recognise ->  align to a reference  ->  ink evidence
 *              ->  verdict
 *
 *  WHY THE DETECTOR COMES FIRST
 *
 *  Because the grouper cannot work on a whole frame, which is measured rather
 *  than assumed: on real frames every scale candidate came back at three or
 *  four pixels, because where the marking is a small part of the picture the
 *  components are overwhelmingly background. The detector's job is to hand the
 *  grouper a region small enough to have character statistics worth taking.
 *
 *  WHY SELECTION IS BY MATCH
 *
 *  Where a reference string is given, the candidate that best matches it wins.
 *  Choosing on image quality alone cannot tell a crisp row carrying the wrong
 *  text from the right one, and on a part with several rows that is the whole
 *  difference between reading the part number and reading the date code. With
 *  no reference there is nothing to match, so the choice falls back to the
 *  row's own quality and the report says so.
 *
 *  WHAT IT WILL NOT DO
 *
 *  Produce a PASS from an uncalibrated recipe. The verdict layer refuses, and
 *  that refusal travels out intact: this reports EVALUATION, never a verdict,
 *  until Teach has given the recipe limits measured from good parts.
 */

#include "CharClassifier.h"
#include "CharSegment.h"
#include "CtcAlign.h"
#include "FontLibrary.h"
#include "FormatTemplate.h"
#include "GlyphBoxes.h"
#include "LineGrouper.h"
#include "OcrEngineBase.h"
#include "VerifyString.h"

#include <opencv2/opencv.hpp>

#include <string>
#include <vector>

namespace readpipe {

/*
 * How the region to read is arrived at.
 *
 * The detector is not always the right way to find text, and on two of the
 * three families measured here it is actively the wrong one -- it does not
 * detect an isolated single character at all, and on a frame where the marking
 * is a small part of the picture it spends 1.8 seconds to propose boxes that
 * are mostly noise. When the operator or the fixture already knows where the
 * marking is, saying so is both faster and more reliable than asking a network
 * to rediscover it.
 */
enum class Mode {
    /*
     * The operator's ROI IS the text region. No detection at all: the region
     * goes straight to the grouper. This is the path for a single-character
     * marking, which the detector cannot find, and the cheapest path there is.
     */
    Bypass,

    /*
     * The region comes from the fixture, which has already located the part.
     * Identical to Bypass once the region exists; kept separate so the report
     * says where the region came from.
     */
    FixtureBounded,

    /* The detector proposes boxes inside the ROI. */
    Detector
};

const char *modeName(Mode m);

/*
 * HOW the characters are read, once the region is known.
 *
 * These are two different answers to "what is on this part", and the third is
 * both of them.
 */
enum class Reader {
    /*
     * One line recogniser over the whole row. What ships today. Fast, strong
     * on text in general, and it never has to commit to where a character is
     * -- measured here, three visibly faded characters came back with every
     * posterior at 1.000.
     */
    Line,

    /*
     * The row is cut into characters by image processing first, then each cell
     * is classified against what this recipe was taught. This is how
     * industrial character verification has always worked. It needs a font
     * library; with none it refuses rather than falling back.
     */
    Char,

    /*
     * Both, bound together, and ANY disagreement is an NG.
     *
     * Not a vote and not a fallback. The two methods fail differently -- the
     * line reader reads through damage, the character path mis-cuts touching
     * glyphs -- so where they agree the reading is corroborated by two
     * independent routes, and where they disagree nobody knows what is on the
     * part. Recommended once a font library exists.
     */
    Hybrid
};

const char *readerName(Reader r);

/*
 * WHICH row counts, when a region holds several.
 *
 * `BestMatch` is the default and the only one of these that cannot be fooled
 * by a crisp row carrying the WRONG text. On a part marked with both a part
 * number and a date code, every other policy here is a coin toss between them
 * -- the date code is frequently the sharper, taller, inkier row.
 *
 * The rest exist because a recipe with no expected string has nothing to match
 * against, and because an operator who knows their part may know which row is
 * which. They are an operator's override, not an improvement, and the report
 * says so whenever one of them picks the row.
 */
enum class RowPolicy {
    BestMatch,   // the row that best matches a reference. The default.
    Sharpest,    // most edge energy for its own contrast
    Tallest,     // greatest row height
    MostInk,     // highest ink fraction
    AllRows      // judge every row; report the WORST, so a failure cannot hide
};

const char *rowPolicyName(RowPolicy p);

struct Params
{
    Mode mode = Mode::Detector;

    /*
     * LINE by default, so nothing changes for a recipe nobody has touched.
     * CHAR and HYBRID need a classifier; see `classifier` below.
     */
    Reader reader = Reader::Line;

    /*
     * The recipe's trained classifier. NOT OWNED and may be null.
     *
     * Null in CHAR or HYBRID mode is a refusal, not a fallback to LINE: an
     * operator who chose character-by-character verification and silently got
     * line reading would believe they had a check they do not have.
     */
    const charclass::Classifier *classifier = nullptr;

    /* The shape the reading must have. Empty means free text. */
    format::Template formatTemplate;

    /* Which row counts. BestMatch unless an operator overrode it. */
    RowPolicy rowPolicy = RowPolicy::BestMatch;

    /* How many lines are read per frame before giving up. A cap on cost, not a
     * judgement: the selector below decides which one counts. */
    int topK = 3;

    /* Passed to the grouper so it can refuse a region that is really a frame. */
    double maxFrameFraction = 0.25;

    /* Padding round a line before recognition, in line heights. A band cut
     * exactly at the ink clips ascenders, and the recogniser then reads a
     * different character. */
    double cropPadFrac = 0.20;

    /*
     * A hard ceiling on one frame. NOT a budget -- it sits far above any
     * sensible cycle time -- but a promise that an inspection cannot run for
     * tens of seconds and leave an operator waiting with no answer. Measured
     * before this existed: one frame took 68 seconds.
     */
    double maxTotalMs = 15000.0;

    /*
     * The area of the frame the region was cut from, when the caller cropped
     * before calling.
     *
     * The size guards ask "is this a marking, or has somebody handed me a
     * picture?", and they answer it as a fraction of the frame. A caller that
     * crops the operator's ROI and then passes the crop destroys that
     * question: the region is 100% of what the tool can see however small the
     * operator's box was, so every such read was refused as "too large" --
     * including the tightly drawn single-character box that bypass mode exists
     * to serve.
     *
     * Saying how big the original frame was restores the real ratio. Zero
     * means the caller passed a whole frame and the region within it, so the
     * tool measures against what it was given.
     */
    double sourceFrameArea = 0.0;

    linegroup::Params group;
    glyphbox::Params  boxes;
    charseg::Params   segment;
    charclass::Params classify;
    ctc::AlignParams  align;
    verify::Limits    limits;      // uncalibrated by default: no verdict
};

/* One detector box, and what was found inside it. */
struct BoxReport
{
    cv::Rect rect;
    double   frameFraction = 0;
    bool     refusedByGuard = false;
    std::string grouperWhy;        // when no line came out
    int      linesFound = 0;
    double   charHeightPx = 0;
    double   groupMs = 0;
};

/* One line that was actually read. */
struct Candidate
{
    int     boxIndex = -1;
    cv::Rect crop;                 // what was handed to the recogniser, in frame coords
    /*
     * The line's own box, BEFORE the recognition padding was added. The
     * padded crop is this code's own and says nothing about where the marking
     * stops, so the ROI-truncation test has to use this one.
     */
    cv::Rect lineBox;
    std::string text;
    double  conf = 0;
    double  recogniseMs = 0;

    bool    aligned = false;
    double  gapPerChar = 0;        // diagnostic only, never a verdict input
    ctc::AlignResult align;
    int     matchedReference = -1;


    glyphbox::Row glyphs;
    double  evidenceMs = 0;

    /*
     * The characters the recogniser actually emitted, with where it saw them.
     *
     * Separate from the verdict's per-character evidence, which only exists
     * where a reference ALIGNED. With no expected string nothing aligns, and a
     * report then had nothing per-character to show at all -- which is wrong
     * for the commonest case of all, an operator looking at a new part to find
     * out what it reads.
     *
     * These are READ characters, not verified ones. The box comes from the
     * recogniser's own timestep span, so it says where the model thinks the
     * character is, and the score is its confidence. Neither is evidence about
     * the part: that needs a reference and a calibrated recipe.
     */
    struct ReadChar
    {
        std::string label;
        double   score = 0;
        cv::Rect box;              // frame coordinates
        std::string runnerUp;
        double   runnerUpScore = 0;
    };
    std::vector<ReadChar> readChars;

    /* ---- the character-by-character path, in CHAR and HYBRID ------------- */

    bool    segmented = false;
    charseg::Result cells;
    std::vector<charclass::Prediction> cellLabels;  // parallel to cells.cells
    std::string charText;          // what the cells spell, "?" for an UNKNOWN cell
    double  segmentMs = 0, classifyMs = 0;

    /*
     * HYBRID: cell i is bound to emitted character `boundTo[i]`, or -1.
     * Monotonic, so the binding cannot cross -- the characters are in order on
     * the part and any binding that reorders them is wrong by construction.
     */
    std::vector<int> boundTo;
    bool    readersCompared = false;
    bool    readersAgree = true;
    std::string readerDisagreement;

    /* The format check on whichever text this candidate carries. */
    bool    formatChecked = false;
    format::Check formatCheck;
};

struct Timing
{
    double detectMs = 0, groupMs = 0, recogniseMs = 0, alignMs = 0,
           evidenceMs = 0, segmentMs = 0, classifyMs = 0, totalMs = 0;
    int    recognitions = 0;

    /* One line for a log or a UI field, naming where the time went. */
    std::string summary() const;
};

struct Result
{
    bool ok = false;
    verify::Reason reason = verify::Reason::NoText;
    std::string detail;

    std::vector<BoxReport> boxes;
    std::vector<Candidate> candidates;
    int chosen = -1;
    std::string chosenBecause;

    /* Present only when a reference was given AND the recipe is calibrated.
     * Otherwise the caller reports EVALUATION and shows the evidence. */
    bool haveVerdict = false;
    verify::Verdict verdict;

    Timing timing;
};

/*
 * `roi` empty means the whole frame -- which the guard will almost certainly
 * refuse, and should: it is the operator's job to say roughly where to look.
 * `references` may be empty, in which case nothing is aligned and the report is
 * a reading with per-character evidence and no correctness.
 */
Result run(OcrEngineBase &engine,
           const cv::Mat &frame,
           const cv::Rect &roi,
           const std::vector<std::string> &references,
           const Params &params = Params());

/* The frame with boxes, lines, the chosen row and per-character status drawn. */
cv::Mat annotate(const cv::Mat &frame, const Result &r,
                 const std::vector<std::string> &labels = {});

} // namespace readpipe

#endif // VIZBOT_OCR_READ_PIPELINE_H
