#ifndef VIZBOT_OCR_LINE_GROUPER_H
#define VIZBOT_OCR_LINE_GROUPER_H

/*  LineGrouper — finding lines of text by what characters have in common.
 *  ──────────────────────────────────────────────────────────────────────────
 *
 *  WHY THIS REPLACES PROFILING INK
 *
 *  The previous way of finding rows added up ink per scanline and looked for
 *  runs. That works on a clean crop and fails on a real region, and the failure
 *  was measured rather than imagined: pointed at a whole frame holding a part on
 *  a bright ring against a dark disc, it returned ONE band 1243 x 707 pixels and
 *  the recogniser read "0" from it.
 *
 *  Three fixes were tried and each was falsified. Band-level gates could not
 *  object, because at that scale the band genuinely looks like a row -- 1.8
 *  times wider than tall, 23% ink, crossing its own mean 8 times per character
 *  width. Dropping thick components did nothing, because flattening the
 *  background turns a solid disc into its outline, and an outline is as thin as
 *  a stroke. Dropping big components fires but changes nothing, because the disc
 *  carries surface texture at CHARACTER SIZE.
 *
 *  Scattered texture and a line of text have the same ink per scanline. What
 *  they do not have in common is the only thing that actually defines a line:
 *
 *      characters sit on a shared baseline, are about the same height as each
 *      other, and are spaced at a regular pitch
 *
 *  None of that survives being summed into a profile. So this groups the
 *  components themselves, and asks of each group whether it has those three
 *  properties. Texture does not: its pieces are scattered in height and
 *  irregular in spacing, so they never form a line, however much ink they add.
 *
 *  WHAT ELSE FALLS OUT OF IT
 *
 *  A line found this way arrives with its character count and pitch already
 *  measured, which the character-level layers need anyway -- so the same module
 *  serves both and there is one definition of "where the characters are".
 *
 *  EVERY TOLERANCE IS A FRACTION OF THE MEDIAN COMPONENT HEIGHT, never a pixel
 *  count. The marking supplies its own scale, so nothing here knows how big the
 *  text is, what it is made of, or what the camera was set to.
 *
 *  WHAT IT MUST BE GIVEN, AND WHY
 *
 *  A region roughly bounded to the text -- a detector box, or an operator's ROI
 *  around a marking. NOT a whole frame.
 *
 *  This is a measured precondition, not a preference. Run on whole 2448 x 2048
 *  frames of real parts, every scale candidate came back at three or four
 *  pixels, because on a frame where the marking is a small part of the picture
 *  the component population is overwhelmingly background and noise, and no
 *  statistic taken over it describes the characters. Every frame was refused as
 *  TEXT_TOO_SMALL or returned nonsense boxes a thousand pixels wide. The same
 *  frame, given a region bounded to its text, measured 26, 64 and 128 px at
 *  0.5x, 1x and 2x -- tracking the magnification almost exactly, and in 7, 30
 *  and 149 ms against 8 SECONDS for the whole frame at 2x.
 *
 *  That is why the pipeline is detector-guided: the detector proposes boxes and
 *  the grouping runs inside each one, so the surrounding part, fixture and
 *  shadow never enter the statistics. Handing this a whole frame is using it
 *  outside its contract, and it will fail loudly rather than quietly -- but it
 *  will fail.
 *
 *  ROTATION: text within about +-12 degrees of horizontal. A row at 90 degrees
 *  is not read; it needs an orientation declared by the recipe, which is a
 *  separate piece of work.
 *
 *  Pure: OpenCV only. No Qt, no engine, no models.
 */

#include <opencv2/opencv.hpp>

#include <string>
#include <vector>

namespace linegroup {

struct Params
{
    /*
     * Dots are joined into strokes before anything is labelled, by a kernel of
     * this many stroke widths. Dot-peen and dot-matrix marking is made of
     * separate impacts: without this, every dot is its own component, the
     * median "character" is a dot, and a real character is then many medians
     * tall and thrown away as structure.
     */
    double closeStrokes = 1.5;

    /*
     * How much of that closing is applied HORIZONTALLY.
     *
     * Closing equally in both directions bridges the gap between two adjacent
     * characters as readily as the gap between two impacts of the same stroke:
     * measured, a two-character string came back as ONE component and no line
     * at all. The gaps that need bridging are mostly vertical -- a dotted
     * stroke runs up and down -- while the gaps that must survive are
     * horizontal. So the kernel is taller than it is wide.
     */
    double closeHorizontalFrac = 0.35;

    /*
     * A component outside this band of the median height is not a character of
     * this marking. Generous on purpose: an ascender, a full stop and a
     * hyphen all belong to the same line.
     */
    double minHeightRatio = 0.18;
    double maxHeightRatio = 3.0;

    /* Far bigger than the median: a part edge, a ring, a shadow. */
    double structureExtentOverMedian = 5.0;

    /*
     * Two components are on the same line when their vertical extents overlap
     * by this fraction of the shorter one. Overlap rather than baseline
     * distance, so a comma and a capital letter still group.
     */
    double minVerticalOverlap = 0.35;

    /* A gap wider than this many pitches ends the line rather than widening it. */
    double maxGapInPitches = 3.5;

    /*
     * How irregular the spacing may be, as a fraction of the pitch.
     *
     * This is the test texture fails. Characters are laid out at a regular
     * pitch; scattered marks are not, and no amount of them accidentally
     * sharing a height makes them evenly spaced.
     */
    double maxPitchJitter = 0.60;

    /* A line needs at least this many characters to be called a line. */
    int minComponents = 2;

    /*
     * Below this character height the recogniser cannot resolve a character,
     * and the module says TEXT_TOO_SMALL rather than returning a line it knows
     * will read badly. A partial read of an unresolvable row looks downstream
     * exactly like missing characters on a good part, which is the worst way to
     * be wrong: it blames the part for the camera.
     *
     * A recipe parameter, because it is a property of the recogniser and the
     * optics rather than of this algorithm.
     */
    double minCharHeightPx = 10.0;

    /*
     * ---- The region is a tight text band ---------------------------------
     *
     * OFF by default, and only the caller knows. A text detector is trained to
     * put a box round ONE LINE of text, so inside such a box the band's own
     * height is a measurement of the text height -- and a candidate scale of
     * four pixels inside a fifty-pixel text box is not a small character, it is
     * a fragment of a large one.
     *
     * Measured on the development split: boxes that read had a median
     * component height of 0.56 of the box height; boxes refused as too small
     * had 0.08. The two populations do not overlap anywhere near the middle,
     * which is what makes the fraction usable as a prior.
     *
     * It must stay off for an operator's ROI. A hand-drawn box is loose by
     * definition -- that is the whole problem this pipeline exists to solve --
     * so its height says nothing about the text inside it, and applying this
     * there would refuse every correct scale.
     */
    bool   regionIsTextBand = false;

    /*
     * ---- Region-relative scale candidates, for ANY region -----------------
     *
     * Separate from the flag above, and this is the distinction that matters:
     *
     *   ADDING a candidate derived from the region's height is always safe.
     *   Selection is by the longest line, so an extra candidate can only be
     *   chosen if it explains more of the image than every other candidate.
     *
     *   DROPPING candidates below a fraction of the region's height is only
     *   valid when the region is known to be tight on the text.
     *
     * The first version of this did both together under `regionIsTextBand`,
     * which meant a loose operator ROI got neither -- and measured on a real
     * laser-marked tube, the SAME region the detector read as "V1M3893384"
     * came back from bypass mode as "characters are about 2 px tall". The
     * quantiles of the component heights all sat on speckle, and nothing
     * offered the trial a sensible alternative to try.
     */
    bool   addRegionScaleCandidates = true;

    /*
     * The band's height, in pixels, when the flag above is set. The caller
     * passes it rather than the module reading the image's height, because the
     * ink image handed in may have been padded.
     */
    double bandHeightPx = 0;

    /*
     * A character is at least this fraction of the band's height. Below it the
     * candidate is a fragment and is not tried at all.
     *
     * 0.25 rather than something nearer the measured 0.56 because the detector
     * grows its polygon (unclipRatio defaults to 2.0), a band can hold a short
     * second row, and a comma or a full stop is legitimately a fraction of the
     * line. It is a floor to exclude speckle, not an estimate of the height.
     */
    double minHeightOverBand = 0.25;

    /*
     * Fractions of the band height tried as scale candidates, so the right
     * answer is on the list even when no quantile of the component heights
     * lands near it. One row filling the band, one row inside a grown box, and
     * two rows sharing it.
     */
    std::vector<double> bandScaleFractions { 0.80, 0.55, 0.35 };

    /*
     * Fractions tried for a region that is NOT known to be a tight band --
     * an operator's ROI, which may hold a row occupying a tenth of its
     * height. Wider than the band set for that reason, and still far above
     * speckle: the smallest is a seventh of the region, where a fragment is
     * a fiftieth or less.
     */
    std::vector<double> regionScaleFractions { 0.80, 0.55, 0.35, 0.22, 0.14 };

    /* ── refusing early, before spending the time ────────────────────────
     *
     * The multi-scale trial runs over every pixel it is given, so a region far
     * larger than a line of text costs seconds and produces nothing usable --
     * measured: 0.5 to 8 seconds on whole frames, all refused or nonsense,
     * against 7 to 30 ms on a region bounded to its text.
     *
     * THE TEST IS A FRACTION OF THE FRAME, and that took three tries to get
     * right. An absolute pixel cap was rejected because it means one thing on a
     * 1332x990 camera and another on a 4096x3000 one. A component-count cap was
     * dropped because the populations overlap -- a scene read CORRECTLY produced
     * 579 components, a failing frame 896. A "how many character cells fit"
     * test was dropped because it needs a character size before one is known:
     * measured before the dots of a dot-peen character are joined it called
     * perfectly good dotted text ten thousand cells and refused it, and measured
     * after, it let a 2.4 megapixel region through.
     *
     * What does separate them, and transfers between cameras, is how much of
     * the PICTURE the region covers. A detector box round a line of text is a
     * small part of a frame; a whole frame is all of it. The caller always knows
     * the frame size, so it simply says.
     *
     * frameArea 0 means the caller did not say, and only the cost ceiling
     * applies -- deliberately permissive, because refusing on a guess would be
     * worse than being slow.
     */
    double frameArea        = 0;     // set by the caller; 0 = unknown
    double maxFrameFraction = 0.25;

    /*
     * A pure cost ceiling, far above any plausible region. Not a test for text:
     * it stops a pathological input spending minutes.
     */
    double maxRegionPixels = 2.0e7;

    int maxLines = 16;
};

struct Component
{
    cv::Rect box;
    int      area = 0;
    bool     kept = true;
    std::string droppedBecause;
};

struct Line
{
    cv::Rect box;                 // union of its members
    std::vector<int> members;     // indices into Result::components
    double medianHeight = 0;
    double pitch        = 0;      // median centre-to-centre spacing
    double pitchJitter  = 0;      // spread of the gaps, as a fraction of pitch
    double heightSpread = 0;      // spread of the heights, as a fraction of median
    double baselineDrift = 0;     // how far the bottoms wander, in median heights
    int    charCount    = 0;      // components; a touching pair counts once

    /* An estimate that survives touching characters: the line's width in
     * pitches, which does not care whether two characters share a component. */
    int    estimatedChars = 0;
};

enum class Why { Ok, EmptyInput, NoComponents, NoLine, TextTooSmall,
                 RegionTooLarge };

const char *whyName(Why w);

struct Result
{
    bool ok = false;
    Why  why = Why::EmptyInput;
    std::string detail;

    std::vector<Component> components;
    std::vector<Line>      lines;      // every plausible line, best first
    std::vector<double>    lineScale;  // the character height each was found at

    double medianHeightPx = 0;
    double strokePx       = 0;
    int    droppedAsStructure = 0;
    int    droppedBySize      = 0;
    int    scalesTried        = 0;
    double regionFrameFraction = 0; // how much of the frame it covered
    double ms = 0;
};

/*
 * `ink` is a binary image in which marking is non-zero, as the row finder's
 * own binarisation produces. Working from ink rather than grey keeps the
 * polarity decision in one place: by the time anything arrives here, "ink is
 * the minority class" has already been settled.
 */
/*
 * Grey to ink, with the background flattened at a scale taken from the MARKING
 * rather than from the region.
 *
 * The obvious rule -- flatten with a kernel sized to the region -- was in use
 * and was wrong, measurably. A detector box hugs one row, so it is short, and
 * on real frames most boxes are a fraction of a percent of the picture. A
 * kernel scaled to such a box comes out at eight pixels, which is narrower than
 * the strokes themselves: flattening then removes the stroke and leaves a thin
 * outline that breaks into fragments. Measured on one frame, the characters
 * came out at 8 px inside the detector's own box and 64 px in a larger region
 * of the SAME text.
 *
 * A background varies on a scale much larger than a stroke, so the kernel is
 * taken from the stroke width instead -- estimated from a first pass that uses
 * a deliberately large kernel, which can only remove illumination and cannot
 * hollow anything out. The result no longer depends on the shape of the box it
 * was handed, which is the property that was missing.
 */
cv::Mat inkOf(const cv::Mat &grey, double backgroundStrokes = 8.0);

Result group(const cv::Mat &ink, const Params &p = Params());

/* The components and lines drawn, for looking at. */
cv::Mat annotate(const cv::Mat &ink, const Result &r);

} // namespace linegroup

#endif // VIZBOT_OCR_LINE_GROUPER_H
