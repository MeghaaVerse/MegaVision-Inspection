#ifndef VIZBOT_OCR_CHAR_SEGMENT_H
#define VIZBOT_OCR_CHAR_SEGMENT_H

/*  CharSegment — cut a row into characters BEFORE anything is recognised.
 *  ──────────────────────────────────────────────────────────────────────────
 *
 *  This is the other way to verify a marking, and the one industrial character
 *  verification has always used: find the characters with image processing,
 *  then ask of each one "is this an A?" -- rather than asking a sequence model
 *  to read the line and hoping its idea of where one character ends matches
 *  the part's.
 *
 *  WHY IT IS WORTH HAVING ALONGSIDE THE LINE READER
 *
 *  A CTC line recogniser emits characters at timesteps. A timestep is a slice
 *  of the input, so there IS a position, but it is the position the model chose
 *  while reading -- and on a damaged part the model can read straight past the
 *  damage. Measured on this project: three badly faded characters came back
 *  with every posterior at 1.000. The line reader was not wrong about the
 *  string; it simply never had to commit to where each character was, so
 *  nothing it reported could contradict the pixels.
 *
 *  Cutting the row first forces that commitment. A character cell either holds
 *  ink arranged like a glyph or it does not, and a missing character leaves a
 *  cell-shaped hole that is visible without any model at all.
 *
 *  WHAT IT WILL NOT DO
 *
 *  Decide. It returns cells and says how it got each one -- plain component,
 *  merged fragments, split from a touching pair -- and the count it believes.
 *  Choosing a reading, and judging it, happen elsewhere. In particular a
 *  disagreement between this and the line reader is NOT resolved here: the
 *  pipeline treats it as an NG, because two methods that disagree about how
 *  many characters a part carries are not evidence that it carries the right
 *  ones.
 *
 *  EVERYTHING IS RELATIVE TO THE ROW'S OWN MEASUREMENTS
 *
 *  Stroke width, median cell width and median pitch are measured from the row
 *  in front of it, and every threshold is a ratio to one of those. There is no
 *  pixel count in the parameters that is not a floor against degeneracy, and
 *  nothing here knows anything about a part.
 */

#include <opencv2/opencv.hpp>

#include <string>
#include <vector>

namespace charseg {

enum class Why { Ok, EmptyInput, NoInk, NoCells, TooFewCells, Degenerate };
const char *whyName(Why w);

struct Params
{
    /*
     * Illumination flattening, in stroke widths. Same contract and same
     * measured reason as LineGrouper::inkOf: a kernel taken from the region's
     * shape instead of the marking's stroke flattens the strokes away.
     */
    double backgroundStrokes = 8.0;

    /*
     * Fragments of one character are joined before anything is counted.
     *
     * A dot-peen glyph is separate impacts; an engraved one breaks where the
     * tool lifted. Closing vertically by this many stroke widths rejoins them.
     * HORIZONTAL closing is deliberately a fraction of that (see
     * mergeHorizontalFrac) because the gap between two characters is
     * horizontal and must survive -- measured on a two-character string,
     * closing equally in both directions returned ONE component.
     */
    double mergeStrokes = 1.5;
    double mergeHorizontalFrac = 0.35;

    /* A component smaller than this fraction of the median cell area is a
     * speck: swarf, a pit in the surface, sensor noise. */
    double minAreaOverMedian = 0.08;

    /*
     * Two components belong to the same character when their horizontal
     * extents overlap by this fraction of the narrower one. This is what joins
     * the dot of an i to its stem and the two halves of a broken stroke, and
     * what keeps two adjacent characters apart.
     */
    double minHorizontalOverlap = 0.55;

    /*
     * ---- Splitting touching characters -----------------------------------
     *
     * WHY NOT THE PITCH. The obvious measure of "too wide" is the pitch
     * between cells, and it is circular: the pitch is measured from the gaps
     * between the cells, so it only means the character pitch if each cell is
     * already one character. Where every character touches there is ONE cell,
     * no gaps, and no pitch at all -- measured, a row of four touching glyphs
     * came back as a single cell exactly one "pitch" wide and was not split.
     *
     * So the width of one character is estimated from the row's HEIGHT, which
     * no amount of touching can corrupt. A Latin glyph is about as tall as it
     * is wide; `glyphWidthOverHeight` is that aspect, a property of letter
     * shapes rather than of any part, and it makes the estimate independent of
     * how the cells came out.
     *
     * A cell wider than splitWidthOverCell estimated characters is cut at the
     * deepest valleys of its own ink column profile. A valley must fall below
     * valleyDepth of that cell's mean column ink, and no cut may leave a piece
     * narrower than minCellOverCell of one character.
     */
    double glyphWidthOverHeight = 0.90;
    double splitWidthOverCell   = 1.45;
    double valleyDepth          = 0.55;
    double minCellOverCell      = 0.45;

    /*
     * The expected character count, when one is known.
     *
     * Count-guided segmentation is the single biggest difference between a
     * verification tool and a reader: knowing the marking should carry eleven
     * characters turns "where are the gaps" into a problem with a right
     * answer. It is used ONLY to choose among segmentations that the image
     * already supports -- it never invents a cell where there is no ink, and
     * it never deletes one that has ink in it. A count that cannot be reached
     * is reported as reached-or-not, not forced.
     */
    int expectedCount = 0;

    /* Floors against degeneracy, not tuning. */
    int minCellPx = 3;
    int maxCells  = 64;
};

/* How a cell was arrived at, so a report can say why it believes the count. */
enum class Origin { Component, Merged, Split };
const char *originName(Origin o);

struct Cell
{
    cv::Rect box;                 // ink-tight, in the row's coordinates
    Origin   origin = Origin::Component;
    int      parts  = 1;          // components merged into it
    double   inkFraction = 0;     // ink inside the box
    double   widthOverPitch = 0;  // its width in estimated characters
    std::string note;             // "split at valley 0.42", etc.
};

struct Result
{
    bool ok = false;
    Why  why = Why::EmptyInput;
    std::string detail;

    cv::Mat ink;                  // ink = 255, the row's size
    std::vector<Cell> cells;      // left to right

    double strokePx      = 0;
    double medianWidth   = 0;
    double medianHeight  = 0;
    double medianPitch   = 0;     // centre to centre
    int    splits        = 0;
    int    merges        = 0;
    int    droppedSpecks = 0;
    bool   reachedExpected = false;
    double ms = 0;
};

/*
 * `rowGrey` is one straightened row, grey, cropped to the line with a little
 * padding -- what the recogniser would be handed. Returns its characters.
 */
Result segment(const cv::Mat &rowGrey, const Params &p = Params());

/* The row with its cells drawn and numbered, for an overlay or a report. */
cv::Mat annotate(const cv::Mat &rowGrey, const Result &r);

} // namespace charseg

#endif // VIZBOT_OCR_CHAR_SEGMENT_H
