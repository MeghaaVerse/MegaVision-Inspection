#ifndef VIZBOT_OCR_GLYPH_BOXES_H
#define VIZBOT_OCR_GLYPH_BOXES_H

/*  GlyphBoxes — an ink-tight box per character, and what the pixels say in it.
 *  ──────────────────────────────────────────────────────────────────────────
 *
 *  WHAT IS WRONG WITH THE BOXES WE HAVE
 *
 *  A CTC recogniser fires at one timestep per character, and the engine turns
 *  that timestep into a SPAN: a vertical slice of the text row. A slice is not a
 *  glyph. It is as tall as the whole row, it is the same width for a 1 and for
 *  an M, and its edges fall wherever the timestep grid happens to fall. Measure
 *  ink inside it and the number is diluted by however much blank row came along
 *  -- so a thin character looks faint and a wide one looks bold, on a part where
 *  both are perfectly marked.
 *
 *  This narrows each slice to the ink actually inside it, and then measures.
 *
 *  WHY THE ROW IS BINARISED ONCE, NOT PER CHARACTER
 *
 *  This is the part that matters, and it is easy to get backwards.
 *
 *  Thresholding each character's own box separately RE-NORMALISES it: a glyph at
 *  a third of its neighbours' contrast gets its own threshold, comes out as a
 *  clean black-on-white shape, and reports normal ink. The fade disappears into
 *  the measurement. So the whole row is binarised once, and every character is
 *  measured against that one threshold. A faded character then shows up as what
 *  it is -- less ink, lower contrast, thinner strokes than its neighbours.
 *
 *  Everything is reported as a RATIO to the row's own median, so the numbers
 *  mean the same thing on a dark part and a bright one, under any exposure, at
 *  any magnification.
 *
 *  POLARITY, ROTATION, LIGHTING, ALPHABET
 *
 *  Nothing here assumes dark text on a light part: ink is whichever class is in
 *  the minority, decided per row. Nothing assumes an upright row: the row quad
 *  is rectified first and boxes are mapped back afterwards. Nothing assumes even
 *  lighting: the background can be flattened first, which is what a curved or
 *  unevenly lit surface needs. Nothing assumes an alphabet: a box is drawn round
 *  ink, so Latin, CJK and a logo behave identically.
 *
 *  WHAT IT REFUSES TO DO
 *
 *  If a window holds no ink, no box is produced and the reason is stated. It
 *  does not widen the search until something turns up, and it does not fall back
 *  to the slice. A character with no ink under it is a finding, not a gap to be
 *  filled -- inventing a box there is how a missing character becomes a pass.
 *
 *  Report-only today: this measures and describes. No verdict, no thresholds in
 *  recipes.
 */

#include <opencv2/opencv.hpp>

#include <string>
#include <vector>

namespace glyphbox {

/*
 * Tuning, all of it either a fraction of something measured or a plain pixel
 * floor. None of it is part-specific and none of it is a verdict threshold.
 */
struct Params
{
    /*
     * How the row is turned into ink.
     *
     *   Otsu          one global threshold over the rectified row. Cheapest,
     *                 and right when the row is evenly lit.
     *   FlattenOtsu   subtract a blurred copy of the row first, then Otsu. This
     *                 is what a curved part needs: on a tube, one end of a row
     *                 can be darker than the ink at the other end, and a global
     *                 threshold then swallows the dark end whole.
     */
    enum class Binarize { Otsu, FlattenOtsu };
    Binarize binarize = Binarize::FlattenOtsu;

    int    stripHeight = 48;    // rectified row height in px; the recogniser's own

    /*
     * A column or scanline counts as holding ink when it carries at least this
     * fraction of the busiest one in the window. It exists to ignore a speck of
     * sensor noise and a neighbour's ascender leaning in, not to decide whether
     * a character is good.
     */
    double profileFloor = 0.15;

    /*
     * How far past its slice a character may reach, in slice widths.
     *
     * DEFAULT 0, from measurement. Letting the box grow outwards until the ink
     * stops sounds right -- an M overflows its slice and a 1 does not fill it --
     * but on a real laser mark the columns between two characters never fall
     * quiet enough to stop the growth, and the boxes came out two characters
     * wide. Looking at them made it obvious; the ratios they produced did not.
     *
     * So a box stays inside its slice by default and is trimmed inwards, which
     * still tightens a narrow character and cannot annexe a neighbour. Widely
     * spaced marking can raise this; closely set marking must not.
     */
    double expandSlices = 0.0;

    /*
     * The row above and the row below.
     *
     * A detected row quad usually carries vertical slack, and on a part with
     * several lines of text that slack contains a slice of the neighbouring
     * line. A character box grown vertically then climbs into it and measures
     * another row's ink -- again, visibly wrong and numerically plausible.
     *
     * So the text band of THIS row is found once, from the whole strip, and
     * every box is confined to it. bandGapPx is how many blank scanlines end
     * the band; 1 keeps rows apart without clipping a descender.
     */
    bool   confineToTextBand = true;
    int    bandGapPx = 1;

    /*
     * Gap inside a glyph, as a fraction of a slice width, that does not end it.
     * The dot over an i and the two bars of an = are one character.
     */
    double gapTolerance = 0.12;

    /*
     * How close to the middle of its slice a character's ink has to be, as a
     * fraction of the slice width each side of centre.
     *
     * A slice is where the recogniser FIRED, so the character it fired for is
     * under the middle of it. The edges of a slice routinely hold a sliver of
     * the neighbouring character, and when the expected character is absent that
     * sliver is the only ink there -- box it and a missing character is reported
     * as a present, healthy one. Requiring the ink to reach the middle costs
     * nothing on a real character and refuses the sliver.
     */
    double centreZone = 0.25;

    /*
     * How far the ink must stand out from the surface, in standard deviations
     * of that row's own background.
     *
     * Any threshold divides SOMETHING from something, so a blank patch always
     * yields a few "ink" pixels -- on an erased character the result was a 4x2
     * speck whose ink and background had identical grey levels. Measured in
     * levels, that is zero contrast; measured against the surface's own noise,
     * it is nothing at all, while a faded but real character is still many
     * sigma clear. Expressing it this way needs no constant per part, per
     * exposure or per camera.
     *
     * This separates MARKING from NOISE. It is not a quality judgement and must
     * never be used as one: a faded character passes it and is then reported
     * with its low ratio, which is the whole point.
     */
    double minSnr = 1.0;

    int minSide = 2;            // px; thinner or shorter than this is not a glyph
};

/* Why a box could not be drawn. Stated, never papered over. */
enum class GlyphWhy {
    Found,
    NoInkInWindow,   // the window is blank: nothing is marked where this should be
    InkNotOnSlice,   // there IS ink in the window, but not under the middle of
                     // it, where the recogniser fired -- almost always a
                     // neighbour's sliver, which an absent character must never
                     // be allowed to adopt
    BelowNoise,      // the "ink" does not stand out from the surface's own
                     // variation: a thresholding artefact, not marking
    TooSmall,
    OutsideRow
};

const char *whyName(GlyphWhy w);

/*
 * What the pixels are able to say about a character.
 *
 * This is a STATE, always set, never inferred from the absence of a box. A
 * verdict needs to tell "the ink is there and it is poor" from "there is no ink
 * at all" from "we could not look", because they are different faults with
 * different causes -- and because a missing measurement that reads as "nothing
 * wrong" is how a blank spot on a part becomes a pass.
 */
enum class Evidence {
    Measured,       // a box was found; the numbers below are real
    NoInk,          // nothing is marked where this character should be, or what
                    // is there does not rise above the surface's own noise
    Obscured,       // there IS ink in the window, but not where the recogniser
                    // fired -- a neighbour, not this character
    NotMeasurable   // the slice could not be examined at all
};

const char *evidenceName(Evidence e);

struct Glyph
{
    bool     found = false;
    Evidence evidence = Evidence::NotMeasurable;
    GlyphWhy why   = GlyphWhy::NoInkInWindow;

    cv::Rect box;        // ink-tight, in rectified-strip pixels
    cv::Rect window;     // where it was allowed to look, for comparison
    std::vector<cv::Point> quad;   // `box` mapped back onto the source frame

    /*
     * Measured inside `box`, against the ROW's single threshold.
     *
     *   inkArea      ink pixels / box pixels
     *   contrast     mean grey of background minus mean grey of ink, in levels
     *   strokeWidth  twice the mean distance from an ink pixel to its edge, px
     *   fillX/fillY  how much of the window the ink filled. A character that
     *                fills its window edge to edge may have been clipped by it.
     */
    double inkArea = 0, contrast = 0, strokeWidth = 0;
    double fillX = 0, fillY = 0;
};

struct Row
{
    bool ok = false;
    std::string why;              // when !ok

    cv::Mat strip;                // rectified row, grey
    cv::Mat ink;                  // ink = 255, same size as strip
    cv::Rect textBand;            // the scanlines holding THIS row's text
    bool    inkIsDark = true;     // was the ink darker than the part
    double  rowThreshold = 0;     // the one threshold every glyph was measured at
    double  backgroundSigma = 0;  // the surface's own variation, in grey levels
    bool    quadReordered = false;// the detector's corner order had to be fixed

    std::vector<Glyph> glyphs;    // one per slice handed in, in order

    /*
     * The row's own medians, over glyphs that were found; 0 when none were.
     *
     * medianWidth earns its place: ink area, contrast and stroke width are all
     * computed INSIDE the box, so when half a character is occluded the box
     * tightens onto the half that is left and reports it as a healthy character.
     * Measured on a real part, a 50% occlusion gave contrast 0.99 and ink 1.22 --
     * better than clean. The width of the box is what notices that half of it is
     * gone, and it is the only one of the four that does.
     */
    double medianArea = 0, medianContrast = 0, medianStroke = 0, medianWidth = 0;

    double ms = 0;                // wall time for the whole row

    int foundCount() const;
    int countWith(Evidence e) const;
};

/*
 * `frame`     the image the row was detected in, grey or colour.
 * `rowQuad`   the detected row, 4 points, in the engine's order
 *             (top-left, top-right, bottom-right, bottom-left).
 * `slices`    per character, the fraction of the row's width it occupies, as
 *             the engine's charSpans give it: {u0, u1} with 0 <= u0 < u1 <= 1.
 *             One entry per character to be boxed, in reading order.
 *
 * A slice that is out of order or empty yields a Glyph with found == false, so
 * the result always has one entry per slice and indices stay aligned with the
 * caller's own character list.
 */
Row tighten(const cv::Mat &frame,
            const std::vector<cv::Point> &rowQuad,
            const std::vector<cv::Vec2f> &slices,
            const Params &params = Params());

/*
 * The row with every found box drawn on it, for looking at. Found boxes and
 * their windows are drawn differently so a box that filled its window is
 * obvious by eye.
 */
cv::Mat annotate(const Row &row);

} // namespace glyphbox

#endif // VIZBOT_OCR_GLYPH_BOXES_H
