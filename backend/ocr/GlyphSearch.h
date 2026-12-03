#ifndef VIZBOT_OCR_GLYPH_SEARCH_H
#define VIZBOT_OCR_GLYPH_SEARCH_H

/*  GlyphSearch — find the taught characters inside the region.
 *  ──────────────────────────────────────────────────────────────────────────
 *
 *  WHY THIS EXISTS
 *
 *  Everything else here first decides WHERE a character is -- by grouping rows
 *  and segmenting cells -- and only then asks WHAT it is. That ordering is
 *  what made the taught font so brittle. Segmentation depends on separating
 *  the marking from the part, and on a one-pixel etch in polished steel the
 *  part is as strong as the marking: measured on this project's own crops, the
 *  ink mask covered 100% of the region and 39% of its pixels. So the "glyph"
 *  stored was as much part as character, and the match then depended on the
 *  operator re-drawing the same box. Measured: 10 px of drift halved
 *  recognition, 25 px left almost none.
 *
 *  Searching inverts the order. The taught crop IS the template, and it is slid
 *  over the region to find where it fits best. Nothing has to be segmented,
 *  nothing has to be separated from the background, and the region only has to
 *  CONTAIN the character rather than frame it. Measured on the same part, with
 *  the region drawn deliberately badly:
 *
 *      exactly as taught        'A' 0.985
 *      much bigger              'A' 0.985   found at the right offset
 *      bigger and shifted       'A' 0.985   found at the right offset
 *      huge (3x the area)       'A' 0.985   found at the right offset
 *
 *  The region stops mattering, which is the whole point.
 *
 *  WHAT IT COSTS
 *
 *  A correlation per taught glyph per frame. That is fine for a font library
 *  of a few dozen characters over a region a few hundred pixels across, and it
 *  is bounded by both -- see `maxCandidates`.
 *
 *  It also cannot find a character SMALLER or LARGER than the one taught: a
 *  template match is not scale invariant. That is a real limit and it is the
 *  same one every template-based reader has; teach at the working distance.
 */

#include <string>
#include <vector>

#include <opencv2/core.hpp>

#include "FontLibrary.h"

namespace glyphsearch {

struct Params
{
    /*
     * How alike the region and a taught glyph must be before it counts as
     * found. Below this nothing is reported rather than the nearest guess
     * being offered -- a correlation always HAS a best position.
     */
    double minScore = 0.55;

    /* Background estimate removed from both sides before matching, so what is
     * compared is structure rather than the lamp. In pixels. */
    double flattenSigma = 12.0;

    /*
     * Two hits closer than this fraction of a glyph's width are the same
     * character found twice. The stronger is kept.
     */
    double overlapFraction = 0.5;

    /* A bound on the work: at most this many characters are reported. */
    int maxCandidates = 32;
};

struct Hit
{
    std::string label;
    double      score = 0;      /* 0..1 */
    cv::Rect    box;            /* in the region's coordinates */
    std::string runnerUp;       /* the next best label at this place */
    double      runnerUpScore = 0;
};

/*
 * Every taught character found in the region, left to right.
 *
 * `regionGrey` is the region as the tool sees it now. The library supplies the
 * templates; a library with no usable crops yields nothing, which the caller
 * must treat as "not found" rather than "nothing there".
 */
std::vector<Hit> find(const cv::Mat &regionGrey, const fontlib::Library &library,
                      const Params &p = Params());

/* What the hits spell, left to right. */
std::string textOf(const std::vector<Hit> &hits);

} // namespace glyphsearch

#endif
