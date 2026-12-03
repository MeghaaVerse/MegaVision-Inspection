#ifndef VIZBOT_OCR_CALIBRATE_H
#define VIZBOT_OCR_CALIBRATE_H

/*  Calibrate — turn taught measurements into the limits a verdict is judged by.
 *  ──────────────────────────────────────────────────────────────────────────
 *
 *  THE POLICY, AND WHAT IT COSTS
 *
 *  Accept nothing worse than the worst good part seen. That is the only policy
 *  that cannot be argued with from a bench, and it has an arithmetic
 *  consequence nobody can tune away: with N independent placements, the chance
 *  that the NEXT good part falls outside all of them is about 1/(N+1). So the
 *  policy itself sets a floor on the false-FAIL rate -- about 17% at five
 *  placements, 3% at thirty -- and that is why thirty is the minimum rather
 *  than a number somebody liked.
 *
 *  FLOORS AND CEILINGS
 *
 *  Both, from the same measurements. A floor catches a character that has
 *  faded; a ceiling catches one that has gained ink it should not have. They
 *  are different defects: a double punch raises ink and stroke width without
 *  anything being faint, and a touching pair read as one box is nearly twice
 *  the row's median width. DOUBLE is one of the defect classes in this
 *  project's own validation set, and a floor-only verdict is silent on it.
 *
 *  THE MARGIN IS NOT FREE
 *
 *  A margin widens every limit beyond what was measured, so it trades false
 *  FAILs for false PASSes. It therefore requires a named approver and a
 *  timestamp, and the default is zero -- the tightest option, and the only one
 *  that needs no decision.
 *
 *  WHAT THIS WILL NOT DO
 *
 *  Produce limits it cannot justify. Too few placements, nothing measured, or
 *  a margin nobody approved all come back UNCALIBRATED with the reason. An
 *  uncalibrated answer with a reason is useful; a number with no justification
 *  is worse than nothing, because in a recipe it is indistinguishable from a
 *  measured one.
 */

#include "FontLibrary.h"
#include "VerifyString.h"

#include <string>
#include <vector>

namespace calibrate {

struct Policy
{
    /* Independent placements required before limits may be stood behind. */
    int minPresentations = 30;

    /*
     * How far beyond the worst measured value each limit is widened, as a
     * fraction of the measured spread. Zero by default. Non-zero requires
     * both fields below, and calibration refuses without them -- a margin is
     * somebody's decision and the recipe records whose.
     */
    double marginFraction = 0.0;
    std::string marginApprovedBy;
    std::string marginApprovedAt;

    /*
     * EXPERIMENT mode: calibrate below the minimum anyway. Every result from
     * the recipe is then labelled, because the limits rest on too few
     * placements to stand behind. It exists so the whole path can be exercised
     * on a bench, not so a line can run on it.
     */
    bool experiment = false;
};

/* What a limit was computed from, so a number in a recipe can be explained. */
struct Evidence
{
    std::string what;        /* "ink", "contrast", "stroke", "width", ... */
    double worst = 0;        /* the worst good value seen */
    double best = 0;
    double median = 0;
    int    samples = 0;
    double limit = 0;        /* what was set, after any margin */
};

struct Result
{
    bool calibrated = false;
    bool experiment = false;
    std::string why;                 /* always set when !calibrated */

    verify::Limits limits;
    int presentations = 0;
    int measuredGlyphs = 0;
    std::vector<Evidence> evidence;

    /* Characters taught from too few placements to measure a spread. They are
     * classified but never judged on a calibrated confidence. */
    std::vector<std::string> thinCharacters;

    /*
     * Crops left out because their four ratios are all exactly 1.000.
     *
     * That is the signature of a crop taught from a row of one character
     * before the class-reference work: the row was its own median, so each
     * ratio is a number divided by itself. They are not measurements, and
     * feeding them to the limits would produce a band centred on 1.000 that
     * every lone character meets whatever state it is in. Such a library has
     * to be taught again; it cannot be rescued, because the absolute numbers
     * that would rescue it were never written down.
     */
    int degenerateCrops = 0;

    /* One line for an operator. */
    std::string summary() const;
};

/*
 * Compute the limits from everything measured in the library.
 *
 * Reads only crops whose `measured` flag is set: an unmeasured crop carries no
 * evidence and must not contribute a zero, which would drag every floor to
 * nothing and quietly make the recipe accept anything.
 */
Result fromLibrary(const fontlib::Library &library, const Policy &policy);

} // namespace calibrate

#endif // VIZBOT_OCR_CALIBRATE_H
