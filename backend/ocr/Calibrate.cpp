#include "Calibrate.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <map>
#include <set>

namespace calibrate {

namespace {

struct Sample { double value; };

/* The worst, best and middle of a set, which is all a limit needs. */
struct Spread
{
    bool ok = false;
    double worst = 0, best = 0, median = 0;
    int samples = 0;
};

Spread spreadOf(std::vector<double> values, bool worstIsLowest)
{
    Spread s;
    if (values.empty()) return s;
    std::sort(values.begin(), values.end());
    s.ok = true;
    s.samples = int(values.size());
    s.median = values[values.size() / 2];
    s.worst = worstIsLowest ? values.front() : values.back();
    s.best  = worstIsLowest ? values.back()  : values.front();
    return s;
}

/*
 * A limit from a spread.
 *
 * The limit IS the worst good value seen, widened by the margin if one was
 * approved. Widening is away from the measurements in the direction that
 * accepts more, which is why it needs a name against it.
 */
double limitFrom(const Spread &s, double marginFraction, bool isFloor)
{
    if (!s.ok) return 0.0;
    const double range = std::abs(s.best - s.worst);
    const double widen = range * marginFraction;
    return isFloor ? s.worst - widen : s.worst + widen;
}

void record(std::vector<Evidence> &into, const char *what,
            const Spread &s, double limit)
{
    if (!s.ok) return;
    Evidence e;
    e.what = what;
    e.worst = s.worst;
    e.best = s.best;
    e.median = s.median;
    e.samples = s.samples;
    e.limit = limit;
    into.push_back(e);
}

} // namespace

std::string Result::summary() const
{
    char buf[512];
    if (!calibrated) {
        std::snprintf(buf, sizeof(buf), "NOT CALIBRATED: %s", why.c_str());
        return buf;
    }
    std::snprintf(buf, sizeof(buf),
                  "%sCalibrated from %d placement(s) and %d measured "
                  "character(s). Posterior >= %.2f, margin >= %.2f, ink %.2f-%.2f, "
                  "contrast %.2f-%.2f, stroke %.2f-%.2f, width %.2f-%.2f.",
                  experiment ? "EXPERIMENT: " : "",
                  presentations, measuredGlyphs,
                  limits.minPosterior, limits.minMargin,
                  limits.minInkRatio, limits.maxInkRatio,
                  limits.minContrastRatio, limits.maxContrastRatio,
                  limits.minStrokeRatio, limits.maxStrokeRatio,
                  limits.minWidthRatio, limits.maxWidthRatio);
    return buf;
}

Result fromLibrary(const fontlib::Library &library, const Policy &policy)
{
    Result out;
    const fontlib::Census census = library.census();
    out.presentations = census.measuredPresentations;
    out.measuredGlyphs = census.measuredGlyphs;
    out.experiment = policy.experiment;

    /*
     * A margin nobody approved is refused before anything is measured. The
     * order matters: computing the limits first and then discarding them
     * invites somebody to "just use" the numbers that were printed.
     */
    if (policy.marginFraction > 0.0
        && (policy.marginApprovedBy.empty() || policy.marginApprovedAt.empty())) {
        out.why = "a safety margin of " + std::to_string(policy.marginFraction)
                + " was asked for, but a margin widens every limit beyond what "
                  "was measured -- it trades false FAILs for false PASSes -- so "
                  "it needs a named approver and a time against it. The default "
                  "margin is zero, which is the tightest option and needs no "
                  "decision.";
        return out;
    }

    if (out.measuredGlyphs == 0) {
        out.why = "no taught character carries measurements. The limits are "
                  "\"accept nothing worse than the worst good part seen\", which "
                  "is a statement about measurements -- so a library of crops "
                  "alone can train a classifier and nothing else. Teach again "
                  "with measurement collection on.";
        return out;
    }

    if (out.presentations < policy.minPresentations && !policy.experiment) {
        const double floorPercent = 100.0 / (out.presentations + 1);
        char buf[512];
        std::snprintf(buf, sizeof(buf),
            "%d independent placement(s) carry measurements, and this recipe "
            "requires %d. With %d, the chance that the next good part falls "
            "outside all of them is about %.0f%% -- that is the false-FAIL floor "
            "the limits would carry, and it is a property of the policy rather "
            "than of these numbers. Present the part again (out of the fixture "
            "and back) rather than photographing it again. EXPERIMENT mode "
            "calibrates anyway and labels every result.",
            out.presentations, policy.minPresentations, out.presentations,
            floorPercent);
        out.why = buf;
        return out;
    }

    /*
     * The class references, for crops that came from a row of one character.
     *
     * Those crops have no ratios: a row of one is its own median, so the
     * division is an identity and tells us nothing. What they do have is the
     * raw numbers, and the median of those across every placement of the SAME
     * character is a genuine reference -- the first point in this pipeline
     * where enough crops of one class are in view at once to compute it.
     *
     * It takes at least two placements to be a median of anything. One
     * placement would make the reference the crop itself, which puts the
     * identity straight back: the ratio would be 1.000 again, and the limits
     * built from it would accept any state that character could be in. Those
     * classes are left without a reference, and a lone character of such a
     * class is refused at run time rather than measured against nothing.
     */
    std::map<std::string, std::vector<double>> absInk, absContrast,
                                               absStroke, absWidth;
    std::map<std::string, std::set<std::string>> lonePlacements;
    for (const fontlib::Glyph &g : library.glyphs()) {
        if (!g.measured || g.rowRelative() || !g.haveAbsolutes()) continue;
        absInk[g.label].push_back(g.inkAbs);
        absContrast[g.label].push_back(g.contrastAbs);
        absStroke[g.label].push_back(g.strokeAbs);
        absWidth[g.label].push_back(g.widthAbs);
        lonePlacements[g.label].insert(g.prov.presentationId);
    }
    const auto medianOf = [](std::vector<double> v) {
        if (v.empty()) return 0.0;
        std::sort(v.begin(), v.end());
        return v[v.size() / 2];
    };
    for (const auto &entry : absInk) {
        const std::string &label = entry.first;
        if (lonePlacements[label].size() < 2) continue;
        verify::Limits::LabelReference ref;
        ref.ink      = medianOf(absInk[label]);
        ref.contrast = medianOf(absContrast[label]);
        ref.stroke   = medianOf(absStroke[label]);
        ref.width    = medianOf(absWidth[label]);
        if (ref.usable()) out.limits.labelReference[label] = ref;
    }

    /* Collect, from measured crops only. */
    std::vector<double> ink, contrast, stroke, width, posterior, margin, classifier;
    std::map<std::string, std::set<std::string>> placementsPerLabel;
    for (const fontlib::Glyph &g : library.glyphs()) {
        if (!g.measured) continue;
        placementsPerLabel[g.label].insert(g.prov.presentationId);
        /*
         * A lone character contributes through its class reference: its ratio
         * is computed here, against the median just built, and then joins the
         * same spreads as every row-relative crop. The limits stay one set of
         * numbers -- what differs is only what each crop was divided by.
         */
        if (!g.rowRelative() && g.haveAbsolutes()) {
            const auto it = out.limits.labelReference.find(g.label);
            if (it != out.limits.labelReference.end() && it->second.usable()) {
                ink.push_back(g.inkAbs / it->second.ink);
                contrast.push_back(g.contrastAbs / it->second.contrast);
                stroke.push_back(g.strokeAbs / it->second.stroke);
                width.push_back(g.widthAbs / it->second.width);
            }
            if (g.posterior > 0) posterior.push_back(g.posterior);
            if (g.margin > 0)    margin.push_back(g.margin);
            if (g.classifierConfidence > 0)
                classifier.push_back(g.classifierConfidence);
            continue;
        }
        /*
         * A crop whose every ratio is exactly 1.000 was a row of one measured
         * against itself. Floating point does not land all four on 1.0 by
         * accident -- it is the identity, not a reading -- so these are
         * counted and dropped rather than averaged into a limit.
         */
        if (g.inkRatio == 1.0 && g.contrastRatio == 1.0
            && g.strokeRatio == 1.0 && g.widthRatio == 1.0) {
            ++out.degenerateCrops;
            continue;
        }
        if (g.inkRatio > 0)      ink.push_back(g.inkRatio);
        if (g.contrastRatio > 0) contrast.push_back(g.contrastRatio);
        if (g.strokeRatio > 0)   stroke.push_back(g.strokeRatio);
        if (g.widthRatio > 0)    width.push_back(g.widthRatio);
        if (g.posterior > 0)     posterior.push_back(g.posterior);
        if (g.margin > 0)        margin.push_back(g.margin);
        if (g.classifierConfidence > 0)
            classifier.push_back(g.classifierConfidence);
    }

    /*
     * Nothing usable survived the collection.
     *
     * The commonest way to arrive here is a library taught one character at a
     * time before the class references existed: every crop is the degenerate
     * 1.000 case, all of them are dropped above, and there is nothing left to
     * derive a limit from. Calibrating anyway would write a recipe whose pixel
     * limits are all zero -- and an unset limit is not applied, so the recipe
     * would pass parts on alignment alone. Refusing is the only safe answer.
     */
    if (ink.empty() && contrast.empty() && stroke.empty() && width.empty()) {
        out.why = "no crop carries a usable measurement";
        if (out.degenerateCrops > 0)
            out.why += ": all " + std::to_string(out.degenerateCrops)
                     + " measured crop(s) were taught one character at a time, "
                       "where every ratio is the character divided by itself "
                       "and measures nothing. Teach rows of two or more "
                       "characters, or teach each character across at least "
                       "two placements so its own class median can be formed";
        out.why += ".";
        return out;
    }

    /* Floors from the lowest good value, ceilings from the highest. */
    const Spread inkLow = spreadOf(ink, true), inkHigh = spreadOf(ink, false);
    const Spread conLow = spreadOf(contrast, true), conHigh = spreadOf(contrast, false);
    const Spread strLow = spreadOf(stroke, true), strHigh = spreadOf(stroke, false);
    const Spread widLow = spreadOf(width, true), widHigh = spreadOf(width, false);
    const Spread postLow = spreadOf(posterior, true);
    const Spread margLow = spreadOf(margin, true);
    const Spread classLow = spreadOf(classifier, true);

    verify::Limits &l = out.limits;
    l.minInkRatio      = limitFrom(inkLow, policy.marginFraction, true);
    l.maxInkRatio      = limitFrom(inkHigh, policy.marginFraction, false);
    l.minContrastRatio = limitFrom(conLow, policy.marginFraction, true);
    l.maxContrastRatio = limitFrom(conHigh, policy.marginFraction, false);
    l.minStrokeRatio   = limitFrom(strLow, policy.marginFraction, true);
    l.maxStrokeRatio   = limitFrom(strHigh, policy.marginFraction, false);
    l.minWidthRatio    = limitFrom(widLow, policy.marginFraction, true);
    l.maxWidthRatio    = limitFrom(widHigh, policy.marginFraction, false);
    if (postLow.ok) l.minPosterior = limitFrom(postLow, policy.marginFraction, true);
    if (margLow.ok) l.minMargin = limitFrom(margLow, policy.marginFraction, true);
    if (classLow.ok)
        l.minClassifierConfidence = limitFrom(classLow, policy.marginFraction, true);

    /* A floor below zero accepts everything, which is not a limit. */
    for (double *floor : { &l.minInkRatio, &l.minContrastRatio, &l.minStrokeRatio,
                           &l.minWidthRatio, &l.minPosterior, &l.minMargin,
                           &l.minClassifierConfidence })
        if (*floor < 0) *floor = 0;

    record(out.evidence, "ink", inkLow, l.minInkRatio);
    record(out.evidence, "ink ceiling", inkHigh, l.maxInkRatio);
    record(out.evidence, "contrast", conLow, l.minContrastRatio);
    record(out.evidence, "contrast ceiling", conHigh, l.maxContrastRatio);
    record(out.evidence, "stroke", strLow, l.minStrokeRatio);
    record(out.evidence, "stroke ceiling", strHigh, l.maxStrokeRatio);
    record(out.evidence, "width", widLow, l.minWidthRatio);
    record(out.evidence, "width ceiling", widHigh, l.maxWidthRatio);
    record(out.evidence, "posterior", postLow, l.minPosterior);
    record(out.evidence, "margin", margLow, l.minMargin);
    record(out.evidence, "classifier confidence", classLow,
           l.minClassifierConfidence);

    /* Characters from one placement: classified, never judged on a confidence
     * that has no spread behind it. */
    for (const auto &entry : placementsPerLabel)
        if (entry.second.size() <= 1) out.thinCharacters.push_back(entry.first);

    l.calibrated = true;
    l.presentations = out.presentations;
    l.minPresentations = policy.minPresentations;
    out.calibrated = true;
    if (policy.experiment && out.presentations < policy.minPresentations)
        out.why = "EXPERIMENT: calibrated from " + std::to_string(out.presentations)
                + " placement(s), below the minimum of "
                + std::to_string(policy.minPresentations)
                + ". Every result from this recipe is labelled and is NOT a "
                  "production verdict.";
    return out;
}

} // namespace calibrate
