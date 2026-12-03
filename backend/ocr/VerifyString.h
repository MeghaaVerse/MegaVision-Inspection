#ifndef VIZBOT_OCR_VERIFY_STRING_H
#define VIZBOT_OCR_VERIFY_STRING_H

/*  VerifyString — the verdict. Does this part carry the marking it should?
 *  ──────────────────────────────────────────────────────────────────────────
 *
 *  Everything before this measures. This is the only place that decides, and it
 *  is the only place a PASS can come from.
 *
 *  THE RULE
 *
 *  A character passes when EVERY source of evidence says so. Three sources are
 *  available and they have measured, complementary blind spots:
 *
 *    alignment   how probable the expected character is, and what beat it.
 *                Reads straight through a fade: on a real part, three faded
 *                characters came back with every posterior at 1.000.
 *
 *    pixels      ink, contrast, stroke and width where the character should be,
 *                each as a ratio to that row's own median. Blind to a wrong
 *                glyph carrying the same ink, and a bright scratch actually
 *                RAISES measured contrast.
 *
 *    exemplar    whether it looks like a known good one of that character.
 *                Only available where a confirmed-good part has been taught.
 *
 *  Measured over 60 damaged frames on three parts: alignment alone misses 4,
 *  pixels alone miss 30, the two together miss 0. That is the whole argument for
 *  the conjunction, and it is why a disagreement between sources is an NG rather
 *  than a vote.
 *
 *  NOTHING PASSES BY DEFAULT.
 *
 *  A character with no evidence is not a character that passed. If the limits
 *  have not been calibrated by Teach on confirmed-good parts, this REFUSES to
 *  judge rather than falling back on numbers somebody guessed -- the thresholds
 *  are a property of the part and the process, and a shipped default would be a
 *  fiction that looks like an engineering value. The defaults in `Limits` exist
 *  so the type has a value, not so a recipe can run on them.
 *
 *  EVERY REFUSAL NAMES A REASON. A verdict without a reason code is a bug: the
 *  operator has to be told what to fix, and the next engineer has to be able to
 *  reproduce it.
 */

#include "CtcAlign.h"
#include "Exemplars.h"
#include "GlyphBoxes.h"

#include <map>
#include <string>
#include <vector>

namespace verify {

/*
 * Why a part, a row or a character was refused.
 *
 * One flat list rather than one per layer, because the operator does not care
 * which layer spoke and the log has to be greppable.
 */
enum class Reason {
    None = 0,

    // imaging: something about the picture, before any character was judged
    NoText,              // nothing that looks like marking in the region
    LowContrast,         // the row is too faint to judge at all
    Glare,               // saturated area over the marking
    RoiTruncated,        // the row runs out of the region
    SkewExceeded,        // further off-axis than the deskew range
    TextTooSmall,        // too few pixels per character to read
    AmbiguousRow,        // two lines too alike to choose between

    // reference: something about what we were asked to verify
    NoReference,         // no expected string was supplied
    AmbiguousReference,  // two accepted strings too alike to tell apart
    NotCalibrated,       // Teach has not set this recipe's limits, or set them
                         // from too few independent presentations
    UnmappableReference, // the expected string contains characters the model has no class for

    // characters
    CharacterMissing,    // an expected character is absent
    CharacterUnreadable, // something is there; the model cannot name it
    CharacterMismatch,   // a different character dominates
    LowConfidence,       // the expected character wins, but not by enough
    GlyphDegraded,       // pixel or exemplar evidence below the taught limit
    ExtraCharacter,      // a confident emission with no expected counterpart

    AlignmentRefused,    // the grid and the string cannot be aligned at all

    /*
     * A stage ran past its hard cap and was stopped. Not a quality judgement:
     * it means the inspection could not be completed in the time allowed, which
     * an operator has to be told rather than left waiting for.
     */
    Timeout,

    /* ---- appended; never renumber, a saved recipe stores these by value ---- */

    /* The region handed in is a frame, not a marking. Refused free and fast,
     * before anything is binarised, because a whole-frame grouping costs
     * seconds and its answer is meaningless anyway. */
    RegionTooLarge,

    /* The marking is arranged in a way this pipeline does not handle -- one
     * character on its own in the detector path, text running vertically, two
     * rows at different sizes inside one detector box. Named so the operator is
     * told to use a mode that does handle it rather than being shown a bad
     * reading. */
    UnsupportedLayout,

    /* The reading does not have the shape the recipe describes. REPORTED, and
     * never corrected toward the template: correcting it would supply the very
     * character the part is being checked for. */
    FormatViolation,

    /*
     * The line reader and the character-by-character path disagree about how
     * many characters the part carries, or about one of them.
     *
     * This is an NG rather than a tie-break on purpose. Two methods that
     * disagree about what is on the part are not evidence that the right thing
     * is on it, and picking the more confident one is picking whichever method
     * happens to be wrong more confidently.
     */
    SegmentationDisagreement,

    /*
     * A character had to be judged against the library's own reference for its
     * class, and the recipe carries none for that class.
     *
     * This happens where the row holds ONE character. The pixel measures are
     * ratios, and a row of one character is its own median: every ratio comes
     * out exactly 1.000, inside any limits that were ever calibrated, so the
     * entire pixel-evidence layer passes without testing anything. A double
     * punch, a scratch or a half-formed stroke all score 1.000.
     *
     * So a lone character is measured against the median taught for that class
     * instead, and when the recipe has no such median the character is NOT
     * judged on pixels at all -- it is refused. Refusing costs an inspection;
     * the alternative passes a defect silently.
     */
    NoMeasurementReference,

    /*
     * The per-recipe classifier will not name a cell: it sits outside
     * everything taught for that character. Distinct from
     * CharacterUnreadable, which is the shared recogniser's refusal -- this
     * one means "nothing like this was ever taught here".
     */
    ClassifierUnknown
};

const char *reasonName(Reason r);

/* Which source objected. Kept so a report can say what disagreed with what. */
enum class Source { None, Alignment, Pixels, Exemplar, Imaging, Reference,
                    Classifier, Format };

const char *sourceName(Source s);

/*
 * The limits a verdict is judged against.
 *
 * These belong to a recipe and are set by Teach from confirmed-good parts. They
 * are NOT universal constants and the values here are not validated: `calibrated`
 * must be true before any of them is used to judge, and judge() refuses outright
 * when it is false.
 */
struct Limits
{
    /*
     * Set by Teach, never by hand. See also pixelLimitsSet(): the flag alone is
     * not enough, because a recipe marked calibrated with no pixel limits would
     * be judged on the alignment alone -- and the alignment alone misses 4 of 60
     * damaged frames, including every fade it reads straight through.
     */
    bool calibrated = false;

    /*
     * How many INDEPENDENT PRESENTATIONS the limits were learned from, and the
     * minimum this recipe demands. A presentation is the part removed from the
     * fixture and put back -- not the same photograph jittered, which varies
     * nothing that actually varies on a line.
     *
     * WHY A MINIMUM AT ALL, AND WHY IT HAS TO BE LARGE.
     *
     * The calibration policy is "accept nothing worse than the worst good part
     * seen". With N presentations, the chance that the NEXT good part falls below
     * the worst of those N is about 1/(N+1) -- that is a property of rank
     * statistics, not of this code or this part. So the policy alone sets a floor
     * on the false-FAIL rate:
     *
     *     N =  5   ->  ~17% of good parts rejected
     *     N = 10   ->   ~9%
     *     N = 20   ->   ~5%
     *     N = 30   ->   ~3%
     *     N = 50   ->   ~2%
     *
     * 30 is proposed as the default because it is the point where the policy
     * stops being the dominant source of false FAILs. It is a PROPOSAL for
     * quality to agree, not a validated number, and it does not remove the need
     * for a margin below the worst seen once quality has given a criterion.
     */
    int presentations    = 0;
    int minPresentations = 30;

    // alignment
    double minPosterior = 0.50;
    double minMargin    = 0.10;

    /*
     * Pixel evidence, as ratios to the row's own median. Zero means "Teach did
     * not set this one", and an unset limit is simply not applied -- it never
     * silently becomes a pass. Width is listed separately because it is the only
     * one of the four that notices an occlusion: ink, contrast and stroke are
     * measured INSIDE the box, so a box tightened onto the half of a character
     * that survives reports it as healthy.
     */
    double minInkRatio      = 0.0;
    double minContrastRatio = 0.0;
    double minStrokeRatio   = 0.0;
    double minWidthRatio    = 0.0;

    /*
     * ---- And the CEILINGS ------------------------------------------------
     *
     * A floor catches a character that has faded. A ceiling catches one that
     * has gained ink it should not have, and the two are different defects
     * with different causes:
     *
     *   double punch      the character is struck twice, slightly offset. Ink
     *                     and stroke width both rise; nothing about it is
     *                     faint, so no floor sees it.
     *   bleed or smear    wet marking spreads; ink rises, contrast may too.
     *   a touching pair   two characters read as one box, so its WIDTH is
     *                     nearly double the row's median.
     *
     * Measured on this project's own parts, DOUBLE is one of the defect
     * classes in the validation set, and a floor-only verdict has nothing to
     * say about it. Zero means Teach did not set it, and an unset ceiling is
     * not applied -- but Teach computes them from the same presentations the
     * floors come from, so a calibrated recipe has both.
     */
    double maxInkRatio      = 0.0;
    double maxContrastRatio = 0.0;
    double maxStrokeRatio   = 0.0;
    double maxWidthRatio    = 0.0;

    /*
     * ---- What the ratios are taken AGAINST -------------------------------
     *
     * Normally the row's own median, which is what makes a limit survive a
     * change of magnification or lamp: every character in the row moves
     * together, so their ratios do not move at all.
     *
     * A row of ONE character has no such reference. Dividing it by itself
     * yields 1.000 on every measure and silently disables the pixel layer, so
     * for those the divisor is the median taught for that character's own
     * class, held here, keyed by the label.
     *
     * The two are not equivalent and the difference matters. A label
     * reference is absolute: it is in pixels and grey levels as the teaching
     * station saw them, so it holds only while the optics and the lighting
     * are unchanged. If the lamp dims, every measure falls and the characters
     * FAIL -- the safe direction, and loud enough to be noticed. Nothing here
     * can drift toward passing.
     */
    struct LabelReference
    {
        double ink = 0, contrast = 0, stroke = 0, width = 0;
        bool usable() const
        {
            return ink > 0 && contrast > 0 && stroke > 0 && width > 0;
        }
    };
    std::map<std::string, LabelReference> labelReference;

    /* The reference taught for this class, or nothing. */
    const LabelReference *referenceFor(const std::string &label) const
    {
        const auto it = labelReference.find(label);
        if (it == labelReference.end() || !it->second.usable()) return nullptr;
        return &it->second;
    }

    // taught appearance; only applied where the class was actually taught
    double minExemplarCorr    = 0.0;
    double minExemplarOverlap = 0.0;

    /*
     * The per-recipe character classifier, in CHAR and HYBRID modes. Zero
     * means Teach did not set it, and an unset limit is not applied -- but see
     * `requireClassifierAgreement`: not applying a limit is not the same as
     * ignoring a refusal.
     */
    double minClassifierConfidence = 0.0;
    double minClassifierMargin     = 0.0;

    /*
     * An UNKNOWN from the classifier is a refusal and is honoured whatever the
     * limits say, because "nothing taught here looks like this" does not become
     * acceptable by nobody having set a number. Switching it off is a
     * loosening and needs the same confirmation as any other.
     */
    bool   refuseClassifierUnknown = true;

    /*
     * In HYBRID mode the two readers must agree. On by default and listed here
     * so turning it off is recorded as a loosening rather than being a
     * property of which mode somebody chose.
     */
    bool   requireReaderAgreement = true;

    /* A thinly taught class has no measurable spread, so its confidence is not
     * a calibrated number. Treating it as one is how a class taught from a
     * single presentation starts passing parts. */
    bool   refuseThinlyTaught = true;

    /*
     * Imaging guards. Absolute, because they are about the picture rather than
     * about one character: a row at half the contrast of its neighbours is a
     * character problem, a row at 8 grey levels is a lighting problem.
     */
    double minRowContrast  = 0.0;   // grey levels
    double maxGlareFrac    = 0.0;   // fraction of the row's area at saturation
    double minCharHeightPx = 0.0;   // too small to resolve below this

    /*
     * Switching a guard off is a decision somebody has to make explicitly, and
     * the recipe records who and when. This struct only carries the state.
     */
    bool guardNoText       = true;
    bool guardLowContrast  = true;
    bool guardGlare        = true;
    bool guardRoiTruncated = true;
    bool guardTextTooSmall = true;

    /* Enough independent presentations to stand behind the limits. */
    bool enoughPresentations() const
    {
        return presentations >= minPresentations;
    }

    /* Whether Teach gave this recipe anything to judge the pixels by. */
    bool pixelLimitsSet() const
    {
        return minInkRatio > 0 || minContrastRatio > 0
            || minStrokeRatio > 0 || minWidthRatio > 0
            || maxInkRatio > 0 || maxContrastRatio > 0
            || maxStrokeRatio > 0 || maxWidthRatio > 0;
    }
};

struct CharVerdict
{
    bool    ok     = false;
    Reason  reason = Reason::CharacterMissing;
    Source  source = Source::None;
    std::string label;

    // what each source said, for the report and the log
    double posterior = 0, margin = 0;
    int    competitorClass = -1;
    double inkRatio = 0, contrastRatio = 0, strokeRatio = 0, widthRatio = 0;
    bool   hadBox = false;
    double exemplarCorr = 0, exemplarOverlap = 0;
    bool   hadExemplar = false;

    /* The character-by-character path, where it ran. */
    bool   hadClassifier = false;
    bool   classifierDecided = false;
    std::string classifierLabel, classifierRunnerUp;
    double classifierConfidence = 0, classifierMargin = 0;
    bool   classifierThinlyTaught = false;
};

struct Verdict
{
    bool   pass   = false;
    Reason reason = Reason::NoReference;
    Source source = Source::None;
    std::string detail;

    std::vector<CharVerdict> chars;
    int failedAt = -1;          // first failing character, or -1

    int extras = 0;             // confident emissions with no expected counterpart

    /* A one-line summary for the log: "NG CharacterMismatch at 4 (expected S)". */
    std::string summary() const;
};

/*
 * What the picture itself says, before any character is looked at.
 *
 * `rowContrast`, `glareFrac` and `charHeightPx` are measured by the caller from
 * the chosen row; `touchesRoiEdge` is true when the row's box reaches the edge
 * of the region the operator drew, which means the marking may continue outside
 * it and the reading may be a fragment.
 */
struct Imaging
{
    bool   haveRow      = false;
    bool   rowAmbiguous = false;
    bool   touchesRoiEdge = false;
    double rowContrast  = 0;
    double glareFrac    = 0;
    double charHeightPx = 0;
    double skewDeg      = 0;
    double maxSkewDeg   = 0;
};

/* The imaging guards on their own, so run mode can refuse before recognition. */
Verdict checkImaging(const Imaging &img, const Limits &lim);

/*
 * Evidence from the character-by-character path, for one aligned position.
 *
 * `present` false means CHAR mode did not run, and the source does not vote.
 * It never votes PASS: an absent opinion is absent, not favourable.
 */
struct ClassifierEvidence
{
    bool   present = false;
    bool   decided = false;          // false => UNKNOWN, which is a refusal
    std::string label, runnerUp;
    double confidence = 0, margin = 0;
    bool   thinlyTaught = false;
    std::string why;                 // when !decided
};

/*
 * Everything the verdict needs that the LINE path alone does not produce.
 *
 * Defaulted so the released call sites and their tests are untouched: an
 * `Extras` nobody filled in carries no classifier opinion, no format check and
 * no disagreement, which is exactly the LINE-mode behaviour.
 */
struct Extras
{
    /* Parallel to `labels`. Shorter is allowed: the missing tail simply has no
     * classifier opinion. */
    std::vector<ClassifierEvidence> classifier;

    /*
     * The format check, when the recipe carries a template. Not a
     * format::Check by value, so this header does not drag FormatTemplate.h
     * into every translation unit that judges.
     */
    bool        formatChecked = false;
    bool        formatOk = true;
    std::string formatDetail;

    /* HYBRID: did the two readers agree about the characters. */
    bool        readersCompared = false;
    bool        readersAgree = true;
    std::string readerDisagreement;
};

/*
 * The full verdict.
 *
 * `labels` are the expected characters as text, one per aligned position.
 * `bank` may be null; where it is, or where a class was never taught, the
 * exemplar source simply does not vote -- it never votes "pass".
 */
Verdict judge(const Imaging &img,
              const ctc::AlignResult &align,
              const glyphbox::Row &row,
              const std::vector<std::string> &labels,
              const exemplar::Bank *bank,
              const Limits &lim,
              const Extras &extra = Extras());

} // namespace verify

#endif // VIZBOT_OCR_VERIFY_STRING_H
