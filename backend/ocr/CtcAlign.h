#ifndef VIZBOT_OCR_CTC_ALIGN_H
#define VIZBOT_OCR_CTC_ALIGN_H

/*  CtcAlign — scoring an EXPECTED string against a recogniser's own output.
 *  ──────────────────────────────────────────────────────────────────────────
 *
 *  The recogniser answers "what is written here?" by taking the most probable
 *  character at each step. That is the right question for reading an unknown
 *  document and the wrong one for verifying a known part: a confident misread
 *  is still the most probable string the greedy decode could see, which is how
 *  a reading one character out came back at 0.759 confidence on a real part.
 *
 *  This asks the other question instead:
 *
 *      How probable is the string I EXPECT, given this image, and exactly
 *      where does the image disagree with it?
 *
 *  It needs no new model and no retraining. The recogniser already emits a
 *  T x C grid -- T positions across the strip, C classes at each -- and the
 *  CTC forward-backward algorithm turns that grid plus an expected string into
 *  an exact answer.
 *
 *  WHAT COMES OUT, and what each number is for:
 *
 *    logProbExpected   log P(expected string | image). Sums EVERY alignment of
 *                      the string to the grid, not one.
 *    logProbBest       log P(best unconstrained path). What the image most
 *                      looks like, whatever that is.
 *    gapPerChar        (best - expected) / length. Near zero means the image
 *                      agrees with the expectation; large means the image is
 *                      saying something else entirely. This is the number that
 *                      catches a confident misread, and it is length-normalised
 *                      so a long string is not penalised for being long.
 *    chars[i]          per expected character: the posterior it actually
 *                      received where it should have been, what beat it if
 *                      anything, the timestep it peaked at (which Layer 4 binds
 *                      to ink), and a status.
 *    extraTimesteps    confident emissions with no expected counterpart.
 *
 *  ON NORMALISATION — this matters and is easy to get wrong.
 *
 *  Probabilities are computed over the FULL class set. A declared character set
 *  may be used to NAME a competitor, never to renormalise: renormalising over
 *  37 classes instead of 18,383 inflates every confidence and shrinks exactly
 *  the B/8 margin this module exists to measure. The caller passes the whole
 *  row; this code never drops a class.
 *
 *  Pure: no Qt, no OpenCV, no engine. It takes a float array and gives numbers
 *  back, so it can be exercised on synthetic grids with no models deployed.
 */

#include <cstddef>
#include <string>
#include <vector>

namespace ctc {

enum class CharStatus {
    OK,              // the expected character dominates, with margin
    MISMATCH,        // a different character dominates here
    MISSING,         // blank dominates and little mass reached this position
    EXTRA,           // (reported on the result, not on an expected position)
    LOW_CONFIDENCE,  // expected wins, but not by enough to trust
    UNREADABLE       // little mass, and blank did NOT win: something is there
                     // and the model cannot say what. Damaged, faded, or a
                     // glyph the model has never seen.
};

const char *statusName(CharStatus s);

struct AlignedChar
{
    int    expectedClass   = -1;
    double posterior       = 0.0;  // most mass this character got at any step
    int    peakTimestep    = -1;   // where that was; Layer 4 binds ink to this
    int    competitorClass = -1;   // what beat it there, if anything
    double competitorScore = 0.0;
    double margin          = 0.0;  // expected minus best rival at that step
    CharStatus status      = CharStatus::UNREADABLE;
};

struct AlignResult
{
    bool   ok              = false;  // the string can be aligned to this grid at all
    double logProbExpected = 0.0;
    double logProbBest     = 0.0;
    double gapPerChar      = 0.0;
    std::vector<AlignedChar> chars;
    std::vector<int> extraTimesteps;
    std::string why;                 // why ok is false, when it is

    bool allOk() const
    {
        for (const AlignedChar &c : chars)
            if (c.status != CharStatus::OK) return false;
        return ok && !chars.empty();
    }
};

/*
 * How the grid is to be read, and where the line between statuses falls.
 *
 * The thresholds are NOT universal constants: they are recipe parameters, and
 * Teach calibrates them from accepted good reads. The defaults here are only
 * what a caller gets when it says nothing.
 */
struct AlignParams
{
    /*
     * What the caller is handing over. This is DECLARED, never guessed.
     *
     * A heuristic that sniffs the input can be wrong on a peaked or oddly
     * scaled grid, and being wrong silently shifts every probability in the
     * result -- the kind of fault that produces plausible numbers and a wrong
     * verdict. So the engine wrapper states which it passes, and the claim is
     * then CHECKED: a grid that does not look like what was claimed fails
     * loudly rather than being reinterpreted.
     */
    enum class Input {
        Probabilities,  // rows are a softmax already (what the shipped engines emit)
        Logits          // rows are unnormalised; log-softmax over ALL classes
    };

    Input  input        = Input::Probabilities;
    bool   verifyInput  = true;   // check the claim; refuse on a mismatch
    int    blankClass   = 0;
    double minPosterior = 0.50;  // below this the position is MISSING or UNREADABLE
    double minMargin    = 0.10;  // expected must beat its rival by this to be OK
    double extraMinProb = 0.50;  // a non-blank spike this confident with no
                                 // expected counterpart is an EXTRA
};

/*
 * `logits` is T rows of C values, row-major. `expected` holds the class id of
 * each expected character, in order; the blank class must not appear in it.
 */
/*
 * An expected string as the class ids the aligner works in.
 *
 * WHITESPACE IS DROPPED. The shipped judge ignores spaces -- the detector
 * splits and joins them freely, so "AB 123 C" and "AB123C" are the same
 * reading to it -- and the aligner has to agree, or every space in a recipe
 * becomes a MISSING on a perfectly good part. The dictionary does carry a
 * space class (it is the last one), but the recogniser emits it only
 * sometimes, so matching on it would make the verdict depend on whether the
 * detector happened to split a row.
 *
 * CASE IS NOT FOLDED. The judge upper-cases both sides; this does not, because
 * a lowercase rival is a real confusion on stamped metal and is worth seeing
 * as LOW_CONFIDENCE rather than hidden. Measured on this model: a clean "A"
 * came back with "a" as runner-up.
 *
 * A character the dictionary has no class for is appended to `unmapped` and
 * skipped, so the caller can say which character it cannot check rather than
 * silently verifying a shorter string.
 */
std::vector<int> expectedClasses(const std::string &text,
                                 const std::vector<std::string> &charList,
                                 std::string *unmapped = nullptr);

AlignResult align(const float *logits, int T, int C,
                  const std::vector<int> &expected,
                  const AlignParams &params = AlignParams());

} // namespace ctc

#endif // VIZBOT_OCR_CTC_ALIGN_H
