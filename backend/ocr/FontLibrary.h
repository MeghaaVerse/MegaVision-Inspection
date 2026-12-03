#ifndef VIZBOT_OCR_FONT_LIBRARY_H
#define VIZBOT_OCR_FONT_LIBRARY_H

/*  FontLibrary — the characters an operator has confirmed, with their history.
 *  ──────────────────────────────────────────────────────────────────────────
 *
 *  One recipe's taught characters: the crop, the label a person put on it, and
 *  where it came from. It is the training set for that recipe's classifier and
 *  the evidence for its calibration, so it has to be able to answer, months
 *  later, "who said this was a B, from which part, on which shift".
 *
 *  WHY NOT exemplar::Bank
 *
 *  That class averages every sample of a class into one mean appearance, which
 *  is what you want for "does this look like a taught good B" and is why
 *  VerifyString uses it. Averaging destroys exactly what this needs: the
 *  individual crops a classifier must be trained on, and the provenance that
 *  says how independent they are. Both exist, and the Bank is BUILT FROM this
 *  -- the library is the record, the Bank is a derived summary.
 *
 *  WHY PROVENANCE IS NOT OPTIONAL
 *
 *  The calibration policy is "accept nothing worse than the worst good part
 *  seen", so the false-FAIL floor is about 1/(N+1) where N is the number of
 *  INDEPENDENT presentations. Thirty photographs of one part sitting in the
 *  fixture is N=1 with thirty labels on it, and a library that cannot tell
 *  those apart will report a calibration thirty times stronger than it is.
 *  Measured on real frames: the same part moved scores 0.991-1.000 against
 *  itself, different presentations 0.938-0.966 -- so near-duplicates are
 *  detectable, and this refuses to count them as independent.
 *
 *  NOTHING HERE JUDGES. It stores, counts, and reports what it holds.
 */

#include <opencv2/opencv.hpp>

#include <map>
#include <string>
#include <vector>

namespace fontlib {

/* Where one taught character came from. Every field is required; a glyph with
 * no named operator is not confirmed by anybody. */
struct Provenance
{
    std::string sourceFrame;     // the frame's content hash, not its filename
    std::string presentationId;  // the part, as placed: changes when it is re-placed
    std::string session;         // one teach sitting
    std::string operatorName;    // who confirmed the label
    std::string timestamp;       // ISO 8601
    int         position = -1;   // where in the row it sat
    std::string rowText;         // the whole string it came from, for context

    /*
     * The REGION this crop was cut from, in frame pixels.
     *
     * Recorded because moving it between teachings is the single most
     * damaging thing an operator can do to a font library, and nothing used to
     * notice. Crops of one letter taught at different regions came out at
     * different sizes and aspects -- measured on this project's own library,
     * 183x173 and 266x277 for the same 'A' -- and a matcher comparing those is
     * comparing two different pictures. It scored 12%. Cut at one steady
     * region, the same images scored 100%.
     *
     * So the region travels with the crop, the census reports when they
     * disagree, and the Teach tab can say so before more crops are added to a
     * library that cannot work.
     */
    int roiX = 0, roiY = 0, roiW = 0, roiH = 0;

    bool haveRoi() const { return roiW > 0 && roiH > 0; }

    bool complete() const
    {
        return !sourceFrame.empty() && !presentationId.empty() && !session.empty()
            && !operatorName.empty() && !timestamp.empty();
    }
};

struct Glyph
{
    std::string label;           // what a person said it is
    cv::Mat     grey;            // the crop, as the engine saw it
    cv::Mat     ink;             // its binarisation at the row's threshold
    Provenance  prov;

    /*
     * The operator was asked to look twice because the reader offered a
     * look-alike. Kept so a report can say which labels rest on a confirmation
     * against a confusable rather than on an obvious glyph.
     */
    bool        confusableConfirmed = false;
    std::string confusedWith;

    /* Added from a frame that FAILED, to teach a legitimate appearance the
     * recipe was rejecting. Tracked separately because a library fed only on
     * failures drifts toward accepting damage. */
    bool        addedFromFailure = false;

    /*
     * ---- The per-character MEASUREMENTS, taken when this crop was taught ---
     *
     * Without these, calibration cannot finish. The limits are "accept nothing
     * worse than the worst good part seen", and that sentence is about
     * measurements -- so a library holding only crops can produce a classifier
     * and nothing else, and Calibrate can only ever refuse.
     *
     * Each is the ratio to the row's own median at the moment of teaching,
     * which is the same quantity the verdict later compares against. Taking
     * them at teach time rather than re-deriving them at calibrate time
     * matters: the row's median depends on the whole row, and the row is no
     * longer in front of us.
     *
     * `measured` false means this crop carries no evidence -- the character
     * was found but nothing could be measured inside it -- and it is then
     * excluded from the limits rather than contributing a zero.
     */
    bool        measured = false;
    double      inkRatio = 0, contrastRatio = 0, strokeRatio = 0, widthRatio = 0;

    /*
     * The same four quantities BEFORE the row's median was divided out: ink in
     * pixels, contrast in grey levels, stroke and width in pixels.
     *
     * Kept because the ratios above are only meaningful when the row had
     * something to be relative to. A row of one character is its own median,
     * so its ratios are all exactly 1.000 and say nothing whatever. For those
     * the divisor has to come from the other placements of the SAME character,
     * which only calibration can see -- it needs the raw numbers to do it.
     *
     * `rowCells` records which case this crop came from, so neither teaching
     * nor calibration has to guess: 1 means there was no row reference.
     */
    double      inkAbs = 0, contrastAbs = 0, strokeAbs = 0, widthAbs = 0;
    int         rowCells = 0;

    /* Whether this crop's ratios are relative to its row, or have to be taken
     * against the class median that calibration computes. */
    bool rowRelative() const { return rowCells >= 2; }
    bool haveAbsolutes() const
    {
        return inkAbs > 0 && contrastAbs > 0 && strokeAbs > 0 && widthAbs > 0;
    }
    /* From the alignment, where a reference was available. */
    double      posterior = 0, margin = 0;
    /* From the recipe's own classifier, where one was trained at teach time. */
    double      classifierConfidence = 0, classifierMargin = 0;

    bool valid() const { return !label.empty() && !grey.empty() && prov.complete(); }
};

/* What the library holds, for the Teach screen and for any report. */
struct Census
{
    int glyphs = 0;
    /* Crops that carry a measurement but not a usable one: taught one
     * character at a time, so every ratio is 1.000 by construction. Reported
     * so the Teach tab can say why calibration will refuse. */
    int degenerateGlyphs = 0;

    /*
     * How many DIFFERENT regions the crops were cut from.
     *
     * One is what a working library looks like. More than one means the box
     * was moved between teachings, and crops of the same character then differ
     * in size and aspect for a reason that has nothing to do with the
     * character. It is the single most damaging thing to a font library and
     * nothing used to report it.
     */
    int distinctRegions = 0;

    /* The region most crops were taught at, in frame pixels. Zero width when
     * no crop recorded one (a library taught before they were). */
    int roiX = 0, roiY = 0, roiW = 0, roiH = 0;

    /* How many crops carry measurements. Calibration counts THESE, not crops:
     * a library of unmeasured crops cannot produce a limit. */
    int measuredGlyphs = 0;
    int measuredPresentations = 0;
    int labels = 0;
    int presentations = 0;          // distinct presentationId
    int sessions = 0;               // distinct session
    int fromFailures = 0;
    int nearDuplicatesRejected = 0;
    std::map<std::string, int> perLabel;
    std::map<std::string, int> presentationsPerLabel;

    /* Labels with only one presentation behind them. A classifier trained on
     * those has seen one placement of that character and nothing else. */
    std::vector<std::string> singlePresentationLabels() const;
};

/*
 * Why an add was refused. A refusal is never silent: the operator asked for
 * this crop to be remembered and has to be told it was not.
 */
enum class AddResult { Added, NearDuplicate, Incomplete, Unusable, Full };
const char *addResultName(AddResult r);

class Library
{
public:
    /*
     * The near-duplicate limit, as a correlation.
     *
     * 0.98 is measured, not chosen: the same part moved and re-presented
     * scored 0.991-1.000 against itself and 0.938-0.966 against a different
     * presentation. Anything above this is the same photograph of the same
     * placement, however it reached here, and counting it as a second
     * presentation would overstate the calibration.
     */
    static constexpr double kDuplicateCorrelation = 0.98;

    /* A cap, so a runaway "add on every frame" cannot fill the disk. */
    static constexpr int kMaxGlyphs = 4000;

    AddResult add(const Glyph &g, std::string *why = nullptr);

    /* Remove one glyph by index, or every glyph of a label. Both are operator
     * actions and both are recorded by the caller in the recipe's audit. */
    bool eraseAt(int index);
    int  eraseLabel(const std::string &label);

    const std::vector<Glyph> &glyphs() const { return m_glyphs; }
    std::vector<std::string>  labels() const;
    Census census() const;

    /*
     * The mean-appearance bank VerifyString judges against, built from what is
     * stored here. Derived on demand so the two can never disagree.
     */
    bool buildExemplarBank(const std::string &path) const;

    /*
     * A content hash of the library, so a calibration can be bound to the
     * exact set of glyphs it was computed from. Adding or removing one glyph
     * changes it, which returns the recipe to NOT_CALIBRATED.
     */
    std::string contentHash() const;

    bool save(const std::string &dir) const;
    bool load(const std::string &dir);

    /*
     * Crops and labels for an offline recogniser fine-tune, in the layout the
     * training script expects: <dir>/<split>/<label>/<hash>.png plus a
     * labels.csv. The split is by PRESENTATION, never by glyph -- splitting by
     * glyph puts two crops of the same placement on both sides and reports a
     * validation accuracy that is partly a memory test.
     */
    bool exportTrainingData(const std::string &dir, double heldOutFraction = 0.25,
                            std::string *why = nullptr) const;

    int  size() const { return int(m_glyphs.size()); }
    bool empty() const { return m_glyphs.empty(); }

private:
    std::vector<Glyph> m_glyphs;
    int m_nearDuplicatesRejected = 0;
};

} // namespace fontlib

#endif // VIZBOT_OCR_FONT_LIBRARY_H
