#ifndef VIZBOT_OCR_CHAR_CLASSIFIER_H
#define VIZBOT_OCR_CHAR_CLASSIFIER_H

/*  CharClassifier — "is this cell the character it should be?", on this Pi.
 *  ──────────────────────────────────────────────────────────────────────────
 *
 *  Trained per recipe from that recipe's font library, on the device, in the
 *  time an operator will wait at a Teach screen. It takes one character cell
 *  and reports which taught class it looks like, how strongly, and what came
 *  second -- which is the number that separates a character the method is sure
 *  of from one it guessed between two candidates.
 *
 *  WHY A SECOND OPINION AT ALL
 *
 *  The shared recogniser was trained on somebody else's text. It is good at
 *  reading and it has never seen this customer's punch, so its confidence is a
 *  statement about text in general. A classifier trained on thirty confirmed
 *  crops of THIS marking is a statement about this marking, and the two
 *  disagreeing is information: measured on this project, the line reader
 *  returned posterior 1.000 on three characters that were visibly faded.
 *
 *  WHAT IT REFUSES TO DO
 *
 *  Name the nearest class regardless. A cell holding damage, swarf or half a
 *  character is not a character, and a nearest-neighbour method will always
 *  find a nearest neighbour. So a distance limit learned from the training
 *  data itself decides whether the cell is in-distribution at all, and
 *  anything outside it comes back UNKNOWN with the distance that put it there.
 *  UNKNOWN is a refusal, and downstream it is an NG.
 *
 *  WHY HOG AND k-NEAREST-NEIGHBOUR
 *
 *  Because it has to train in seconds on four cores with no accelerator, from
 *  a few dozen examples per class, and be explainable to the person who taught
 *  it -- "it looks most like these three crops you confirmed" is auditable in
 *  a way a small CNN's logit is not. HOG is chosen over raw pixels because it
 *  is a gradient-orientation descriptor: it survives the illumination
 *  differences between one presentation and the next, which raw pixels do not.
 *  The measured alternative is recorded in docs/ocr-reference.md.
 */

#include "FontLibrary.h"

#include <opencv2/opencv.hpp>

#include <map>
#include <string>
#include <vector>

namespace charclass {

/* The cell size every crop is normalised to before features are taken. Fixed,
 * and relative to the glyph rather than the image: a crop is resized by its
 * own ink extent, so magnification cannot change the descriptor. */
constexpr int kCellW = 24;
constexpr int kCellH = 32;

struct Params
{
    /*
     * Neighbours voted. 3 rather than 1 so a single mislabelled crop in the
     * library cannot decide a verdict on its own, and rather than something
     * larger because a class may legitimately hold only a handful of
     * presentations.
     */
    int k = 3;

    /*
     * Match the extracted GLYPH, not the greyscale patch.
     *
     * The smart cameras this is measured against train on the character they
     * segmented out, which is why their libraries survive a change of lamp or
     * a scratched part. Describing the greyscale crop instead describes the
     * metal: on this project's own parts it scored 100% on crops it had
     * memorised and 4% -- chance -- on a fresh photograph of the same letter.
     *
     * On by default, because a font library is a library of SHAPES. Turn it
     * off only for a marking whose shading genuinely carries the identity,
     * which no stamping or etching process produces.
     */
    bool shapeOnly = true;

    /*
     * How far outside the training data a cell may fall and still be named, as
     * a MULTIPLE of that class's own observed spread. Learned, not set: the
     * classifier measures how far taught crops of a class sit from each other
     * and refuses anything this many times further away.
     *
     * 2.5 is the proposal. It is not validated, and it is deliberately on the
     * generous side, because the cost of a tight limit here is a false FAIL
     * while the cost of a loose one is caught by the other evidence sources --
     * alignment, pixels and the exemplar bank all have to agree too.
     */
    double unknownSpreadMultiple = 2.5;

    /*
     * How alike a cell must be to the best taught glyph before it is named,
     * 0..1. Below this the classifier declines rather than naming its nearest
     * guess, because a nearest-neighbour method always HAS a nearest guess.
     *
     * 0.80, from measurement rather than taste. On this project's own parts,
     * leave-one-presentation-out:
     *
     *     correct matches            0.88 .. 1.00
     *     a cell holding swarf       0.44
     *     an UNTAUGHT 'Q' against a taught '0'   0.76
     *
     * So the floor has to sit above 0.76 and below 0.88, and 0.80 is the
     * middle of that. The asymmetry is deliberate: too high costs a refusal,
     * which costs one inspection, and too low puts a wrong character on a part
     * that ships. Where a marking is noisier than this one, expect refusals
     * before expecting mistakes.
     */
    double minSimilarity = 0.80;

    /*
     * A class with fewer than this many INDEPENDENT presentations has no
     * measurable spread, so no distance limit can be learned for it and
     * `unknownSpreadMultiple` has nothing to multiply. Such a class is still
     * classified, and every result from it is flagged `thinlyTaught`.
     */
    int minPresentationsForSpread = 3;
};

/* What the classifier made of one cell. */
struct Prediction
{
    bool        decided = false;      // false => UNKNOWN
    std::string label;                // "" when UNKNOWN
    double      confidence = 0;       // 0..1, from the neighbour distances
    std::string runnerUp;
    double      runnerUpConfidence = 0;
    double      margin = 0;           // confidence - runnerUpConfidence
    double      distance = 0;         // to the nearest taught crop of `label`
    double      distanceLimit = 0;    // what it had to beat
    bool        thinlyTaught = false; // its class has too few presentations
    std::string why;                  // when !decided
};

/* What training produced, reported to the Teach screen rather than logged. */
struct TrainReport
{
    bool ok = false;
    std::string why;
    int classes = 0;
    int samples = 0;
    double trainMs = 0;
    double classifyMsPerCell = 0;

    /*
     * Leave-one-PRESENTATION-out accuracy over the library.
     *
     * Leaving out one CROP would score the classifier against crops of the
     * same placement that stayed in, which is a memory test. Leaving out a
     * presentation asks the only question that matters: given the part
     * presented again, does this still work. With one presentation it cannot
     * be asked at all, and this reports NOT EVALUATED rather than 100%.
     */
    bool   accuracyEvaluated = false;
    double accuracy = 0;
    int    accuracyN = 0;
    std::vector<std::pair<std::string, std::string>> confusions;  // truth -> predicted

    std::vector<std::string> thinClasses;   // too few presentations for a spread
    std::string libraryHash;                // what it was trained from
};

class Classifier
{
public:
    /* Trains from the library. Everything is held in memory; there is no model
     * file, because re-deriving it from the library takes about as long as
     * loading one and cannot go stale. */
    TrainReport train(const fontlib::Library &lib, const Params &p = Params());

    Prediction classify(const cv::Mat &cellGrey) const;

    bool trained() const { return m_trained; }
    int  classCount() const { return int(m_byLabel.size()); }
    const TrainReport &report() const { return m_report; }

    /* The hash of the library this was trained from, so a caller can tell that
     * the library has moved on. */
    const std::string &libraryHash() const { return m_report.libraryHash; }

    /* The feature vector for a crop, exposed so a test can check that the
     * descriptor is unchanged by magnification. */
    static cv::Mat features(const cv::Mat &cellGrey, bool shapeOnly = false);

    /* How alike two normalised glyphs are, 0..1, after aligning them. */
    static double similarity(const cv::Mat &a, const cv::Mat &b);

private:
    struct Sample { cv::Mat feat; std::string label; std::string presentation; };

    Prediction classifyAgainst(const cv::Mat &feat,
                               const std::vector<Sample> &pool) const;

    std::vector<Sample> m_samples;
    std::map<std::string, int> m_byLabel;
    std::map<std::string, double> m_spread;      // learned per class
    std::map<std::string, int> m_presentations;  // per class
    Params m_params;
    TrainReport m_report;
    bool m_trained = false;
};

} // namespace charclass

#endif // VIZBOT_OCR_CHAR_CLASSIFIER_H
