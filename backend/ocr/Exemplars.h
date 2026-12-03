#ifndef VIZBOT_OCR_EXEMPLARS_H
#define VIZBOT_OCR_EXEMPLARS_H

/*  Exemplars — "does this look like the character it is supposed to be?"
 *  ──────────────────────────────────────────────────────────────────────────
 *
 *  THE GAP THIS FILLS
 *
 *  Two things already check a character, and both have a measured blind spot.
 *
 *    The alignment asks the recogniser how probable the expected character is.
 *    It reads straight through a fade: on one part, three faded characters came
 *    back with every posterior at 1.000.
 *
 *    The pixel ratios ask whether there is as much ink, as dark, as thick as its
 *    neighbours. They are blind to a wrong glyph that happens to carry the same
 *    ink -- and worse, a bright scratch RAISES measured contrast (1.37 and 1.79
 *    against a clean 1.00), because the scratch brightens the background inside
 *    the box. All four pixel measures miss it.
 *
 *  Neither asks the obvious question: does this character look like the same
 *  character did on a part we know was good? That needs a picture of a known
 *  good one, and that is what this holds.
 *
 *  WHERE THE PICTURES COME FROM, AND WHY IT MATTERS
 *
 *  Only from frames a human has confirmed against the physical part. An exemplar
 *  taught from an unverified frame teaches the machine to accept whatever that
 *  part happened to look like, including its defects -- and it would do so
 *  invisibly, because everything downstream would then agree with it. The bank
 *  records how many samples each class was taught from and refuses to be used
 *  for a class it has never seen, rather than guessing.
 *
 *  WHAT IT COMPARES
 *
 *  Each character is reduced to a fixed-size normalised patch: the ink-tight box
 *  resized to one shape, with the grey levels standardised inside it. That
 *  removes exposure, part brightness and magnification, which are the three
 *  things that differ legitimately between two good parts.
 *
 *  Two numbers come back, because they fail differently:
 *
 *    correlation   how similar the grey patterns are. Sensitive to a shape that
 *                  is wrong in the middle, such as a scratch or a filled-in hole.
 *    overlap       intersection over union of the ink. Sensitive to a shape that
 *                  is wrong at the edges, such as a broken or bloated stroke.
 *
 *  Aspect ratio is NOT folded into either: the resize destroys it on purpose, so
 *  that a 1 and an M are compared on shape rather than on width, and width is
 *  reported separately by the box measurements.
 *
 *  Report-only. No verdict, no thresholds.
 */

#include <opencv2/opencv.hpp>

#include <map>
#include <string>
#include <vector>

namespace exemplar {

/* The normalised patch everything is compared in. */
constexpr int kPatchW = 24;
constexpr int kPatchH = 32;

/*
 * Slack, in patch pixels, that a sample may be shifted by before comparing.
 *
 * MEASURED, not guessed. Without it, a good character on a good part -- the same
 * part, merely jittered by a fraction of a text height or rotated two degrees --
 * scored as low as 0.11 correlation against its own exemplar, because the
 * ink-tight box lands a pixel or two differently and a 24x32 patch notices. The
 * comparison has to be about the shape, not about where the box edge fell, so
 * the exemplar is slid over the sample and the best position wins. A defect does
 * not improve under a two-pixel shift; a boxing wobble disappears under one.
 */
constexpr int kSlack = 3;

struct Sample
{
    // (kPatchH + 2*kSlack) x (kPatchW + 2*kSlack): the patch plus room to slide
    cv::Mat grey;   // CV_32F, zero mean and unit variance
    cv::Mat ink;    // CV_8U, 0 or 255
    bool ok = false;
};

/*
 * One character's taught appearance.
 *
 * `grey` is the mean of its samples and `ink` the majority vote, so a single odd
 * sample cannot define the class. `spread` is the mean correlation of the
 * samples to that mean -- how consistent the taught examples were with each
 * other, which is the only honest scale for judging a new one. A class taught
 * from one sample has no spread and says so.
 */
struct Exemplar
{
    std::string label;
    cv::Mat grey, ink;
    int     samples = 0;
    double  spread  = 0.0;
    bool    valid() const { return samples > 0 && !grey.empty(); }
};

struct Score
{
    bool   compared   = false;
    double correlation = 0.0;   // -1..1, at the best alignment
    double overlap     = 0.0;   //  0..1, at that same alignment
    int    shiftX = 0, shiftY = 0;   // where the best alignment was
    int    taughtFrom  = 0;
    double taughtSpread = 0.0;
    std::string why;            // when !compared
};

/* A glyph's crop, reduced to the comparable form. Empty input yields !ok. */
Sample makeSample(const cv::Mat &greyCrop, const cv::Mat &inkCrop);

class Bank
{
public:
    /* Teach one example of `label`. Only ever called with confirmed-good data. */
    void add(const std::string &label, const Sample &s);

    /* Finish teaching: compute the means and each class's spread. */
    void finalise();

    Score compare(const std::string &label, const Sample &s) const;

    bool  has(const std::string &label) const;
    int   classCount() const { return int(m_exemplars.size()); }
    int   sampleCount() const;
    std::vector<std::string> labels() const;
    const Exemplar *get(const std::string &label) const;

    /* A sheet of every taught class, for looking at what was learned. */
    cv::Mat render() const;

    bool save(const std::string &path) const;
    bool load(const std::string &path);

private:
    std::map<std::string, Exemplar>          m_exemplars;
    std::map<std::string, std::vector<Sample>> m_pending;
    bool m_finalised = false;
};

} // namespace exemplar

#endif // VIZBOT_OCR_EXEMPLARS_H
