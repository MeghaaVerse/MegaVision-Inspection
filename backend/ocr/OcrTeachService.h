#ifndef VIZBOT_APP_OCR_TEACH_SERVICE_H
#define VIZBOT_APP_OCR_TEACH_SERVICE_H

/*  OcrTeachService — teach a part's characters from the web UI.
 *  ──────────────────────────────────────────────────────────────────────────
 *
 *  The operator-facing half of character verification: show a frame's row cut
 *  into numbered character cells, let a person confirm what each one is, and
 *  store the confirmed crops with enough provenance to be audited a year later.
 *
 *  WHY PREVIEW AND STORE ARE SEPARATE CALLS
 *
 *  Because the cut has to be AGREED before anything is written. A crop with the
 *  wrong label on it teaches the recipe to accept the wrong glyph, which is
 *  worse than having no exemplar at all -- so the operator sees the numbered
 *  cells first, and nothing is stored until the cell count matches the string
 *  they typed. The refusal is the feature.
 *
 *  WHAT A PRESENTATION IS, AND WHY THE UI HAS TO NAG ABOUT IT
 *
 *  The part removed from the fixture and put back. Not another photograph. The
 *  calibration policy accepts nothing worse than the worst good part seen, so
 *  the false-FAIL floor is about 1/(N+1) in INDEPENDENT presentations: thirty
 *  photographs of one placement is N=1 wearing a 30, and a recipe calibrated
 *  from it would look thirty times stronger than it is. Near-duplicates are
 *  refused at a measured correlation and the page is told why, because an
 *  operator who is not told will reasonably keep pressing the button.
 *
 *  NOTHING HERE PRODUCES A VERDICT. It produces exemplars and, where there are
 *  enough independent presentations, the LIMITS a verdict could later be judged
 *  against. Calibration that cannot be justified comes back uncalibrated with
 *  the reason, never partially done.
 */

#include <QJsonObject>
#include <QString>

#include <functional>
#include <memory>
#include <mutex>

#include <opencv2/core.hpp>

namespace vizbot::app {

class OcrTeachService
{
public:
    explicit OcrTeachService(QString dataRoot);

    /*
     * Where "the frame on screen right now" comes from.
     *
     * Teaching from a FILE was the wrong default and it showed the moment the
     * feature was used: the operator is looking at a live preview with the
     * region already drawn on it, and the tab was asking them to type a path
     * and four fractions describing what was in front of them. The frame they
     * mean is the one the camera just produced, so the service is given a way
     * to ask for it.
     *
     * A callable rather than a CameraSession pointer, so this layer keeps
     * knowing nothing about the camera stack and a test can hand it a Mat.
     */
    void setFrameProvider(std::function<cv::Mat()> provider);
    ~OcrTeachService();

    OcrTeachService(const OcrTeachService&) = delete;
    OcrTeachService& operator=(const OcrTeachService&) = delete;

    /*
     * Cut one frame's region into character cells and return them WITHOUT
     * storing anything.
     *
     *   image     a path, relative to the data root or absolute
     *   roi       [x, y, w, h] as fractions of the frame
     *   expected  what the operator has read off the part, optional at preview
     *
     * Returns the cells with their boxes, the row's own measurements, a preview
     * PNG of the numbered cut, and whether the count matches `expected`.
     */
    QJsonObject preview(const QJsonObject& request, QString* error);

    /*
     * Store the confirmed characters. Refuses unless the cell count matches the
     * confirmed string, and refuses each crop that is the same placement as one
     * already taught for that label.
     *
     * Needs `library`, `operatorName` and `presentation`; a glyph without a
     * named operator cannot be audited, so it is not stored.
     */
    QJsonObject store(const QJsonObject& request, QString* error);

    /* What the library holds: counts, per-label presentations, thinly taught
     * classes, how much came from rejected frames, and the classifier's
     * leave-one-presentation-out accuracy where it can be measured at all. */
    QJsonObject census(const QString& library, QString* error) const;

    /* One stored glyph's crop, as a file on disk, for the library browser. */
    QString glyphImagePath(const QString& library, int index) const;

    /* Remove one glyph, or every glyph of a label. An operator action, and the
     * caller records it in the recipe's audit. */
    QJsonObject remove(const QJsonObject& request, QString* error);

    /*
     * The limits, from the presentations stored in the library.
     *
     * Reports what it set AND why it refused where it did -- too few
     * presentations, an unapproved margin, a class with no measurable spread.
     * An uncalibrated answer with a reason is the useful output here; a number
     * with no justification is not.
     */
    QJsonObject calibrate(const QJsonObject& request, QString* error);

private:
    /* The real work. The public forms wrap these so an OpenCV throw becomes a
     * sentence rather than an empty 500. */
    QJsonObject previewUnguarded(const QJsonObject& request, QString* error);
    QJsonObject storeUnguarded(const QJsonObject& request, QString* error);

    QString resolve(const QString& path) const;

    QString dataRoot_;
    std::function<cv::Mat()> frameProvider_;
    mutable std::mutex mutex_;
};

} // namespace vizbot::app

#endif // VIZBOT_APP_OCR_TEACH_SERVICE_H
