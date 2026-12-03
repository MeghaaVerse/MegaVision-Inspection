#include "OcrTeachService.h"

#include "Calibrate.h"
#include "CharClassifier.h"
#include "CharSegment.h"
#include "LineGrouper.h"
#include "FontLibrary.h"

#include <QCoreApplication>
#include <QDateTime>
#include <QFile>
#include <QDir>
#include <QFileInfo>
#include <QJsonArray>
#include <QRegularExpression>

#include <opencv2/opencv.hpp>

#include <memory>
#include <map>
#include <set>

/*
 * The ink in a crop, with the illumination flattened first.
 *
 * A single Otsu threshold assumes one exposure across the crop. A character
 * etched into a curved, polished part does not get that: the specular
 * highlight sweeping over it is a bigger step in grey level than a one-pixel
 * engraved line, so Otsu splits the crop into LIT and SHADED and stores the
 * shape of the LIGHTING as if it were the character. Every measurement taken
 * from such a mask -- ink, stroke, width -- then describes a reflection that
 * moves when the part is re-seated.
 *
 * LineGrouper's estimator is used rather than a second implementation, so what
 * teaching calls ink and what the read path calls ink are the same thing.
 */
static cv::Mat inkOfCrop(const cv::Mat &grey)
{
    cv::Mat ink = linegroup::inkOf(grey);
    if (!ink.empty()) return ink;
    cv::threshold(grey, ink, 0, 255, cv::THRESH_BINARY_INV | cv::THRESH_OTSU);
    return ink;
}

namespace vizbot::app {

namespace {

/* The same letterbox the read path applies, so a region that worked in the
 * Evaluate tab frames the same pixels here. */
cv::Mat letterbox(const cv::Mat &src, int W = 1332, int H = 990)
{
    if (src.empty()) return src;
    const double k = std::min(double(W) / src.cols, double(H) / src.rows);
    cv::Mat r;
    cv::resize(src, r, cv::Size(), k, k, cv::INTER_AREA);
    cv::Mat out(H, W, src.type(), cv::Scalar::all(0));
    r.copyTo(out(cv::Rect((W - r.cols) / 2, (H - r.rows) / 2, r.cols, r.rows)));
    return out;
}

QString isoNow()
{
    return QDateTime::currentDateTimeUtc().toString(Qt::ISODate);
}

QString withoutSpaces(QString s)
{
    s.remove(QRegularExpression(QStringLiteral("\\s")));
    return s;
}

} // namespace

OcrTeachService::OcrTeachService(QString dataRoot)
    : dataRoot_(std::move(dataRoot))
{
}

OcrTeachService::~OcrTeachService() = default;

void OcrTeachService::setFrameProvider(std::function<cv::Mat()> provider)
{
    frameProvider_ = std::move(provider);
}

QString OcrTeachService::resolve(const QString &path) const
{
    if (path.isEmpty()) return QString();
    return QFileInfo(path).isRelative() ? QDir(dataRoot_).filePath(path) : path;
}

QJsonObject OcrTeachService::preview(const QJsonObject &request, QString *error)
{
    /*
     * Everything below touches OpenCV, which throws. An escaping cv::Exception
     * became a 500 with no body, and the panel then showed the word "Error"
     * and nothing else -- the least useful thing a UI can say. Whatever goes
     * wrong, the operator gets a sentence.
     */
    try {
        return previewUnguarded(request, error);
    } catch (const cv::Exception &e) {
        if (error)
            *error = QStringLiteral("The image could not be processed: %1")
                         .arg(QString::fromStdString(e.msg).trimmed());
        return QJsonObject();
    } catch (const std::exception &e) {
        if (error)
            *error = QStringLiteral("Teaching failed: %1")
                         .arg(QString::fromLatin1(e.what()));
        return QJsonObject();
    }
}

QJsonObject OcrTeachService::previewUnguarded(const QJsonObject &request,
                                              QString *error)
{
    const auto fail = [error](const QString &message) {
        if (error) *error = message;
        return QJsonObject();
    };

    /*
     * The frame. Either the one the camera has right now -- which is what an
     * operator looking at the preview means -- or a stored file for teaching
     * from images captured earlier.
     */
    const bool useCurrent =
        request.value(QStringLiteral("useCurrentFrame")).toBool(false);
    QString imagePath;
    cv::Mat original;

    if (useCurrent) {
        if (!frameProvider_)
            return fail(QStringLiteral(
                "This build cannot reach the camera, so there is no current "
                "frame to teach from. Point at a stored image instead."));
        original = frameProvider_();
        if (original.empty())
            return fail(QStringLiteral(
                "No frame came back. If the machine is live, start the "
                "preview and wait for a picture; if it is running from an "
                "image folder, load an image first. Then teach."));
        imagePath = QStringLiteral("camera:%1")
                        .arg(QDateTime::currentDateTimeUtc()
                                 .toString(Qt::ISODate));
    } else {
        imagePath = resolve(
            request.value(QStringLiteral("image")).toString().trimmed());
        if (imagePath.isEmpty())
            return fail(QStringLiteral(
                "Choose a frame: either take the one the camera has now, or "
                "name a stored image."));
        original = cv::imread(imagePath.toStdString(), cv::IMREAD_ANYCOLOR);
        if (original.empty()) {
            if (!QFileInfo(imagePath).exists())
                return fail(QStringLiteral(
                    "The service cannot see %1. It runs as its own user with "
                    "ProtectHome, so nothing under /home is visible to it; copy "
                    "the frame under %2.").arg(imagePath, dataRoot_));
            return fail(QStringLiteral("Cannot decode %1.").arg(imagePath));
        }
    }

    cv::Mat frame = request.value(QStringLiteral("fullResolution")).toBool(false)
                        ? original : letterbox(original);
    if (frame.channels() == 1) cv::cvtColor(frame, frame, cv::COLOR_GRAY2BGR);

    double roi[4] = { 0, 0, 0, 0 };
    const QJsonArray roiArray = request.value(QStringLiteral("roi")).toArray();
    for (int i = 0; i < 4 && i < roiArray.size(); ++i) roi[i] = roiArray[i].toDouble();

    /*
     * The region may arrive in SOURCE PIXELS instead of fractions.
     *
     * The browser needs the image's size to turn a drawn box into fractions,
     * and it does not always have it -- the camera may not have reported one.
     * That made a missing camera field look exactly like a missing region,
     * which is the worst kind of error message: it tells the operator to do
     * the thing they have already done. The service is holding the frame, so
     * it can do the conversion itself and the question disappears.
     */
    const QJsonArray pixels = request.value(QStringLiteral("roiPixels")).toArray();
    if (roi[2] <= 0 && pixels.size() == 4
        && original.cols > 0 && original.rows > 0) {
        roi[0] = pixels[0].toDouble() / original.cols;
        roi[1] = pixels[1].toDouble() / original.rows;
        roi[2] = pixels[2].toDouble() / original.cols;
        roi[3] = pixels[3].toDouble() / original.rows;
    }

    if (roi[2] <= 0 || roi[3] <= 0)
        return fail(QStringLiteral(
            "Draw a region round ONE row of text. Teaching needs the row, not "
            "the whole frame: the cut is only meaningful inside a region that "
            "holds a single line."));

    const cv::Rect region =
        cv::Rect(int(roi[0] * frame.cols), int(roi[1] * frame.rows),
                 int(roi[2] * frame.cols), int(roi[3] * frame.rows))
        & cv::Rect(0, 0, frame.cols, frame.rows);
    if (region.width < 8 || region.height < 8)
        return fail(QStringLiteral("That region is empty in this frame."));

    cv::Mat grey;
    cv::cvtColor(frame(region), grey, cv::COLOR_BGR2GRAY);

    /* Spaces are not characters: no cell is cut for them, so "A 654 140" is
     * seven characters. Counted, they inflated the count hint (forcing splits
     * inside letters) and shifted every suggested label after the first gap. */
    const QString expected = withoutSpaces(
        request.value(QStringLiteral("expected")).toString());
    charseg::Params params;
    /*
     * The count is a HINT and only rearranges boundaries inside existing ink;
     * it can never add a cell where the row is blank. That is what keeps a
     * missing character missing, and it is why passing the operator's string
     * here is safe.
     */
    params.expectedCount = expected.size();

    charseg::Result cut = charseg::segment(grey, params);

    /*
     * Character boxes drawn by hand: [x, y, w, h] in the region's pixels.
     *
     * For a row the automatic cut gets wrong -- touching characters, a logo in
     * the row, a letter broken by a highlight -- the operator draws each
     * character's box and those ARE the cells. Everything after this treats
     * them exactly like a cut: the count still has to match the typed string
     * before anything is stored, and store() re-cuts from the same boxes.
     *
     * Two things are still decided from the pixels, not the drawing. Each box
     * is trimmed to the ink inside it, so the whitespace of a loose drag is not
     * stored (exemplars are normalised before they are compared). And a box
     * with no ink in it makes the cut unstorable: an empty box must not become
     * a glyph.
     */
    const QJsonArray manualBoxes =
        request.value(QStringLiteral("manualBoxes")).toArray();
    const bool manual = !manualBoxes.isEmpty();
    if (manual) {
        cv::Mat ink = cut.ink;
        if (ink.size() != grey.size()) ink = inkOfCrop(grey);
        const cv::Rect inside(0, 0, grey.cols, grey.rows);
        std::vector<charseg::Cell> cells;
        int empty = 0;
        for (const QJsonValue &v : manualBoxes) {
            const QJsonArray b = v.toArray();
            if (b.size() != 4) continue;
            const cv::Rect drawn = cv::Rect(b[0].toInt(), b[1].toInt(),
                                            b[2].toInt(), b[3].toInt()) & inside;
            if (drawn.width < 3 || drawn.height < 3) continue;
            charseg::Cell cell;
            cell.box = drawn;
            cell.note = "drawn by hand";
            std::vector<cv::Point> on;
            cv::findNonZero(ink(drawn), on);
            if (on.empty()) {
                ++empty;
                cell.note = "drawn by hand - NO INK in this box";
            } else {
                const cv::Rect tight = cv::boundingRect(on);
                cell.box = cv::Rect(drawn.x + tight.x, drawn.y + tight.y,
                                    tight.width, tight.height);
                cell.inkFraction = cv::countNonZero(ink(cell.box)) /
                                   double(cell.box.area());
            }
            cells.push_back(cell);
        }
        std::sort(cells.begin(), cells.end(),
                  [](const charseg::Cell &a, const charseg::Cell &b) {
                      return a.box.x < b.box.x;
                  });

        std::vector<double> widths, heights, pitches;
        for (size_t i = 0; i < cells.size(); ++i) {
            widths.push_back(cells[i].box.width);
            heights.push_back(cells[i].box.height);
            if (i > 0)
                pitches.push_back((cells[i].box.x + cells[i].box.width / 2.0) -
                                  (cells[i - 1].box.x + cells[i - 1].box.width / 2.0));
        }
        const auto median = [](std::vector<double> v) {
            if (v.empty()) return 0.0;
            std::sort(v.begin(), v.end());
            return v[v.size() / 2];
        };
        cut.medianWidth = median(widths);
        cut.medianHeight = median(heights);
        cut.medianPitch = pitches.empty() ? cut.medianWidth : median(pitches);
        for (charseg::Cell &cell : cells)
            cell.widthOverPitch = cut.medianPitch > 0
                                      ? cell.box.width / cut.medianPitch : 1.0;

        cut.ink = ink;
        cut.cells = cells;
        cut.splits = 0;
        cut.merges = 0;
        cut.ok = !cells.empty() && empty == 0;
        cut.why = cut.ok ? charseg::Why::Ok : charseg::Why::NoInk;
        cut.detail = cells.empty()
            ? "No character box is big enough to use. Draw one box round each character."
            : empty ? cv::format("%d of the drawn boxes hold no ink. Move or delete them.", empty)
                    : cv::format("%d character box(es) drawn by hand.", int(cells.size()));
    }

    /*
     * "This region is ONE character".
     *
     * Drawing a box round a single character and then asking where the
     * character boundaries are is the wrong question: there are none. The
     * segmenter answers it anyway, and on a stamped or cast letter whose
     * strokes do not touch -- an A whose bar is a separate blob, a dot-peened
     * glyph, a letter broken by a highlight -- it answers with several cells,
     * none of which is the character.
     *
     * So when the operator says the region holds one character, the cut is
     * collapsed: every cell found becomes one cell, the union of their boxes.
     *
     * The segmenter still RUNS, and that is the point. It supplies the ink
     * mask, so the union is ink-tight -- whitespace the operator included in
     * the drag is trimmed off, which matters because exemplars are normalised
     * before they are compared. More importantly it still decides whether
     * there is any ink at all: a region with none yields no cells, stays
     * unstorable, and cannot become a glyph. Taking the drawn rectangle at
     * face value instead would let an empty box be taught as a character.
     */
    /* Boxes drawn by hand already say where every character is. */
    const bool singleCharacter = !manual &&
        request.value(QStringLiteral("singleCharacter")).toBool(false);
    if (singleCharacter && !cut.cells.empty()) {
        cv::Rect united = cut.cells.front().box;
        int parts = 0;
        for (const charseg::Cell &cell : cut.cells) {
            united |= cell.box;
            parts += cell.parts;
        }

        double ink = 0;
        if (!cut.ink.empty()) {
            const cv::Rect inside =
                united & cv::Rect(0, 0, cut.ink.cols, cut.ink.rows);
            if (inside.width > 0 && inside.height > 0)
                ink = cv::countNonZero(cut.ink(inside)) /
                      double(inside.width * inside.height);
        }

        charseg::Cell whole;
        whole.box = united;
        whole.origin = charseg::Origin::Merged;
        whole.parts = parts;
        whole.inkFraction = ink;
        whole.widthOverPitch = 1.0;
        whole.note = cut.cells.size() == 1
                         ? "one character, as drawn"
                         : "one character, from " +
                               std::to_string(cut.cells.size()) +
                               " ink groups";

        cut.merges += int(cut.cells.size()) - 1;
        cut.splits = 0;
        cut.cells.assign(1, whole);
        cut.medianWidth = united.width;
        cut.medianHeight = united.height;
        cut.medianPitch = united.width;
    }

    QJsonObject out;
    out[QStringLiteral("image")] = imagePath;
    out[QStringLiteral("frameWidth")] = frame.cols;
    out[QStringLiteral("frameHeight")] = frame.rows;
    out[QStringLiteral("region")] = QJsonArray{ region.x, region.y,
                                                region.width, region.height };
    out[QStringLiteral("ok")] = cut.ok;
    out[QStringLiteral("why")] = QString::fromLatin1(charseg::whyName(cut.why));
    out[QStringLiteral("detail")] = QString::fromStdString(cut.detail);
    out[QStringLiteral("strokePx")] = cut.strokePx;
    out[QStringLiteral("medianWidthPx")] = cut.medianWidth;
    out[QStringLiteral("medianHeightPx")] = cut.medianHeight;
    out[QStringLiteral("medianPitchPx")] = cut.medianPitch;
    out[QStringLiteral("splits")] = cut.splits;
    out[QStringLiteral("merges")] = cut.merges;
    out[QStringLiteral("specksDropped")] = cut.droppedSpecks;
    out[QStringLiteral("expected")] = expected;
    out[QStringLiteral("singleCharacter")] = singleCharacter;
    out[QStringLiteral("manual")] = manual;

    QJsonArray cells;
    for (size_t i = 0; i < cut.cells.size(); ++i) {
        const charseg::Cell &cell = cut.cells[i];
        QJsonObject entry;
        /* Frame coordinates, so the page draws over the frame it is showing. */
        entry[QStringLiteral("x")] = cell.box.x + region.x;
        entry[QStringLiteral("y")] = cell.box.y + region.y;
        entry[QStringLiteral("w")] = cell.box.width;
        entry[QStringLiteral("h")] = cell.box.height;
        entry[QStringLiteral("origin")] = manual
            ? QStringLiteral("drawn")
            : QString::fromLatin1(charseg::originName(cell.origin));
        entry[QStringLiteral("parts")] = cell.parts;
        entry[QStringLiteral("inkFraction")] = cell.inkFraction;
        entry[QStringLiteral("widthOverCell")] = cell.widthOverPitch;
        entry[QStringLiteral("note")] = QString::fromStdString(cell.note);
        /* The label the operator's string implies for this position, so the
         * page can show it pre-filled and they only correct what is wrong. */
        if (int(i) < expected.size())
            entry[QStringLiteral("suggested")] = QString(expected.at(int(i)));
        cells.append(entry);
    }
    out[QStringLiteral("cells")] = cells;

    const bool countMatches = !expected.isEmpty()
                           && int(cut.cells.size()) == expected.size();
    out[QStringLiteral("countMatches")] = countMatches;
    /*
     * A count that matches only because it was forced.
     *
     * The count hint lets the cutter split ink until it has as many cells as
     * the operator typed. When the row does not come apart into characters at
     * all -- hollow stamped outlines joined by the dark bands of a curved part
     * -- it slices the row into even pieces that MATCH the count while sitting
     * across the characters, and the labels would be stored on the wrong
     * crops. When most cells were made that way the cut is not evidence of
     * where the characters are, so it is held back.
     */
    int splitCells = 0;
    for (const charseg::Cell &cell : cut.cells)
        if (cell.origin == charseg::Origin::Split) ++splitCells;
    const bool forced = !manual && !singleCharacter && cut.cells.size() > 1
                     && splitCells * 2 > int(cut.cells.size());
    out[QStringLiteral("storable")] =
        cut.ok && countMatches && !forced && !(singleCharacter && expected.size() > 1);
    if (forced && countMatches)
        out[QStringLiteral("blocker")] = QStringLiteral(
            "%1 of the %2 cells had to be split out of joined ink, so this cut "
            "does not show where the characters are -- the cells are even "
            "slices of the row. Check the numbered cut: draw the character "
            "boxes by hand instead.")
            .arg(splitCells).arg(cut.cells.size());
    else if (singleCharacter && expected.size() > 1)
        out[QStringLiteral("blocker")] = QStringLiteral(
            "You marked this region as ONE character but typed %1. Type the "
            "single character this box holds, or clear the mark and let the "
            "row be cut into cells.")
            .arg(expected.size());
    else if (!expected.isEmpty() && !countMatches)
        out[QStringLiteral("blocker")] = (manual
            ? QStringLiteral(
                "You drew %1 character box(es) and typed %2 character(s) "
                "(spaces do not count). Nothing will be stored until those "
                "agree: draw exactly one box per character.")
            : QStringLiteral(
                "The row cut into %1 cell(s) and you typed %2 character(s) "
                "(spaces do not count). Nothing will be stored until those "
                "agree: a crop with the wrong label on it teaches this recipe to "
                "accept the wrong glyph, which is worse than having no exemplar. "
                "Adjust the region so it holds exactly this row, or draw the "
                "character boxes by hand."))
            .arg(cut.cells.size()).arg(expected.size());
    else if (manual && !cut.ok)
        out[QStringLiteral("blocker")] = QString::fromStdString(cut.detail);
    else if (expected.isEmpty())
        out[QStringLiteral("blocker")] = QStringLiteral(
            "Type the string you have read off the PART. Not what the reader "
            "says -- that is the thing being checked.");

    /* The numbered cut, as the operator will judge it. */
    const cv::Mat annotated = charseg::annotate(grey, cut);
    if (!annotated.empty()) {
        const QString dir = QDir(dataRoot_).filePath(QStringLiteral("ocr_teach"));
        QDir().mkpath(dir);
        const QString name = QStringLiteral("preview.png");
        if (cv::imwrite(QDir(dir).filePath(name).toStdString(), annotated))
            out[QStringLiteral("preview")] = name;
    }
    return out;
}

QJsonObject OcrTeachService::store(const QJsonObject &request, QString *error)
{
    try {
        return storeUnguarded(request, error);
    } catch (const cv::Exception &e) {
        if (error)
            *error = QStringLiteral("The crops could not be stored: %1")
                         .arg(QString::fromStdString(e.msg).trimmed());
        return QJsonObject();
    } catch (const std::exception &e) {
        if (error)
            *error = QStringLiteral("Storing failed: %1")
                         .arg(QString::fromLatin1(e.what()));
        return QJsonObject();
    }
}

QJsonObject OcrTeachService::storeUnguarded(const QJsonObject &request,
                                            QString *error)
{
    const auto fail = [error](const QString &message) {
        if (error) *error = message;
        return QJsonObject();
    };

    const QString library = resolve(
        request.value(QStringLiteral("library")).toString().trimmed());
    const QString operatorName =
        request.value(QStringLiteral("operatorName")).toString().trimmed();
    const QString presentation =
        request.value(QStringLiteral("presentation")).toString().trimmed();
    const QString session =
        request.value(QStringLiteral("session")).toString().trimmed();
    const QString confirmed =
        request.value(QStringLiteral("confirmed")).toString().trimmed();
    /* One per cell, as preview() counts them: the spaces between groups are
     * not characters. `confirmed` itself stays as typed for the provenance. */
    const QString confirmedChars = withoutSpaces(confirmed);
    const bool fromFailure = request.value(QStringLiteral("fromFailure")).toBool(false);

    if (library.isEmpty())  return fail(QStringLiteral("Name a font library folder."));
    if (operatorName.isEmpty())
        return fail(QStringLiteral(
            "Your name is required. A taught character with nobody against it "
            "cannot be audited later, so it is not stored."));
    if (presentation.isEmpty())
        return fail(QStringLiteral(
            "Name this presentation. It must change every time the part is taken "
            "out of the fixture and put back -- not per photograph. The "
            "calibration's strength is counted in independent presentations."));
    if (confirmed.isEmpty())
        return fail(QStringLiteral("Confirm the string first."));

    /* Re-cut rather than trusting boxes sent by the page: the browser can be
     * stale, and a crop is only safe to store if it came from this frame as it
     * is now. */
    QJsonObject previewRequest = request;
    previewRequest[QStringLiteral("expected")] = confirmed;
    QString previewError;
    const QJsonObject cut = preview(previewRequest, &previewError);
    if (cut.isEmpty()) return fail(previewError);
    if (!cut.value(QStringLiteral("storable")).toBool(false))
        return fail(cut.value(QStringLiteral("blocker")).toString(
            QStringLiteral("The cut does not match the confirmed string.")));

    const QString imagePath = cut.value(QStringLiteral("image")).toString();
    /*
     * Re-read the SAME frame the cut was made from. For a stored image that is
     * the file; for a live frame it is whatever the camera has now -- which is
     * a different picture, so the cut is redone against it above and the
     * crops stored here come from the frame that was actually cut.
     */
    const cv::Mat original =
        request.value(QStringLiteral("useCurrentFrame")).toBool(false)
            ? (frameProvider_ ? frameProvider_() : cv::Mat())
            : cv::imread(imagePath.toStdString(), cv::IMREAD_ANYCOLOR);
    if (original.empty())
        return fail(QStringLiteral("The frame is no longer available to read "
                                   "the crops from."));
    /* VisionInspectionWizard fix: the SAME geometry preview() cut in. This read
     * "fullResolution ? letterbox : original" -- the inverse of preview() -- so
     * the cell boxes found in one image were cropped out of a differently
     * scaled one (on a frame smaller than the camera's, the black letterbox
     * bars: every stored crop came out blank). A live camera frame already has
     * the letterbox geometry, which is why it never showed there. */
    cv::Mat frame = request.value(QStringLiteral("fullResolution")).toBool(false)
                        ? original : letterbox(original);
    if (frame.channels() == 1) cv::cvtColor(frame, frame, cv::COLOR_GRAY2BGR);
    cv::Mat grey;
    cv::cvtColor(frame, grey, cv::COLOR_BGR2GRAY);

    /* The label per position: whatever the page confirmed, falling back to the
     * typed string. An operator who corrected one cell must not have that
     * correction silently replaced by the string they typed first. */
    const QJsonArray labels = request.value(QStringLiteral("labels")).toArray();

    std::lock_guard<std::mutex> guard(mutex_);
    fontlib::Library store;
    const bool existed = store.load(library.toStdString());

    const bool collect = request.value(QStringLiteral("collectMeasurements"))
                             .toBool(true);
    int measured = 0;

    /*
     * The row's own medians, over every cell the cut produced.
     *
     * Everything stored per character is a RATIO to these, for the same reason
     * the verdict works in ratios: a marking photographed at twice the
     * magnification, or under a brighter lamp, has to produce the same numbers
     * or the limits would describe the camera rather than the part.
     */
    struct RowMedians { bool ok = false; double ink = 0, contrast = 0,
                        stroke = 0, width = 0; } rowMedians;
    const QJsonArray allCells = cut.value(QStringLiteral("cells")).toArray();
    if (collect && !allCells.isEmpty()) {
        std::vector<double> inks, contrasts, strokes, widths;
        for (const QJsonValue &v : allCells) {
            const QJsonObject cell = v.toObject();
            const cv::Rect box(cell.value(QStringLiteral("x")).toInt(),
                               cell.value(QStringLiteral("y")).toInt(),
                               cell.value(QStringLiteral("w")).toInt(),
                               cell.value(QStringLiteral("h")).toInt());
            const cv::Rect clip = box & cv::Rect(0, 0, grey.cols, grey.rows);
            if (clip.width < 3 || clip.height < 3) continue;
            const cv::Mat crop = grey(clip);
            const cv::Mat ink = inkOfCrop(crop);
            inks.push_back(cv::countNonZero(ink));
            double lo = 0, hi = 0;
            cv::minMaxLoc(crop, &lo, &hi);
            contrasts.push_back(hi - lo);
            cv::Mat dist;
            cv::distanceTransform(ink, dist, cv::DIST_L2, 3);
            double half = 0;
            cv::minMaxLoc(dist, nullptr, &half);
            strokes.push_back(2.0 * half);
            widths.push_back(clip.width);
        }
        const auto median = [](std::vector<double> v) {
            if (v.empty()) return 0.0;
            std::sort(v.begin(), v.end());
            return v[v.size() / 2];
        };
        rowMedians.ink = median(inks);
        rowMedians.contrast = median(contrasts);
        rowMedians.stroke = median(strokes);
        rowMedians.width = median(widths);
        rowMedians.ok = rowMedians.ink > 0 && rowMedians.width > 0;
    }

    /*
     * The classifier as it stands BEFORE this placement is added, so a crop is
     * measured against what was already taught rather than against itself.
     */
    std::unique_ptr<charclass::Classifier> classifier;
    if (collect && !store.empty()) {
        auto trained = std::make_unique<charclass::Classifier>();
        if (trained->train(store).ok) classifier = std::move(trained);
    }

    const QJsonArray cells = cut.value(QStringLiteral("cells")).toArray();
    int stored = 0;
    QJsonArray refusals;
    for (int i = 0; i < cells.size(); ++i) {
        const QJsonObject cell = cells.at(i).toObject();
        const cv::Rect box(cell.value(QStringLiteral("x")).toInt(),
                           cell.value(QStringLiteral("y")).toInt(),
                           cell.value(QStringLiteral("w")).toInt(),
                           cell.value(QStringLiteral("h")).toInt());
        const cv::Rect clipped = box & cv::Rect(0, 0, grey.cols, grey.rows);
        if (clipped.width < 3 || clipped.height < 3) continue;

        QString label = i < labels.size() ? labels.at(i).toString() : QString();
        if (label.isEmpty() && i < confirmedChars.size()) label = QString(confirmedChars.at(i));
        if (label.isEmpty()) continue;

        fontlib::Glyph glyph;
        glyph.label = label.toStdString();
        glyph.grey = grey(clipped).clone();
        glyph.ink = inkOfCrop(glyph.grey);
        glyph.prov.sourceFrame = QFileInfo(imagePath).fileName().toStdString();
        glyph.prov.presentationId = presentation.toStdString();
        glyph.prov.session = session.isEmpty() ? std::string("unnamed-session")
                                               : session.toStdString();
        glyph.prov.operatorName = operatorName.toStdString();
        glyph.prov.timestamp = isoNow().toStdString();
        glyph.prov.position = i;
        glyph.prov.rowText = confirmed.toStdString();
        /* The region this crop was cut from, so a library taught at a region
         * that kept moving can be told apart from one that did not. It comes
         * back from the re-cut, which is the authority on where the crops
         * actually came from. */
        const QJsonArray cutRegion = cut.value(QStringLiteral("region")).toArray();
        if (cutRegion.size() == 4) {
            glyph.prov.roiX = cutRegion.at(0).toInt();
            glyph.prov.roiY = cutRegion.at(1).toInt();
            glyph.prov.roiW = cutRegion.at(2).toInt();
            glyph.prov.roiH = cutRegion.at(3).toInt();
        }
        glyph.addedFromFailure = fromFailure;

        /*
         * The MEASUREMENTS, taken now, from this row.
         *
         * Calibration is "accept nothing worse than the worst good part seen",
         * which is a statement about measurements -- so a library of crops
         * alone can train a classifier and nothing else, and Calibrate could
         * only ever refuse. These are ratios to the ROW's own median, which is
         * the same quantity the verdict later compares against, and they have
         * to be taken while the row is still in front of us: the median
         * depends on the whole row, and at calibrate time the row is gone.
         */
        if (collect && rowMedians.ok) {
            const cv::Mat crop = grey(clipped);
            const cv::Mat ink = inkOfCrop(crop);
            const double inkArea = cv::countNonZero(ink);
            double lo = 0, hi = 0;
            cv::minMaxLoc(crop, &lo, &hi);
            const double contrast = hi - lo;
            cv::Mat dist;
            cv::distanceTransform(ink, dist, cv::DIST_L2, 3);
            double strokeHalf = 0;
            cv::minMaxLoc(dist, nullptr, &strokeHalf);

            glyph.measured = true;

            /*
             * The raw numbers, always. They are what a lone character can be
             * calibrated from later: its ratios below are meaningless, but the
             * median of these across placements of the SAME character is a
             * real reference, and only calibration can see enough crops to
             * compute it.
             */
            glyph.inkAbs      = inkArea;
            glyph.contrastAbs = contrast;
            glyph.strokeAbs   = 2.0 * strokeHalf;
            glyph.widthAbs    = clipped.width;
            glyph.rowCells    = cells.size();

            /*
             * The ratios, only where the row had something to be relative to.
             *
             * A row of one character is its own median, so dividing by it
             * yields 1.000 on all four measures -- not a measurement but an
             * arithmetic identity. Storing those would hand calibration four
             * columns of 1.000, from which it would derive limits that accept
             * everything at 1.000, which every lone character scores whatever
             * state it is in. They are left at zero instead, and calibration
             * fills them in from the class median.
             */
            if (cells.size() >= 2) {
                glyph.inkRatio = rowMedians.ink > 0 ? inkArea / rowMedians.ink : 0;
                glyph.contrastRatio =
                    rowMedians.contrast > 0 ? contrast / rowMedians.contrast : 0;
                glyph.strokeRatio =
                    rowMedians.stroke > 0 ? (2.0 * strokeHalf) / rowMedians.stroke : 0;
                glyph.widthRatio =
                    rowMedians.width > 0 ? clipped.width / rowMedians.width : 0;
            }
            /*
             * The classifier's own confidence on the crop being taught, where
             * a classifier already exists. First placement has none, and that
             * is honest: the limit it feeds is simply absent until there is a
             * classifier to measure against.
             */
            if (classifier && classifier->trained()) {
                const charclass::Prediction pr = classifier->classify(crop);
                if (pr.decided) {
                    glyph.classifierConfidence = pr.confidence;
                    glyph.classifierMargin = pr.margin;
                }
            }
            ++measured;
        }

        std::string why;
        const fontlib::AddResult result = store.add(glyph, &why);
        if (result == fontlib::AddResult::Added) {
            ++stored;
        } else {
            QJsonObject refusal;
            refusal[QStringLiteral("position")] = i + 1;
            refusal[QStringLiteral("label")] = label;
            refusal[QStringLiteral("result")] =
                QString::fromLatin1(fontlib::addResultName(result));
            refusal[QStringLiteral("why")] = QString::fromStdString(why);
            refusals.append(refusal);
        }
    }

    if (!store.save(library.toStdString()))
        return fail(QStringLiteral("Cannot write the library to %1.").arg(library));

    QJsonObject out;
    out[QStringLiteral("stored")] = stored;
    out[QStringLiteral("measurementsStored")] = measured;
    out[QStringLiteral("offered")] = cells.size();
    out[QStringLiteral("refusals")] = refusals;
    out[QStringLiteral("createdLibrary")] = !existed;
    QString censusError;
    out[QStringLiteral("census")] = census(library, &censusError);
    return out;
}

QJsonObject OcrTeachService::census(const QString &library, QString *error) const
{
    const QString resolved = resolve(library);
    fontlib::Library store;
    if (resolved.isEmpty() || !store.load(resolved.toStdString())) {
        QJsonObject empty;
        empty[QStringLiteral("exists")] = false;
        empty[QStringLiteral("glyphs")] = 0;
        empty[QStringLiteral("note")] = QStringLiteral(
            "No font library here yet. Teaching the first part creates it.");
        if (error) *error = QString();
        return empty;
    }

    const fontlib::Census counts = store.census();
    QJsonObject out;
    out[QStringLiteral("exists")] = true;
    out[QStringLiteral("path")] = resolved;
    out[QStringLiteral("glyphs")] = counts.glyphs;
    out[QStringLiteral("labels")] = counts.labels;
    out[QStringLiteral("presentations")] = counts.presentations;
    out[QStringLiteral("sessions")] = counts.sessions;
    out[QStringLiteral("fromFailures")] = counts.fromFailures;
    out[QStringLiteral("nearDuplicatesRejected")] = counts.nearDuplicatesRejected;
    out[QStringLiteral("measuredGlyphs")] = counts.measuredGlyphs;
    /* Crops that cannot be calibrated from, so the tab can say so before the
     * operator presses Calibrate and is refused. */
    out[QStringLiteral("degenerateGlyphs")] = counts.degenerateGlyphs;
    out[QStringLiteral("distinctRegions")] = counts.distinctRegions;
    out[QStringLiteral("contentHash")] =
        QString::fromStdString(store.contentHash());

    QJsonArray perLabel;
    for (const auto &entry : counts.perLabel) {
        QJsonObject row;
        row[QStringLiteral("label")] = QString::fromStdString(entry.first);
        row[QStringLiteral("glyphs")] = entry.second;
        const auto found = counts.presentationsPerLabel.find(entry.first);
        row[QStringLiteral("presentations")] =
            found == counts.presentationsPerLabel.end() ? 0 : found->second;
        perLabel.append(row);
    }
    out[QStringLiteral("perLabel")] = perLabel;

    QJsonArray single;
    for (const std::string &label : counts.singlePresentationLabels())
        single.append(QString::fromStdString(label));
    out[QStringLiteral("singlePresentationLabels")] = single;

    /* Every stored glyph, for the browser. The crop is fetched separately so
     * the page loads only what it shows. */
    QJsonArray glyphs;
    const std::vector<fontlib::Glyph> &all = store.glyphs();
    for (size_t i = 0; i < all.size(); ++i) {
        QJsonObject row;
        row[QStringLiteral("index")] = int(i);
        row[QStringLiteral("label")] = QString::fromStdString(all[i].label);
        row[QStringLiteral("presentation")] =
            QString::fromStdString(all[i].prov.presentationId);
        row[QStringLiteral("session")] = QString::fromStdString(all[i].prov.session);
        row[QStringLiteral("operator")] =
            QString::fromStdString(all[i].prov.operatorName);
        row[QStringLiteral("timestamp")] =
            QString::fromStdString(all[i].prov.timestamp);
        row[QStringLiteral("sourceFrame")] =
            QString::fromStdString(all[i].prov.sourceFrame);
        row[QStringLiteral("position")] = all[i].prov.position;
        row[QStringLiteral("rowText")] = QString::fromStdString(all[i].prov.rowText);
        row[QStringLiteral("fromFailure")] = all[i].addedFromFailure;
        glyphs.append(row);
    }
    out[QStringLiteral("glyphList")] = glyphs;

    /*
     * The classifier's own report. Accuracy is leave-one-PRESENTATION-out and
     * is NOT EVALUATED with one presentation -- never 100%, which is what
     * leaving one crop out would have reported.
     */
    if (!store.empty()) {
        charclass::Classifier classifier;
        const charclass::TrainReport report = classifier.train(store);
        QJsonObject model;
        model[QStringLiteral("trained")] = report.ok;
        model[QStringLiteral("classes")] = report.classes;
        model[QStringLiteral("samples")] = report.samples;
        model[QStringLiteral("trainMs")] = report.trainMs;
        model[QStringLiteral("msPerCell")] = report.classifyMsPerCell;
        model[QStringLiteral("accuracyEvaluated")] = report.accuracyEvaluated;
        if (report.accuracyEvaluated) {
            model[QStringLiteral("accuracy")] = report.accuracy;
            model[QStringLiteral("accuracyN")] = report.accuracyN;
        } else {
            model[QStringLiteral("why")] = QString::fromStdString(report.why);
        }
        QJsonArray thin;
        for (const std::string &label : report.thinClasses)
            thin.append(QString::fromStdString(label));
        model[QStringLiteral("thinlyTaught")] = thin;
        QJsonArray confusions;
        for (const auto &pair : report.confusions) {
            QJsonObject entry;
            entry[QStringLiteral("truth")] = QString::fromStdString(pair.first);
            entry[QStringLiteral("predicted")] = QString::fromStdString(pair.second);
            confusions.append(entry);
        }
        model[QStringLiteral("confusions")] = confusions;
        out[QStringLiteral("classifier")] = model;
    }

    if (counts.fromFailures * 2 > counts.glyphs)
        out[QStringLiteral("warning")] = QStringLiteral(
            "More than half of these crops were taught from frames the recipe "
            "REJECTED. Each one moves the limits outward, so a library built "
            "this way drifts toward accepting damage.");
    return out;
}

QString OcrTeachService::glyphImagePath(const QString &library, int index) const
{
    const QString resolved = resolve(library);
    if (resolved.isEmpty() || index < 0) return QString();

    /*
     * LOCKED, and the write is atomic.
     *
     * The library panel puts one <img> per stored crop on the page, so a
     * library of nine arrives as nine simultaneous requests -- and the HTTP
     * gateway serves them on different threads. Unsynchronised, they each
     * loaded the library and wrote the same file at once: measured in a
     * browser, every one of the nine came back 404 while a single request by
     * hand succeeded, which is exactly how a race presents.
     *
     * The crop is written to a per-request temporary and renamed into place,
     * so a reader can never see a half-written PNG even if two requests for
     * the same index overlap.
     */
    std::lock_guard<std::mutex> guard(mutex_);

    fontlib::Library store;
    if (!store.load(resolved.toStdString())) return QString();
    const std::vector<fontlib::Glyph> &all = store.glyphs();
    if (index >= int(all.size())) return QString();

    cv::Mat shown = all[size_t(index)].grey;
    if (shown.empty()) return QString();
    /* Scaled up: a 20-pixel crop is unreadable at 1:1 in a browser. */
    if (shown.cols < 80)
        cv::resize(shown, shown, cv::Size(), 4, 4, cv::INTER_NEAREST);

    const QString dir = QDir(dataRoot_).filePath(QStringLiteral("ocr_teach/glyphs"));
    if (!QDir().mkpath(dir)) return QString();
    const QString path = QDir(dir).filePath(QStringLiteral("glyph-%1.png").arg(index));
    /* VisionInspectionWizard fix: the temporary must END in .png -- cv::imwrite
     * picks its encoder from the last extension, and "<name>.png.<pid>.tmp"
     * has none, so it threw "could not find a writer" for every crop. */
    const QString temporary = QDir(dir).filePath(QStringLiteral("glyph-%1.%2.tmp.png")
                                         .arg(index).arg(QCoreApplication::applicationPid()));
    if (!cv::imwrite(temporary.toStdString(), shown)) return QString();
    QFile::remove(path);
    if (!QFile::rename(temporary, path)) {
        QFile::remove(temporary);
        return QString();
    }
    return path;
}

QJsonObject OcrTeachService::remove(const QJsonObject &request, QString *error)
{
    const QString library = resolve(
        request.value(QStringLiteral("library")).toString().trimmed());
    fontlib::Library store;
    if (library.isEmpty() || !store.load(library.toStdString())) {
        if (error) *error = QStringLiteral("No font library at %1.").arg(library);
        return QJsonObject();
    }

    std::lock_guard<std::mutex> guard(mutex_);
    int removed = 0;
    if (request.contains(QStringLiteral("label"))) {
        removed = store.eraseLabel(
            request.value(QStringLiteral("label")).toString().toStdString());
    } else if (request.contains(QStringLiteral("index"))) {
        removed = store.eraseAt(request.value(QStringLiteral("index")).toInt(-1))
                      ? 1 : 0;
    }
    if (removed == 0) {
        if (error) *error = QStringLiteral("Nothing matched, so nothing was removed.");
        return QJsonObject();
    }
    if (!store.save(library.toStdString())) {
        if (error) *error = QStringLiteral("Cannot write the library to %1.").arg(library);
        return QJsonObject();
    }

    QJsonObject out;
    out[QStringLiteral("removed")] = removed;
    /*
     * The hash changes, which is the point: a calibration is bound to the exact
     * set of glyphs it was computed from, so removing one returns the recipe to
     * NOT_CALIBRATED rather than leaving limits that describe a library that no
     * longer exists.
     */
    out[QStringLiteral("note")] = QStringLiteral(
        "The library's content hash has changed, so any calibration bound to it "
        "no longer applies. Calibrate again before this recipe can judge.");
    QString censusError;
    out[QStringLiteral("census")] = census(library, &censusError);
    return out;
}

QJsonObject OcrTeachService::calibrate(const QJsonObject &request, QString *error)
{
    const QString library = resolve(
        request.value(QStringLiteral("library")).toString().trimmed());
    fontlib::Library store;
    if (library.isEmpty() || !store.load(library.toStdString())) {
        if (error) *error = QStringLiteral("No font library at %1.").arg(library);
        return QJsonObject();
    }

    calibrate::Policy policy;
    policy.minPresentations =
        request.value(QStringLiteral("minPresentations")).toInt(30);
    policy.experiment = request.value(QStringLiteral("experiment")).toBool(false);
    policy.marginFraction =
        request.value(QStringLiteral("marginFraction")).toDouble(0.0);
    policy.marginApprovedBy =
        request.value(QStringLiteral("operatorName")).toString().toStdString();
    policy.marginApprovedAt = isoNow().toStdString();

    const calibrate::Result result = calibrate::fromLibrary(store, policy);

    QJsonObject out;
    out[QStringLiteral("calibrated")] = result.calibrated;
    out[QStringLiteral("experiment")] = result.experiment;
    out[QStringLiteral("presentations")] = result.presentations;
    out[QStringLiteral("measuredGlyphs")] = result.measuredGlyphs;
    out[QStringLiteral("minPresentations")] = policy.minPresentations;
    out[QStringLiteral("contentHash")] = QString::fromStdString(store.contentHash());
    out[QStringLiteral("why")] = QString::fromStdString(result.why);
    out[QStringLiteral("limits")] = QString::fromStdString(result.summary());
    out[QStringLiteral("degenerateCrops")] = result.degenerateCrops;

    /*
     * How many characters can be judged ON THEIR OWN.
     *
     * A character inspected alone has no row to be a ratio against, so it is
     * measured against the median taught for its own class -- and that median
     * needs at least two placements of that character to exist. Without one,
     * run time refuses the character rather than passing it unmeasured. An
     * operator who taught 26 characters and got 4 references needs to be told
     * which 22 are still unusable, by name, rather than discovering it a
     * character at a time on the line.
     */
    out[QStringLiteral("classReferences")] =
        int(result.limits.labelReference.size());
    QJsonArray withoutReference;
    {
        std::map<std::string, std::set<std::string>> seen;
        for (const fontlib::Glyph &g : store.glyphs())
            if (g.measured && !g.rowRelative() && g.haveAbsolutes())
                seen[g.label].insert(g.prov.presentationId);
        for (const auto &entry : store.census().perLabel) {
            const auto it = seen.find(entry.first);
            if (it == seen.end() || it->second.size() < 2)
                withoutReference.append(QString::fromStdString(entry.first));
        }
    }
    out[QStringLiteral("withoutClassReference")] = withoutReference;

    /* What each limit was computed from, so a number in a recipe can be
     * explained a year later rather than merely obeyed. */
    QJsonArray evidence;
    for (const calibrate::Evidence &e : result.evidence) {
        QJsonObject entry;
        entry[QStringLiteral("what")] = QString::fromStdString(e.what);
        entry[QStringLiteral("worst")] = e.worst;
        entry[QStringLiteral("best")] = e.best;
        entry[QStringLiteral("median")] = e.median;
        entry[QStringLiteral("samples")] = e.samples;
        entry[QStringLiteral("limit")] = e.limit;
        evidence.append(entry);
    }
    out[QStringLiteral("evidence")] = evidence;

    QJsonArray thin;
    for (const std::string &label : result.thinCharacters)
        thin.append(QString::fromStdString(label));
    out[QStringLiteral("thinCharacters")] = thin;

    /* The limits themselves, in the shape the recipe stores. */
    if (result.calibrated) {
        QJsonObject limits;
        const verify::Limits &l = result.limits;
        limits[QStringLiteral("calibrated")] = true;
        limits[QStringLiteral("presentations")] = l.presentations;
        limits[QStringLiteral("minPosterior")] = l.minPosterior;
        limits[QStringLiteral("minMargin")] = l.minMargin;
        limits[QStringLiteral("minInkRatio")] = l.minInkRatio;
        limits[QStringLiteral("maxInkRatio")] = l.maxInkRatio;
        limits[QStringLiteral("minContrastRatio")] = l.minContrastRatio;
        limits[QStringLiteral("maxContrastRatio")] = l.maxContrastRatio;
        limits[QStringLiteral("minStrokeRatio")] = l.minStrokeRatio;
        limits[QStringLiteral("maxStrokeRatio")] = l.maxStrokeRatio;
        limits[QStringLiteral("minWidthRatio")] = l.minWidthRatio;
        limits[QStringLiteral("maxWidthRatio")] = l.maxWidthRatio;
        limits[QStringLiteral("minClassifierConfidence")] = l.minClassifierConfidence;
        out[QStringLiteral("recipeLimits")] = limits;
    }

    /*
     * THE SELF-TEST. Limits that have not been attacked are not limits.
     *
     * Every measured crop is replayed against the limits just computed (a
     * refusal is a FALSE FAIL -- these are the parts the operator called good),
     * and then damaged copies of the same measurements are pushed through (an
     * acceptance is a FALSE PASS). A single false PASS rejects the
     * calibration: a recipe that accepts a damaged part is worse than no check
     * at all, because it is believed.
     *
     * The damage is applied to the MEASUREMENTS rather than to pixels, which
     * is what makes it exact: a 40% ink loss is 40%, not "a blur that probably
     * loses about that much".
     */
    if (result.calibrated) {
        int falseFail = 0, judged = 0, falsePass = 0, injected = 0;
        const verify::Limits &l = result.limits;
        const auto withinLimits = [&l](double ink, double contrast,
                                       double stroke, double width) {
            if (l.minInkRatio > 0 && ink < l.minInkRatio) return false;
            if (l.maxInkRatio > 0 && ink > l.maxInkRatio) return false;
            if (l.minContrastRatio > 0 && contrast < l.minContrastRatio) return false;
            if (l.maxContrastRatio > 0 && contrast > l.maxContrastRatio) return false;
            if (l.minStrokeRatio > 0 && stroke < l.minStrokeRatio) return false;
            if (l.maxStrokeRatio > 0 && stroke > l.maxStrokeRatio) return false;
            if (l.minWidthRatio > 0 && width < l.minWidthRatio) return false;
            if (l.maxWidthRatio > 0 && width > l.maxWidthRatio) return false;
            return true;
        };

        QJsonArray leaks;
        for (const fontlib::Glyph &g : store.glyphs()) {
            if (!g.measured) continue;
            ++judged;
            if (!withinLimits(g.inkRatio, g.contrastRatio, g.strokeRatio,
                              g.widthRatio))
                ++falseFail;

            /*
             * The defects this project's own validation set contains, as
             * measurement changes: a faded character, a character erased, a
             * double punch (more ink and a wider stroke), and a touching pair
             * read as one box (nearly double width).
             */
            struct Injection { const char *name; double ink, contrast,
                               stroke, width; };
            const Injection injections[] = {
                { "faded",        0.45, 0.45, 0.80, 1.00 },
                { "erased",       0.02, 0.05, 0.10, 1.00 },
                { "double punch", 1.70, 1.00, 1.60, 1.15 },
                { "touching pair",1.90, 1.00, 1.00, 1.90 },
                { "smeared",      1.50, 0.70, 1.40, 1.20 },
            };
            for (const Injection &inj : injections) {
                ++injected;
                if (withinLimits(g.inkRatio * inj.ink,
                                 g.contrastRatio * inj.contrast,
                                 g.strokeRatio * inj.stroke,
                                 g.widthRatio * inj.width)) {
                    ++falsePass;
                    if (leaks.size() < 8) {
                        QJsonObject leak;
                        leak[QStringLiteral("character")] =
                            QString::fromStdString(g.label);
                        leak[QStringLiteral("defect")] =
                            QString::fromLatin1(inj.name);
                        leaks.append(leak);
                    }
                }
            }
        }

        QJsonObject test;
        test[QStringLiteral("judged")] = judged;
        test[QStringLiteral("falseFail")] = falseFail;
        test[QStringLiteral("injected")] = injected;
        test[QStringLiteral("falsePass")] = falsePass;
        test[QStringLiteral("leaks")] = leaks;
        out[QStringLiteral("selfTestDetail")] = test;

        QString line = QStringLiteral(
            "Self-test: %1 taught character(s) replayed, %2 refused by these "
            "limits (false FAIL); %3 damaged copies pushed through, %4 accepted "
            "(false PASS).")
            .arg(judged).arg(falseFail).arg(injected).arg(falsePass);
        if (falsePass > 0) {
            /*
             * Rejected, not flagged. These limits would let a damaged part
             * through, and a recipe that does that is worse than no check
             * because it is believed.
             */
            out[QStringLiteral("calibrated")] = false;
            out[QStringLiteral("rejected")] = true;
            line += QStringLiteral(
                " CALIBRATION REJECTED: limits that accept a damaged part are "
                "worse than no check at all. Teach more placements of good "
                "parts so the measured spread is narrower.");
        } else if (falseFail > 0) {
            line += QStringLiteral(
                " Those false FAILs are the policy's own floor: it accepts "
                "nothing worse than the worst part you taught, so a part at "
                "that edge is refused. More placements widen it honestly.");
        }
        out[QStringLiteral("selfTest")] = line;
    }

    return out;
}

} // namespace vizbot::app
