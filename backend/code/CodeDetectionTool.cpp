#include "CodeDetectionTool.h"

#include <algorithm>
#include <chrono>

#include <QDateTime>
#include <QDebug>

#include <opencv2/imgproc.hpp>

#include "OverlayLabel.h"
#include "../fixture/RectifiedPatch.h"
#include "CodeEngineFactory.h"

using std::chrono::duration;
using std::chrono::high_resolution_clock;

namespace {

// A decoded 2D symbology, for the per-category Code Number cap. Everything
// else counts as 1D -- the donor's own rule, kept so the two Code Number
// settings mean what the operator's manual says they mean.
bool isTwoDType(const QString &codeType)
{
    return codeType == QStringLiteral("QRCode")
        || codeType == QStringLiteral("DMCode")
        || codeType == QStringLiteral("PDF417")
        || codeType == QStringLiteral("AztecCode")
        || codeType == QStringLiteral("MaxiCode");
}

} // namespace

CodeDetectionTool::CodeDetectionTool()
{
}

QString CodeDetectionTool::lastError() const
{
    return m_lastError;
}

void CodeDetectionTool::setParams(const CodeDetectionParams &p)
{
    std::lock_guard<std::mutex> lock(m_paramsMutex);
    m_params = p;
}

bool CodeDetectionTool::deserializeParams(const QJsonObject &obj)
{
    setParams(CodeDetectionParams::fromJson(obj));
    return true;
}

QJsonObject CodeDetectionTool::serializeParams() const
{
    std::lock_guard<std::mutex> lock(m_paramsMutex);
    return m_params.toJson();
}

/*
 * Re-initialises only when the engine selection changed, so calling this every
 * frame costs nothing, and a failed load is not retried for five seconds --
 * without that, a missing backend turns every frame into a fresh failed load
 * and the line slows to a crawl for a reason nothing reports.
 */
bool CodeDetectionTool::initialize()
{
    QString engineType;
    {
        std::lock_guard<std::mutex> lock(m_paramsMutex);
        engineType = m_params.engineType;
    }
    if (engineType.isEmpty()) engineType = QStringLiteral("zbar_dmtx");

    if (m_initialized && m_engine && m_loadedEngineType == engineType)
        return true;

    const qint64 now = QDateTime::currentMSecsSinceEpoch();
    if (engineType == m_failedKey && now - m_failedAtMs < 5000)
        return false;

    auto engine = CodeEngineFactory::create(engineType);
    if (!engine) {
        m_lastError = QStringLiteral("no such code engine: %1").arg(engineType);
        m_failedKey = engineType;
        m_failedAtMs = now;
        m_initialized = false;
        return false;
    }
    if (!engine->initialize()) {
        m_lastError = QStringLiteral("code engine '%1' failed to load").arg(engineType);
        m_failedKey = engineType;
        m_failedAtMs = now;
        m_initialized = false;
        return false;
    }

    m_engine = std::move(engine);
    m_loadedEngineType = engineType;
    m_lastError.clear();
    m_failedKey.clear();
    m_initialized = true;
    qDebug() << "[CodeDetectionTool] engine ready:" << m_engine->engineName();
    return true;
}

void CodeDetectionTool::sortRegions(std::vector<CodeRegionResult> &regions, int sortType)
{
    const auto by = [&regions](auto key) {
        std::stable_sort(regions.begin(), regions.end(), key);
    };
    switch (sortType) {
    case 0: by([](const auto &a, const auto &b) { return a.codeArea.centerX < b.codeArea.centerX; }); break;
    case 1: by([](const auto &a, const auto &b) { return a.codeArea.centerX > b.codeArea.centerX; }); break;
    case 2: by([](const auto &a, const auto &b) { return a.codeArea.centerY < b.codeArea.centerY; }); break;
    case 3: by([](const auto &a, const auto &b) { return a.codeArea.centerY > b.codeArea.centerY; }); break;
    case 4: by([](const auto &a, const auto &b) { return a.codeScore < b.codeScore; }); break;
    case 5: by([](const auto &a, const auto &b) { return a.codeScore > b.codeScore; }); break;
    case 6: by([](const auto &a, const auto &b) { return a.codeArea.angle < b.codeArea.angle; }); break;
    case 7: by([](const auto &a, const auto &b) { return a.codeArea.angle > b.codeArea.angle; }); break;
    case 8:
    default:
        by([](const auto &a, const auto &b) { return a.areaIndex < b.areaIndex; });
        break;
    }
}

bool CodeDetectionTool::judgeAll(const std::vector<CodeRegionResult> &survivingRegions,
                                 const CodeDetectionParams           &p,
                                 float                               &similarityOut) const
{
    similarityOut = 0.0f;

    switch (p.judgeMethod) {
    case CodeJudgeMethod::CODE_EXISTENCE: {
        const bool exists = !survivingRegions.empty();
        const bool pass = (exists == p.judgeParams.existenceIsOk);
        qDebug() << "[CodeDetectionTool] CODE_EXISTENCE exists=" << exists
                 << "existenceIsOk=" << p.judgeParams.existenceIsOk
                 << (pass ? "PASS" : "FAIL");
        return pass;
    }
    case CodeJudgeMethod::MIN_SCORE: {
        if (survivingRegions.empty()) return false;
        float minFound = survivingRegions.front().codeScore;
        for (const auto &r : survivingRegions)
            minFound = std::min(minFound, r.codeScore);
        similarityOut = minFound;
        const bool pass = (minFound >= p.judgeParams.minScore);
        qDebug() << "[CodeDetectionTool] MIN_SCORE minFound=" << minFound
                 << "threshold=" << p.judgeParams.minScore << (pass ? "PASS" : "FAIL");
        return pass;
    }
    case CodeJudgeMethod::JUDGE_BY_QUANTITY: {
        const int n = static_cast<int>(survivingRegions.size());
        const bool pass = (n >= p.judgeParams.quantityMin && n <= p.judgeParams.quantityMax);
        qDebug() << "[CodeDetectionTool] JUDGE_BY_QUANTITY n=" << n
                 << "[" << p.judgeParams.quantityMin << "," << p.judgeParams.quantityMax << "]"
                 << (pass ? "PASS" : "FAIL");
        return pass;
    }
    }
    return false;
}

void CodeDetectionTool::rollUp(CodeDetectionResult &result, const CodeDetectionParams &)
{
    result.codeQuantity = static_cast<int>(result.regions.size());
    if (result.overallStatus) result.setOK();
    else                      result.setNG();
}

CodeDetectionResult* CodeDetectionTool::run(const cv::Mat &image,
                                            const FixtureTransform &t,
                                            cv::Mat &overlay,
                                            const source_frame::Source *source)
{
    auto t0 = high_resolution_clock::now();
    auto *result = new CodeDetectionResult();

    if (!m_initialized || !m_engine) {
        result->setError(m_lastError.isEmpty()
                             ? QStringLiteral("CodeDetectionTool not initialized")
                             : m_lastError);
        return result;
    }
    if (image.empty()) {
        result->setError(QStringLiteral("Empty input image"));
        return result;
    }

    CodeDetectionParams p;
    {
        std::lock_guard<std::mutex> lock(m_paramsMutex);
        p = m_params;
    }
    p.ensureDefaultArea(image.cols, image.rows);

    std::vector<CodeRegionResult> surviving;
    std::vector<AreaReadout> readouts;

    for (size_t areaIdx = 0; areaIdx < p.detectionAreas.size(); ++areaIdx) {
        const RotatedROI &area = p.detectionAreas[areaIdx];

        // Where this taught area is NOW, and its pixels rectified upright.
        const cv::RotatedRect roiInFrame =
            FixtureLocator::transformRotatedRect(t, area.toRotatedRect());
        // Full resolution when the frame is a shrunken copy of a larger original.
        const cv::Mat &pixels = source ? source->full : image;
        const cv::RotatedRect roiRead = source ? source->toSource(roiInFrame) : roiInFrame;
        const RectifiedPatch patch = extractRectifiedPatchEx(pixels, roiRead);

        RotatedROI shifted = area;
        shifted.centerX = roiInFrame.center.x;
        shifted.centerY = roiInFrame.center.y;
        shifted.angle   = -roiInFrame.angle;   // back to CCW-positive

        AreaReadout readout;
        readout.area = shifted;

        if (!patch.valid()) {
            qWarning() << "[CodeDetectionTool] Area" << (areaIdx + 1)
                       << "unreadable:" << QString::fromStdString(patch.failReason);
            readout.unreadable = true;
            readouts.push_back(readout);
            continue;
        }

        cv::Mat crop = patch.image;
        cv::Mat processedCrop;
        if      (crop.channels() == 4) cv::cvtColor(crop, processedCrop, cv::COLOR_BGRA2BGR);
        else if (crop.channels() == 1) cv::cvtColor(crop, processedCrop, cv::COLOR_GRAY2BGR);
        else                           processedCrop = crop.clone();

        std::vector<CodeRegionResult> decoded = m_engine->decode(processedCrop, p);
        readout.decoded = static_cast<int>(decoded.size());

        // The Code Number caps count PER DETECTION AREA, as in the donor.
        int oneDKept = 0;
        int twoDKept = 0;

        for (CodeRegionResult &cr : decoded) {
            cr.areaIndex     = static_cast<int>(areaIdx);
            cr.detectionArea = shifted;

            /*
             * The code's box comes back in PATCH coordinates. Mapping it with
             * the same helper that produced the patch is what keeps a rotated
             * detection area's boxes on the code instead of beside it -- the
             * donor added the crop's top-left corner, which only holds while
             * the area is axis-aligned.
             */
            const cv::Point2f inRead = patch.mapToFrame(
                cv::Point2f(static_cast<float>(cr.codeArea.centerX),
                            static_cast<float>(cr.codeArea.centerY)));
            // ...and from the original back onto the frame the overlay draws on.
            const cv::Point2f inFrame = source ? source->toFrame(inRead) : inRead;
            cr.codeArea.centerX = inFrame.x;
            cr.codeArea.centerY = inFrame.y;
            if (source) {
                cr.codeArea.width  *= source->scaleX;
                cr.codeArea.height *= source->scaleY;
            }
            // Patch is the area rectified upright, so the frame angle is the
            // code's angle in the patch plus the area's own rotation.
            cr.codeArea.angle -= roiInFrame.angle;

            const bool twoD = isTwoDType(cr.codeType);
            if (twoD) {
                if (twoDKept >= p.twoDCodeNumber) { ++readout.capped; continue; }
                ++twoDKept;
            } else {
                if (oneDKept >= p.oneDCodeNumber) { ++readout.capped; continue; }
                ++oneDKept;
            }

            /*
             * Filter before the code is recorded, not after: a code the filter
             * rejects should look like it was never decoded, which is what the
             * donor's Filter Rule demo shows -- not "detected but flagged".
             */
            QString codeInfo = cr.codeInfo;
            cr.filterPass = m_codeFilter.passes(p.filterRule, codeInfo);
            if (!cr.filterPass) {
                // Named in the journal: "decoded X but the filter said no" is
                // the one outcome the overlay alone cannot explain.
                qDebug() << "[CodeDetectionTool] filter rejected" << cr.codeType
                         << cr.codeInfo;
                ++readout.filtered;
                continue;
            }

            result->regions.push_back(cr);
            surviving.push_back(cr);
            ++readout.kept;
        }
        readouts.push_back(readout);
    }

    m_lastReadouts = readouts;   // VisionInspectionWizard: see lastReadouts()
    sortRegions(result->regions, p.sortType);
    sortRegions(surviving, p.sortType);

    float similarity = 0.0f;
    const bool overallPass = judgeAll(surviving, p, similarity);
    result->overallStatus = overallPass;
    result->similarity    = similarity;
    for (auto &reg : result->regions)
        if (reg.filterPass) reg.judgePass = overallPass;

    rollUp(*result, p);

    if (p.drawOverlay && !overlay.empty())
        drawOverlayOnMat(overlay, *result, readouts);

    result->executionTimeMs =
        duration<double, std::milli>(high_resolution_clock::now() - t0).count();
    return result;
}

void CodeDetectionTool::drawOverlayOnMat(cv::Mat &overlay,
                                         const CodeDetectionResult &result,
                                         const std::vector<AreaReadout> &areas) const
{
    if (overlay.empty()) return;

    const cv::Scalar pass(0, 220, 0);
    const cv::Scalar fail(0, 0, 255);
    const double scale = std::max(0.4, overlay.cols / 1600.0 * 0.6);
    const int thickness = std::max(1, overlay.cols / 900);

    const auto label = [&](const std::string &text, const std::vector<cv::Point> &polygon,
                           const cv::Scalar &colour) {
        int baseline = 0;
        const cv::Size textSize = cv::getTextSize(
            text, cv::FONT_HERSHEY_SIMPLEX, scale, thickness, &baseline);
        const cv::Point origin = overlayLabelOrigin(
            polygon, textSize, baseline, overlay.size());
        // Darkened backing, so a label over a busy part stays readable.
        const cv::Rect backing(origin.x, origin.y - textSize.height - 2,
                               textSize.width + 6, textSize.height + baseline + 4);
        const cv::Rect clipped = backing & cv::Rect(0, 0, overlay.cols, overlay.rows);
        if (clipped.area() > 0)
            overlay(clipped) *= 0.35;
        cv::putText(overlay, text, origin, cv::FONT_HERSHEY_SIMPLEX,
                    scale, colour, thickness);
    };

    /*
     * EVERY area that was read, in the verdict's colour -- including the ones
     * that produced nothing. Those are exactly the areas an operator needs to
     * see: a box drawn somewhere other than where they expected is the answer
     * to "why did it not read", and the reason beside it separates "nothing
     * here" from "read, but the filter rejected it".
     */
    for (const AreaReadout &a : areas) {
        const cv::Scalar colour = result.overallStatus ? pass : fail;
        cv::Point2f corners[4];
        a.area.toRotatedRect().points(corners);
        std::vector<cv::Point> polygon;
        polygon.reserve(4);
        for (int i = 0; i < 4; ++i) {
            polygon.emplace_back(cvRound(corners[i].x), cvRound(corners[i].y));
            cv::line(overlay, corners[i], corners[(i + 1) % 4], colour, thickness);
        }
        if (a.kept > 0) continue;

        QString why;
        if (a.unreadable)
            why = QStringLiteral("Area is outside the image");
        else if (a.filtered > 0)
            why = QStringLiteral("%1 code(s) read, rejected by the filter").arg(a.filtered);
        else if (a.capped > 0)
            why = QStringLiteral("%1 code(s) over the code number").arg(a.capped);
        else
            why = QStringLiteral("No code found in this area");
        label(why.toStdString(), polygon, fail);
    }

    for (const CodeRegionResult &r : result.regions) {
        const cv::Scalar colour = r.judgePass ? pass : fail;

        cv::Point2f corners[4];
        r.codeArea.toRotatedRect().points(corners);
        std::vector<cv::Point> polygon;
        polygon.reserve(4);
        for (int i = 0; i < 4; ++i) {
            polygon.emplace_back(cvRound(corners[i].x), cvRound(corners[i].y));
            cv::line(overlay, corners[i], corners[(i + 1) % 4], colour, thickness);
        }

        label((r.codeType + QStringLiteral(": ") + r.codeInfo).toStdString(),
              polygon, colour);
    }
}
