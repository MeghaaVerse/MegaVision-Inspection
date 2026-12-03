#include "ZXingSupplementalEngine.h"

#include <QDebug>
#include <opencv2/imgproc.hpp>

// See zxing_supplemental_engine.h's banner comment — API surface matches
// ZXing-C++'s documented 2.x ReadBarcode.h. If your build uses a different
// version and these headers/symbols don't match, this is the one place to
// adjust — CodeRegionResult conversion below is version-independent.
#include "ZXing/ReadBarcode.h"
#if __has_include("ZXing/Version.h")
#include "ZXing/Version.h"      // ZXing-C++ 3.x
#elif __has_include("ZXing/ZXVersion.h")
#include "ZXing/ZXVersion.h"    // ZXing-C++ 2.x
#endif
#include <vector>

// ─────────────────────────────────────────────────────────────────────────────
std::vector<CodeRegionResult> ZXingSupplementalEngine::decode(const cv::Mat &roiCrop,
                                                                bool aztecEnabled,
                                                                bool maxicodeEnabled,
                                                                bool pdf417Enabled,
                                                                int timeoutMs) const
{
    std::vector<CodeRegionResult> out;

    // Zero overhead when neither format is requested — the common case,
    // since Aztec/MaxiCode are opt-in extras most projects won't need.
    if (!aztecEnabled && !maxicodeEnabled && !pdf417Enabled)
        return out;

    if (roiCrop.empty())
        return out;

    // ZXing::ImageView wraps existing pixel data without copying — needs a
    // stable, contiguous BGR or grayscale buffer for the call's duration,
    // which roiCrop already is (CodeDetectionTool::execute() hands us a
    // cloned crop, not a view into the live frame).
    cv::Mat bgr;
    if (roiCrop.channels() == 1) {
        cv::cvtColor(roiCrop, bgr, cv::COLOR_GRAY2BGR);
    } else if (roiCrop.channels() == 4) {
        cv::cvtColor(roiCrop, bgr, cv::COLOR_BGRA2BGR);
    } else {
        bgr = roiCrop;
    }

    ZXing::ImageView image(bgr.data, bgr.cols, bgr.rows,
                            ZXing::ImageFormat::BGR,
                            static_cast<int>(bgr.step[0]));

    /*
     * VERSION ADAPTATION (the one this file's banner says to expect): on
     * ZXing-C++ 2.3 -- the packaged libzxing-dev -- BarcodeFormats is a Flags
     * type and has no vector constructor, so the formats are OR'd together.
     * Same set, same meaning; everything below is version-independent.
     */
#if defined(ZXING_VERSION_MAJOR) && ZXING_VERSION_MAJOR >= 3
    // ZXing-C++ 3.x: BarcodeFormats is an ordered list, built from a vector
    // (an empty list means "any format", like BarcodeFormat::None in 2.x).
    std::vector<ZXing::BarcodeFormat> formatList;
    if (aztecEnabled)    formatList.push_back(ZXing::BarcodeFormat::Aztec);
    if (maxicodeEnabled) formatList.push_back(ZXing::BarcodeFormat::MaxiCode);
    if (pdf417Enabled)   formatList.push_back(ZXing::BarcodeFormat::PDF417);
    ZXing::BarcodeFormats formats(std::move(formatList));
#else
    ZXing::BarcodeFormats formats = ZXing::BarcodeFormat::None;
    if (aztecEnabled)    formats = formats | ZXing::BarcodeFormat::Aztec;
    if (maxicodeEnabled) formats = formats | ZXing::BarcodeFormat::MaxiCode;
    if (pdf417Enabled)   formats = formats | ZXing::BarcodeFormat::PDF417;
#endif

    ZXing::ReaderOptions options;
    options.setFormats(formats);
    options.setTryHarder(true);
    options.setMaxNumberOfSymbols(20);   // generous — CodeDetectionTool's own
                                          // Code Number cap does the real
                                          // per-category truncation afterward

    // NOTE: no explicit timeout enforcement here, unlike barcode_detector.cpp's
    // std::chrono deadline checks — ZXing-C++'s ReaderOptions doesn't expose
    // a decode-time budget the same way across versions, and a single ROI
    // crop scan is normally fast enough that this hasn't been a practical
    // problem in the same way the multi-phase zbar scan needed one. If you
    // hit a pathological slow case, algorithmTimeoutMs (params.algorithmTimeoutMs,
    // passed in as timeoutMs) is available here to wire up if your
    // zxing-cpp version supports it.
    Q_UNUSED(timeoutMs);

    try {
        auto results = ZXing::ReadBarcodes(image, options);

        for (const auto &r : results) {
            if (!r.isValid())
                continue;

            CodeRegionResult cr;
            if (r.format() == ZXing::BarcodeFormat::Aztec) {
                cr.codeType = QStringLiteral("AztecCode");
            } else if (r.format() == ZXing::BarcodeFormat::MaxiCode) {
                cr.codeType = QStringLiteral("MaxiCode");
            } else if (r.format() == ZXing::BarcodeFormat::PDF417) {
                cr.codeType = QStringLiteral("PDF417");
            } else {
                cr.codeType = QStringLiteral("Unknown");
            }
            cr.codeInfo = QString::fromStdString(r.text());
            // ZXing doesn't expose a continuous decode confidence any more
            // than zbar/dmtx do — same 100.0 convention as
            // ZbarDmtxCodeEngine::toCodeRegionResult() for a successfully
            // decoded symbol, so Min Score judging behaves consistently
            // regardless of which underlying engine produced the result.
            cr.codeScore = 100.0f;

            // ZXing::Position gives 4 corner points (topLeft, topRight,
            // bottomRight, bottomLeft) — same minAreaRect + angle-sign-flip
            // treatment as ZbarDmtxCodeEngine::toCodeRegionResult() for
            // consistency between both engines' output.
            ZXing::Position pos = r.position();
            std::vector<cv::Point2f> pts = {
                cv::Point2f(static_cast<float>(pos.topLeft().x),     static_cast<float>(pos.topLeft().y)),
                cv::Point2f(static_cast<float>(pos.topRight().x),    static_cast<float>(pos.topRight().y)),
                cv::Point2f(static_cast<float>(pos.bottomRight().x), static_cast<float>(pos.bottomRight().y)),
                cv::Point2f(static_cast<float>(pos.bottomLeft().x),  static_cast<float>(pos.bottomLeft().y)),
            };
            cv::RotatedRect rr = cv::minAreaRect(pts);
            cr.codeArea.centerX = rr.center.x;
            cr.codeArea.centerY = rr.center.y;
            cr.codeArea.width   = rr.size.width;
            cr.codeArea.height  = rr.size.height;
            cr.codeArea.angle   = -rr.angle;   // CW->CCW, same convention as RotatedROI elsewhere

            // detectionArea/areaIndex intentionally left default — filled
            // in by CodeDetectionTool::execute() after decode() returns,
            // same contract every other engine follows (see
            // code_engine_base.h's class comment).
            out.push_back(cr);
        }
    } catch (const std::exception &e) {
        qWarning() << "[ZXingSupplementalEngine] ReadBarcodes threw:" << e.what();
    }

    return out;
}
