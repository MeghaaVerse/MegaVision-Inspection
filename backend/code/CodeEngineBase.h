#ifndef CODE_ENGINE_BASE_H
#define CODE_ENGINE_BASE_H

/*  code_engine_base.h
 *  ─────────────────────────────────────────────────────────────────────────────
 *  Abstract 1D/2D code decoding interface. Mirrors ocr/ocr_engine_base.h's role
 *  for OcrTool — CodeDetectionTool talks only to this interface, never to zbar/
 *  libdmtx types directly, so the backend is swappable via CodeEngineFactory
 *  (code_engine_factory.h) exactly like OcrEngineFactory swaps OCR backends.
 *
 *  Contract:
 *    - decode() is called ONCE PER DETECTION-AREA CROP, not once per frame.
 *      CodeDetectionTool::execute() crops each RotatedROI out of the full
 *      frame (after fixture-shift, if enabled) and calls decode() on each
 *      crop independently — same per-ROI contract OcrEngineBase::recognize()
 *      already uses. This is a deliberate difference from the ported
 *      BarcodeDetector::detect(const cv::Mat& image), which historically
 *      scanned a whole frame; see zbar_dmtx_code_engine.h's class comment for
 *      how that gets adapted.
 *
 *    - The returned CodeRegionResult::detectionArea should be left default-
 *      constructed by the engine; CodeDetectionTool fills it in after the
 *      call (the engine only sees a cropped Mat, not which RotatedROI it came
 *      from) — same division of responsibility OcrTool uses for its regions.
 *
 *    - The engine must NOT apply CodeFilterRule or CodeJudgeMethod — those
 *      happen in CodeDetectionTool::execute() after decode() returns, via
 *      filter/code_filter.h, same layering OcrTool uses for CharFilter/Judge.
 *      The engine's only job is: given a crop and the type/polarity/timeout
 *      knobs in CodeDetectionParams, find and decode whatever codes are there.
 *
 *  Thread safety: same contract as OcrEngineBase — initialize() is called
 *  once from the setup thread; decode() may be called from a worker thread
 *  (ProjectTabWidget::runAsync() via QtConcurrent::run). Concrete engines
 *  must own their own scanner/decoder state per-instance (NOT as function-
 *  local `static`s — see zbar_dmtx_code_engine.h's notes on the thread-safety
 *  fix applied when porting BarcodeDetector/DataMatrixDetector).
 */

#include <QString>
#include <opencv2/core.hpp>
#include <vector>

#include "CodeDetectionResult.h"   // CodeRegionResult
#include "CodeDetectionParams.h"   // CodeDetectionParams

// ─────────────────────────────────────────────────────────────────────────────
// CodeEngineBase
// ─────────────────────────────────────────────────────────────────────────────
class CodeEngineBase
{
public:
    virtual ~CodeEngineBase() = default;

    // Load/configure whatever the concrete engine needs (e.g. zbar symbology
    // enable/disable, dmtx property defaults). Returns false if the engine
    // cannot operate.
    virtual bool initialize() = 0;
    bool isInitialized() const { return m_initialized; }

    // Decode all codes found in roiCrop that match the type/polarity settings
    // in params (params.oneDCodeTypes / twoDCodeTypes / oneDPolarity /
    // twoDPolarity / qrDistortionAllowed / downsamplingEnabled /
    // algorithmTimeoutMs). roiCrop is BGR or grayscale, CV_8U.
    //
    // Returns one CodeRegionResult per decoded symbol, with codeArea/codeType/
    // codeInfo/codeScore populated and detectionArea left default (see class
    // comment above). Returns an empty vector — not an error — when nothing
    // is found; engines should only leave results empty on genuine decode
    // failure, not throw for "no codes in this crop", since that's the normal
    // NG case CodeDetectionTool's judge step is meant to catch.
    virtual std::vector<CodeRegionResult> decode(const cv::Mat &roiCrop,
                                                  const CodeDetectionParams &params) = 0;

    // Optional display name (debug/logging only)
    virtual QString engineName() const { return QStringLiteral("code_engine_base"); }

protected:
    bool m_initialized = false;
};

#endif // CODE_ENGINE_BASE_H
