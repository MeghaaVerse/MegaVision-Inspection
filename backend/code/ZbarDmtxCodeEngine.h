#ifndef ZBAR_DMTX_CODE_ENGINE_H
#define ZBAR_DMTX_CODE_ENGINE_H

/*  zbar_dmtx_code_engine.h
 *  ─────────────────────────────────────────────────────────────────────────────
 *  ZbarDmtxCodeEngine — CodeEngineBase adapter over the ported BarcodeDetector
 *  (zbar + cv::QRCodeDetector) and DataMatrixDetector (libdmtx).
 *
 *  Responsibilities (everything CodeEngineBase's contract asks for, that the
 *  ported classes don't already do):
 *    1. Own ONE BarcodeDetector instance per CodeDetectionTool (constructed
 *       here, not static/shared — see barcode_detector.h adaptation 2).
 *    2. Translate CodeDetectionParams -> BarcodeDetector setter calls before
 *       every decode() (enabled 1D types, QR/DataMatrix on-off, polarity,
 *       downsampling, timeout) — adaptation 3.
 *    3. Convert BarcodeResult/DataMatrixResult's `polygon` into
 *       CodeRegionResult::codeArea via cv::minAreaRect() so the angle the
 *       Hikrobot doc's Results section expects is populated — adaptation 4.
 *    4. Post-filter CombinedDetectionResult::barcodes by codeType against
 *       params.oneDCodeTypes/twoDCodeTypes, since BarcodeDetector's own
 *       symbology enable/disable is coarse (zbar-level), and QR/DataMatrix
 *       toggles are engine-level flags, not a full type-string filter.
 *
 *  This class does NOT apply CodeFilterRule or CodeJudgeMethod — that's
 *  CodeDetectionTool::execute()'s job, same layering as OcrTool/CharFilter.
 *
 *  ── UPDATE: Aztec Code / MaxiCode support ────────────────────────────────
 *  Also owns a ZXingSupplementalEngine (see zxing_supplemental_engine.h) and
 *  merges its results into decode()'s output when "AztecCode"/"MaxiCode"
 *  are present in params.twoDCodeTypes. Kept as a clearly separate member
 *  and a clearly separate merge step rather than folding it into
 *  BarcodeDetector — those two formats have nothing to do with zbar/libdmtx
 *  at all (confirmed: zbar's symbol enum has no Aztec/MaxiCode entries),
 *  they're a completely different library with a completely different
 *  decode call.
 */

#include <memory>

#include "BarcodeDetector.h"
#include "CodeEngineBase.h"
#include "ZXingSupplementalEngine.h"

class ZbarDmtxCodeEngine : public CodeEngineBase
{
public:
    ZbarDmtxCodeEngine();
    ~ZbarDmtxCodeEngine() override = default;

    bool initialize() override;
    std::vector<CodeRegionResult> decode(const cv::Mat &roiCrop,
                                          const CodeDetectionParams &params) override;

    QString engineName() const override { return QStringLiteral("zbar_dmtx"); }

private:
    // One instance per engine (per CodeDetectionTool, per project) —
    // NOT shared/static. See barcode_detector.h banner, adaptation 2.
    BarcodeDetector m_detector;

    // Aztec/MaxiCode only — see class banner above and
    // zxing_supplemental_engine.h for why this is a separate engine
    // rather than an extension of BarcodeDetector.
    ZXingSupplementalEngine m_zxingSupplemental;

    void applyParamsToDetector(const CodeDetectionParams &params);

    // Converts one BarcodeResult/DataMatrixResult-shaped entry (already
    // normalized to BarcodeResult by BarcodeDetector::detect(), which folds
    // DataMatrix hits into the same vector) into a CodeRegionResult.
    static CodeRegionResult toCodeRegionResult(const BarcodeResult &r);

    // True if r.type matches something in oneDTypes/twoDTypes (post-filter,
    // adaptation 3 point 4 above). Empty type lists match nothing (matches
    // CodeDetectionParams' "must explicitly opt in" convention).
    static bool typeIsRequested(const std::string &zbarTypeName,
                                 const QStringList &oneDTypes,
                                 const QStringList &twoDTypes);
};

#endif // ZBAR_DMTX_CODE_ENGINE_H
