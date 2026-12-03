#include "ZbarDmtxCodeEngine.h"

#include <QDebug>

// ─────────────────────────────────────────────────────────────────────────────
namespace {

// Normalizes zbar's symbol->get_type_name() strings (and our own "Data
// Matrix" / "QR-Code" literals) to the canonical names used by
// CodeDetectionParams::oneDCodeTypes / twoDCodeTypes (models/
// code_detection_params.h) — "Code39","Code128","Code93","Codabar","EAN8",
// "EAN13","UPCA","UPCE","ITF25","QRCode","DMCode".
//
// NOTE: exact zbar get_type_name() strings can vary slightly by zbar build/
// version (observed variants include "CODE-128" vs "Code-128", "I2/5" for
// ITF). This mapping covers the strings zbar 0.23.x (the apt-installed
// version, see architecture doc §3.6) returns. If a type isn't matching in
// your environment, add a debug print of the raw r.type string here and
// extend the map — this is the one spot in the whole integration most worth
// double-checking against your actual zbar build.
QString normalizeCodeType(const std::string &raw)
{
    QString t = QString::fromStdString(raw).toUpper();
    t.remove('-'); t.remove(' '); t.remove('/');

    if (t == QStringLiteral("CODE39"))   return QStringLiteral("Code39");
    if (t == QStringLiteral("CODE128"))  return QStringLiteral("Code128");
    if (t == QStringLiteral("CODE93"))   return QStringLiteral("Code93");
    if (t == QStringLiteral("CODABAR"))  return QStringLiteral("Codabar");
    if (t == QStringLiteral("EAN8"))     return QStringLiteral("EAN8");
    if (t == QStringLiteral("EAN13"))    return QStringLiteral("EAN13");
    if (t == QStringLiteral("UPCA"))     return QStringLiteral("UPCA");
    if (t == QStringLiteral("UPCE"))     return QStringLiteral("UPCE");
    if (t == QStringLiteral("I25"))      return QStringLiteral("ITF25");
    if (t == QStringLiteral("QRCODE"))   return QStringLiteral("QRCode");
    if (t == QStringLiteral("DATAMATRIX")) return QStringLiteral("DMCode");
    if (t == QStringLiteral("PDF417"))   return QStringLiteral("PDF417");

    // ZXing-C++ supplemental engine format names (Aztec/MaxiCode — zbar and
    // libdmtx have no support for either, confirmed against zbar.h's symbol
    // enum) — same normalized-uppercase-no-punctuation matching as above.
    if (t == QStringLiteral("AZTEC"))    return QStringLiteral("AztecCode");
    if (t == QStringLiteral("MAXICODE")) return QStringLiteral("MaxiCode");

    // Unrecognized (DataBar/etc — enabled in the detector for
    // completeness but not in the doc's checklist) — return as-is so it's
    // at least visible in results/logs rather than silently dropped.
    return QString::fromStdString(raw);
}

} // namespace

// ─────────────────────────────────────────────────────────────────────────────
ZbarDmtxCodeEngine::ZbarDmtxCodeEngine()
{
}

bool ZbarDmtxCodeEngine::initialize()
{
    m_initialized = m_detector.initialize();
    if (!m_initialized)
        qWarning() << "[ZbarDmtxCodeEngine] BarcodeDetector::initialize() failed";

    // Not fatal if this fails/isn't linked — Aztec/MaxiCode support is
    // simply unavailable in that case, everything else keeps working.
    // Guarded by WITH_ZXING_SUPPORT (see ocr_tool.pro's WITH_ZXING toggle)
    // so this doesn't even attempt to call into ZXingSupplementalEngine
    // when it wasn't compiled in — the member field always exists, but its
    // decode()/initialize() bodies only get linked when WITH_ZXING=1.
#ifdef WITH_ZXING_SUPPORT
    if (!m_zxingSupplemental.initialize())
        qWarning() << "[ZbarDmtxCodeEngine] ZXingSupplementalEngine::initialize() failed "
                      "— Aztec Code/MaxiCode will not be detected";
#endif

    return m_initialized;
}

// ─────────────────────────────────────────────────────────────────────────────
void ZbarDmtxCodeEngine::applyParamsToDetector(const CodeDetectionParams &params)
{
    // 1D symbologies — empty list enables everything (BarcodeDetector's
    // own convention, matches original pre-port behavior)
    std::vector<std::string> oneD;
    for (const QString &s : params.oneDCodeTypes)
        oneD.push_back(s.toStdString());
    m_detector.setEnabledOneDTypes(oneD);

    // QR / DataMatrix — separate on/off flags since they're handled by
    // different underlying libraries (cv::QRCodeDetector fallback + zbar's
    // own QR decode vs. libdmtx)
    bool qrEnabled = params.twoDCodeTypes.contains(QStringLiteral("QRCode"));
    bool dmEnabled = params.twoDCodeTypes.contains(QStringLiteral("DMCode"));
    bool pdf417Enabled = params.twoDCodeTypes.contains(QStringLiteral("PDF417"));
    m_detector.setQREnabled(qrEnabled);
    m_detector.setDataMatrixEnabled(dmEnabled);
    m_detector.setPDF417Enabled(pdf417Enabled);

    // Polarity — doc has separate 1D/2D polarity settings; BarcodeDetector
    // only has one polarity knob (it applies to the shared binary/inverted
    // preprocessing passes, not per-symbology). Using oneDPolarity as the
    // driving value is the closer match for typical use — most detection
    // areas contain either 1D or 2D codes, not a deliberate mix of opposite
    // polarities in one crop. If you need fully independent polarity
    // handling per 1D/2D, that's a CodeEngineBase contract change — flagging
    // rather than guessing at added complexity here.
    switch (params.oneDPolarity) {
        case CodePolarity::BLACK_ON_WHITE: m_detector.setPolarity(BarcodePolarity::BLACK_ON_WHITE); break;
        case CodePolarity::WHITE_ON_BLACK: m_detector.setPolarity(BarcodePolarity::WHITE_ON_BLACK); break;
        case CodePolarity::ANY:            m_detector.setPolarity(BarcodePolarity::ANY);            break;
    }

    m_detector.setDownsamplingEnabled(params.downsamplingEnabled);
    m_detector.setTimeoutMs(params.algorithmTimeoutMs);

    // BUGFIX: the multi-phase scan previously stopped after finding just 2
    // codes total (barcode_detector.cpp) / 5 DataMatrix codes (datamatrix_
    // detector.cpp), both hardcoded, regardless of Code Number. A busy
    // multi-code detection area would silently miss everything past that
    // hardcoded cutoff because later enhancement phases got skipped
    // entirely once the cutoff was reached — not because those codes were
    // undecodable, but because the scan never even attempted them.
    //
    // BarcodeDetector's cap covers 1D + QR together (QR shares zbar's scan
    // pipeline, see setQREnabled() above), so it gets the sum of both
    // category caps — generous on purpose, since CodeDetectionTool::execute()
    // is what enforces the exact per-category oneDCodeNumber/twoDCodeNumber
    // truncation afterward; this cap only needs to be "high enough to not
    // give up early," not exact.
    m_detector.setMaxTotalCodes(params.oneDCodeNumber + params.twoDCodeNumber);
    m_detector.dataMatrixDetector().setMaxCodes(params.twoDCodeNumber);
}

// ─────────────────────────────────────────────────────────────────────────────
std::vector<CodeRegionResult> ZbarDmtxCodeEngine::decode(const cv::Mat &roiCrop,
                                                           const CodeDetectionParams &params)
{
    std::vector<CodeRegionResult> out;
    if (!m_initialized || roiCrop.empty())
        return out;

    applyParamsToDetector(params);

    CombinedDetectionResult combined = m_detector.detect(roiCrop);

    for (const BarcodeResult &r : combined.barcodes) {
        if (!typeIsRequested(r.type, params.oneDCodeTypes, params.twoDCodeTypes))
            continue;
        out.push_back(toCodeRegionResult(r));
    }

    // Aztec Code / MaxiCode — zbar/libdmtx have no support for either (see
    // this class's header banner), so these two route through the
    // supplemental ZXing-C++ engine instead, scoped to ONLY these formats.
    bool aztecEnabled    = params.twoDCodeTypes.contains(QStringLiteral("AztecCode"));
    bool maxicodeEnabled = params.twoDCodeTypes.contains(QStringLiteral("MaxiCode"));
    bool pdf417Enabled   = params.twoDCodeTypes.contains(QStringLiteral("PDF417"));
#ifdef WITH_ZXING_SUPPORT
    if (aztecEnabled || maxicodeEnabled || pdf417Enabled) {
        std::vector<CodeRegionResult> zxingResults = m_zxingSupplemental.decode(
            roiCrop, aztecEnabled, maxicodeEnabled, pdf417Enabled, params.algorithmTimeoutMs);
        out.insert(out.end(), zxingResults.begin(), zxingResults.end());
    }
#else
    if (aztecEnabled || maxicodeEnabled) {
        qWarning() << "[ZbarDmtxCodeEngine] Aztec Code/MaxiCode requested but this build "
                      "was compiled without WITH_ZXING_SUPPORT — see ocr_tool.pro's WITH_ZXING "
                      "toggle. Neither will be detected until ZXing-C++ is installed and the "
                      "project is rebuilt with 'qmake WITH_ZXING=1'.";
    }
#endif

    return out;
}

// ─────────────────────────────────────────────────────────────────────────────
CodeRegionResult ZbarDmtxCodeEngine::toCodeRegionResult(const BarcodeResult &r)
{
    CodeRegionResult cr;
    cr.codeType = normalizeCodeType(r.type);
    cr.codeInfo = QString::fromStdString(r.data);
    // BarcodeResult::confidence is 1.0/0.0 (zbar/dmtx don't expose a
    // continuous decode confidence) — scaled to the doc's 0-100 "Min Score"
    // convention (models/code_judge_model.h) so it's directly comparable
    // to CodeJudgeParams::minScore without a unit mismatch.
    cr.codeScore = static_cast<float>(r.confidence) * 100.0f;

    // ADAPTATION 4: cv::minAreaRect over the polygon gives us the angle the
    // original boundingRect()-only result never captured.
    if (r.polygon.size() >= 3) {
        cv::RotatedRect rr = cv::minAreaRect(r.polygon);
        cr.codeArea.centerX = rr.center.x;
        cr.codeArea.centerY = rr.center.y;
        cr.codeArea.width   = rr.size.width;
        cr.codeArea.height  = rr.size.height;
        // Sign flip: cv::RotatedRect angle is CW-positive, RotatedROI is
        // CCW-positive — see roi_model.h's toRotatedRect() for the same
        // convention applied in the other direction.
        cr.codeArea.angle   = -rr.angle;
    } else {
        // Fewer than 3 polygon points (shouldn't normally happen, but stay
        // defensive) — fall back to the axis-aligned boundingBox, angle 0.
        cr.codeArea.centerX = r.boundingBox.x + r.boundingBox.width  / 2.0;
        cr.codeArea.centerY = r.boundingBox.y + r.boundingBox.height / 2.0;
        cr.codeArea.width   = r.boundingBox.width;
        cr.codeArea.height  = r.boundingBox.height;
        cr.codeArea.angle   = 0.0;
    }

    // detectionArea is intentionally left default here — CodeDetectionTool
    // fills it in after decode() returns, once it knows which RotatedROI
    // this crop came from (see code_engine_base.h's class comment).
    return cr;
}

// ─────────────────────────────────────────────────────────────────────────────
bool ZbarDmtxCodeEngine::typeIsRequested(const std::string &zbarTypeName,
                                          const QStringList &oneDTypes,
                                          const QStringList &twoDTypes)
{
    QString normalized = normalizeCodeType(zbarTypeName);
    return oneDTypes.contains(normalized) || twoDTypes.contains(normalized);
}
