#ifndef VIZBOT_VISION_CODE_DETECTION_PARAMS_H
#define VIZBOT_VISION_CODE_DETECTION_PARAMS_H

/*  code_detection_params.h
 *  ─────────────────────────────────────────────────────────────────────────────
 *  CodeDetectionParams — every configurable setting for one Code Detection
 *  tool instance. The "recipe" saved to / loaded from JSON, same role
 *  OcrToolParams plays for OcrTool (see models/ocr_tool_params.h).
 *
 *  Field-by-field mapping from the Hikrobot "Code Recognition Module" doc:
 *
 *    Detection Area                                 -> detectionAreas
 *      (RotatedROI is shared with OCR -- see vision/RotatedRoi.h. The donor's
 *      Independent Fixture is NOT here: in VizBot the fixture is a separate
 *      feature whose transform this tool is handed, see CodeDetectionTool.h.)
 *
 *    Recognition Settings -> 1D Code Type            -> oneDCodeTypes
 *                             Code Number             -> oneDCodeNumber
 *                             Polarity                -> oneDPolarity
 *                             2D Code Type            -> twoDCodeTypes
 *                             Code Number             -> twoDCodeNumber
 *                             Polarity                -> twoDPolarity
 *                             QR Distortion           -> qrDistortionAllowed
 *                             Downsampling Mode       -> downsamplingEnabled
 *
 *    Judge Method                                     -> judgeMethod, judgeParams
 *                                                         (models/code_judge_model.h)
 *
 *    Result Display -> Sort Type                      -> sortType
 *
 *    Filter Rule                                       -> filterRule
 *                                                         (models/code_filter_model.h)
 *
 *    TimeOut Settings -> Algorithm Timeout (ms)        -> algorithmTimeoutMs
 *
 *  engineType selects the decoding backend via CodeEngineFactory
 *  (code_detection/code_engine_factory.h), mirroring how OcrToolParams::
 *  engineType selects an OcrEngineBase via OcrEngineFactory. Default
 *  "zbar_dmtx" wraps the ported BarcodeDetector (zbar) + DataMatrixDetector
 *  (libdmtx) — see code_detection/zbar_dmtx_code_engine.h.
 */

#include <QString>
#include <QStringList>
#include <QJsonObject>
#include <QJsonArray>
#include <vector>

#include "../ocr/RotatedRoi.h"
#include "CodeJudgeModel.h"
#include "CodeFilterModel.h"

// ─────────────────────────────────────────────────────────────────────────────
// CodePolarity — shared by both 1D and 2D settings (doc: "Black Code On White",
// "White Code On Black", "Any")
// ─────────────────────────────────────────────────────────────────────────────
enum class CodePolarity {
    BLACK_ON_WHITE = 0,
    WHITE_ON_BLACK = 1,
    ANY            = 2
};

inline QString codePolarityToString(CodePolarity p)
{
    switch (p) {
    case CodePolarity::WHITE_ON_BLACK: return QStringLiteral("WHITE_ON_BLACK");
    case CodePolarity::ANY:            return QStringLiteral("ANY");
    case CodePolarity::BLACK_ON_WHITE:
    default:                           return QStringLiteral("BLACK_ON_WHITE");
    }
}

inline CodePolarity codePolarityFromString(const QString &s)
{
    if (s == QStringLiteral("WHITE_ON_BLACK")) return CodePolarity::WHITE_ON_BLACK;
    if (s == QStringLiteral("ANY"))            return CodePolarity::ANY;
    return CodePolarity::BLACK_ON_WHITE;
}

// ─────────────────────────────────────────────────────────────────────────────
// CodeDetectionParams
// ─────────────────────────────────────────────────────────────────────────────
struct CodeDetectionParams
{
    // ── Detection areas. The fixture lives outside this tool (see banner) ────
    std::vector<RotatedROI> detectionAreas;

    // ── 1D settings ─────────────────────────────────────────────────────────
    // Values match zbar symbology names (BarcodeDetector::initialize() enables
    // one zbar::ZBAR_* config per entry present here): "Code39","Code128",
    // "Codabar","EAN8","EAN13","UPCA","UPCE","ITF25","Code93"
    //
    // Default is ALL supported types, not just Code39/Code128 — a fresh
    // project should decode whatever common 1D barcode the user points it
    // at, matching runner/ocr_tool_runner.cpp's buildDemoCodeParams(). The
    // Hikrobot doc's own screenshots show a similarly broad default
    // ("Code 39;Code 128;..." — truncated in the combobox, implying more
    // than two types). Narrowing to specific types is what the Recognition
    // Settings panel is for once a user knows exactly what they're scanning.
    QStringList  oneDCodeTypes = { QStringLiteral("Code39"),  QStringLiteral("Code128"),
                                    QStringLiteral("EAN13"),   QStringLiteral("EAN8"),
                                    QStringLiteral("UPCA"),    QStringLiteral("UPCE"),
                                    QStringLiteral("Codabar"), QStringLiteral("ITF25"),
                                    QStringLiteral("Code93") };
    int          oneDCodeNumber = 10;   // max codes to detect, doc default
    CodePolarity oneDPolarity   = CodePolarity::BLACK_ON_WHITE;

    // ── 2D settings ─────────────────────────────────────────────────────────
    // "QRCode","DMCode" -> zbar/libdmtx (existing, no new dependency).
    // "PDF417" -> zbar (ZBAR_PDF417, confirmed supported since zbar 0.6).
    // "AztecCode","MaxiCode" -> NOT supported by zbar or libdmtx at all
    // (confirmed against zbar.h's symbol enum — no Aztec/MaxiCode entries
    // exist). These two route through a supplemental ZXing-C++ engine
    // instead — see code_detection/zxing_supplemental_engine.h. Default
    // includes all five for the same reason the 1D default was broadened
    // earlier: a narrower default silently produces "detects nothing" for
    // any type not pre-checked, which cost real debugging time last round.
    QStringList  twoDCodeTypes = { QStringLiteral("QRCode"),  QStringLiteral("DMCode"),
                                    QStringLiteral("PDF417"),  QStringLiteral("AztecCode"),
                                    QStringLiteral("MaxiCode") };
    int          twoDCodeNumber = 5;    // doc default
    CodePolarity twoDPolarity   = CodePolarity::ANY;

    bool qrDistortionAllowed  = false;  // doc: "QR Distortion" -> Distortion / Non-Distortion
    bool downsamplingEnabled  = false;  // doc: "Downsampling Mode"

    // ── Judge ───────────────────────────────────────────────────────────────
    CodeJudgeMethod judgeMethod = CodeJudgeMethod::CODE_EXISTENCE;
    CodeJudgeParams judgeParams;

    // ── Result display — doc's Sort Type dropdown ──────────────────────────
    // 0=XAsc,1=XDesc,2=YAsc,3=YDesc,4=ScoreAsc,5=ScoreDesc,6=AngleAsc,7=AngleDesc,8=RoiAsc
    int sortType = 4;   // ScoreAsc — matches the doc's screenshots default

    // ── Filter rule ─────────────────────────────────────────────────────────
    CodeFilterRule filterRule;

    // ── Timeout ─────────────────────────────────────────────────────────────
    int algorithmTimeoutMs = 120000;   // REAL BUG FOUND: 5000ms default was silently blocking every phase past Phase 1 on a real, large multi-code image -- Phase 1 ALONE measured at 55-60+ seconds on real Pi hardware, so nothing after it (including the Session 41 grid-based Phase 3 fix) ever got a chance to run, confirmed directly via a user's own real hardware log showing zero Phase 2/3 console output. Raised with real headroom above that measured number, not guessed.

    // ── Engine selection — mirrors OcrToolParams::engineType ──────────────────
    QString engineType = QStringLiteral("zbar_dmtx");

    // ── Display ─────────────────────────────────────────────────────────────
    bool drawOverlay = true;   // draw code boxes + decoded text on the overlay Mat

    // ── Serialization ─────────────────────────────────────────────────────────
    QJsonObject toJson() const
    {
        QJsonObject o;

        o[QStringLiteral("detectionAreas")] = roiListToJson(detectionAreas);

        QJsonArray oneD;
        for (const auto &t : oneDCodeTypes) oneD.append(t);
        o[QStringLiteral("oneDCodeTypes")]  = oneD;
        o[QStringLiteral("oneDCodeNumber")] = oneDCodeNumber;
        o[QStringLiteral("oneDPolarity")]   = codePolarityToString(oneDPolarity);

        QJsonArray twoD;
        for (const auto &t : twoDCodeTypes) twoD.append(t);
        o[QStringLiteral("twoDCodeTypes")]  = twoD;
        o[QStringLiteral("twoDCodeNumber")] = twoDCodeNumber;
        o[QStringLiteral("twoDPolarity")]   = codePolarityToString(twoDPolarity);

        o[QStringLiteral("qrDistortionAllowed")] = qrDistortionAllowed;
        o[QStringLiteral("downsamplingEnabled")] = downsamplingEnabled;

        o[QStringLiteral("judgeMethod")] = codeJudgeMethodToString(judgeMethod);
        o[QStringLiteral("judgeParams")] = judgeParams.toJson();

        o[QStringLiteral("sortType")]    = sortType;
        o[QStringLiteral("filterRule")]  = filterRule.toJson();

        o[QStringLiteral("algorithmTimeoutMs")] = algorithmTimeoutMs;
        o[QStringLiteral("engineType")]         = engineType;
        o[QStringLiteral("drawOverlay")]        = drawOverlay;

        return o;
    }

    static CodeDetectionParams fromJson(const QJsonObject &o)
    {
        CodeDetectionParams p;

        p.detectionAreas = roiListFromJson(o.value(QStringLiteral("detectionAreas")).toArray());

        p.oneDCodeTypes.clear();
        for (const auto &v : o.value(QStringLiteral("oneDCodeTypes")).toArray())
            p.oneDCodeTypes << v.toString();
        p.oneDCodeNumber = o.value(QStringLiteral("oneDCodeNumber")).toInt(10);
        p.oneDPolarity   = codePolarityFromString(
                              o.value(QStringLiteral("oneDPolarity")).toString());

        p.twoDCodeTypes.clear();
        for (const auto &v : o.value(QStringLiteral("twoDCodeTypes")).toArray())
            p.twoDCodeTypes << v.toString();
        p.twoDCodeNumber = o.value(QStringLiteral("twoDCodeNumber")).toInt(5);
        p.twoDPolarity   = codePolarityFromString(
                              o.value(QStringLiteral("twoDPolarity")).toString());

        p.qrDistortionAllowed = o.value(QStringLiteral("qrDistortionAllowed")).toBool(false);
        p.downsamplingEnabled = o.value(QStringLiteral("downsamplingEnabled")).toBool(false);

        p.judgeMethod = codeJudgeMethodFromString(
                           o.value(QStringLiteral("judgeMethod")).toString());
        p.judgeParams = CodeJudgeParams::fromJson(
                           o.value(QStringLiteral("judgeParams")).toObject());

        p.sortType   = o.value(QStringLiteral("sortType")).toInt(4);
        p.filterRule = CodeFilterRule::fromJson(o.value(QStringLiteral("filterRule")).toObject());

        p.algorithmTimeoutMs = o.value(QStringLiteral("algorithmTimeoutMs")).toInt(120000);
        p.engineType         = o.value(QStringLiteral("engineType"))
                                  .toString(QStringLiteral("zbar_dmtx"));
        p.drawOverlay        = o.value(QStringLiteral("drawOverlay")).toBool(true);

        return p;
    }

    // ── Defaults / validation helpers — mirrors OcrToolParams::ensureDefaultArea ─
    void ensureDefaultArea(int imageW = 1280, int imageH = 960)
    {
        if (!detectionAreas.empty()) return;
        RotatedROI r;
        r.centerX = imageW / 2.0;
        r.centerY = imageH / 2.0;
        r.width   = 200.0;
        r.height  = 200.0;   // codes are typically ~square, unlike OCR's wide default
        r.angle   = 0.0;
        detectionAreas.push_back(r);
    }
};

#endif // VIZBOT_VISION_CODE_DETECTION_PARAMS_H
