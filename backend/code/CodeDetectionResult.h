#ifndef VIZBOT_VISION_CODE_DETECTION_RESULT_H
#define VIZBOT_VISION_CODE_DETECTION_RESULT_H

/*  code_detection_result.h
 *  ─────────────────────────────────────────────────────────────────────────────
 *  CodeDetectionResult — full output for one CodeDetectionTool::execute() call.
 *  Mirrors OcrToolResult's shape (models/ocr_tool_result.h) field-for-field
 *  where the concepts line up, per the Hikrobot doc's "Results" section:
 *
 *    module status, module status string   → inherited from CodeResultBase
 *    detection area center/size/angle       → CodeRegionResult::detectionArea
 *    code status, code info., code score,
 *      code type, code number               → CodeRegionResult (status/codeInfo/
 *                                              codeScore/codeType), codeQuantity
 *    code area center/size/angle            → CodeRegionResult::codeArea
 *    similarity                             → similarity (MIN_SCORE judge mode only,
 *                                              same "only valid in one mode" caveat
 *                                              the doc calls out and OcrToolResult
 *                                              already mirrors for its own similarity)
 */

#include <QString>
#include <QStringList>
#include <QJsonObject>
#include <QJsonArray>
#include <vector>

#include <QList>

#include "../ocr/RotatedRoi.h"

// ----------------------------------------------------------------------------
// PORT NOTE -- what replaced the donor's base class and fixture types.
//
// Identical decision to the OCR port (see OcrToolResult.h): ToolResultBase
// belongs to the donor's own ToolBase/ToolRegistry framework, and VizBot's
// plugin ABI is the sv_func_map signature, so only the fields the algorithm
// sets are inlined here. FixtureMatchResult is gone because the fixture is a
// separate feature that publishes its transform once per frame.
// ----------------------------------------------------------------------------
enum class CodeStatus {
    OK,         // ran + passed judge
    NG,         // ran + failed judge
    SKIPPED,    // not executed
    ERROR       // internal error (engine not loaded, empty image, ...)
};

class CodeResultBase
{
public:
    virtual ~CodeResultBase() = default;

    QString    toolType;
    CodeStatus moduleStatus = CodeStatus::SKIPPED;
    QString    moduleStatusString;
    double     executionTimeMs = 0.0;

    void setOK() { moduleStatus = CodeStatus::OK; moduleStatusString = QStringLiteral("OK"); }
    void setNG() { moduleStatus = CodeStatus::NG; moduleStatusString = QStringLiteral("NG"); }
    void setError(const QString &why)
    {
        moduleStatus = CodeStatus::ERROR;
        moduleStatusString = why;
    }
    bool isOK() const { return moduleStatus == CodeStatus::OK; }
};


// ─────────────────────────────────────────────────────────────────────────────
// CodeRegionResult — result for one decoded code within one detection area
// ─────────────────────────────────────────────────────────────────────────────
struct CodeRegionResult
{
    int areaIndex = -1;         // index of the user-drawn ROI in detectionAreas
    RotatedROI detectionArea;   // which user-drawn ROI this code was found in
    RotatedROI codeArea;        // center/size/angle of the code itself
                                 // (via cv::minAreaRect over the decoder's
                                 // corner-point polygon — see code_detection/
                                 // zbar_dmtx_code_engine.cpp)

    QString codeType;           // "QRCode","Code128","EAN13","DataMatrix", etc.
    QString codeInfo;           // decoded payload string
    float   codeScore = 0.0f;   // 0-100 scale, matches CodeJudgeParams::minScore

    bool    filterPass = true;  // false if CodeFilterRule rejected this code
    bool    judgePass  = false; // per-code judge outcome (rolled up into
                                 // CodeDetectionResult::overallStatus)

    QJsonObject toJson() const
    {
        QJsonObject o;
        o[QStringLiteral("areaIndex")]     = areaIndex;
        o[QStringLiteral("detectionArea")] = detectionArea.toJson();
        o[QStringLiteral("codeArea")]      = codeArea.toJson();
        o[QStringLiteral("codeType")]      = codeType;
        o[QStringLiteral("codeInfo")]      = codeInfo;
        o[QStringLiteral("codeScore")]     = static_cast<double>(codeScore);
        o[QStringLiteral("filterPass")]    = filterPass;
        o[QStringLiteral("judgePass")]     = judgePass;
        return o;
    }
};

// ─────────────────────────────────────────────────────────────────────────────
// CodeDetectionResult
// ─────────────────────────────────────────────────────────────────────────────
class CodeDetectionResult : public CodeResultBase
{
public:
    CodeDetectionResult() { toolType = QStringLiteral("code_detection_tool"); }

    cv::Mat displayImage;   // image the decode actually ran on (post fixture-shift)

    // ── Per-code detail — one entry per decoded (and filter-surviving) code ───
    std::vector<CodeRegionResult> regions;

    // ── Rolled-up outputs ───────────────────────────────────────────────────
    int  codeQuantity  = 0;      // regions.size(), kept as an explicit field to
                                  // match the doc's "code number" output name
                                  // and to survive JSON round-trip without
                                  // recomputation
    bool overallStatus = false;  // true = judge passed

    // similarity — populated only when judgeMethod == CodeJudgeMethod::MIN_SCORE,
    // same caveat the Hikrobot doc calls out ("Similarity is valid only when
    // Min Score is selected")
    float similarity = 0.0f;

    // ── Convenience: comma-joined payloads from all surviving regions ─────────
    QString allCodesText() const
    {
        QStringList parts;
        for (const auto &r : regions)
            parts << r.codeInfo;
        return parts.join(QStringLiteral(", "));
    }


    // ── Serialization (extends base toJson) ───────────────────────────────────
    QJsonObject toJson() const
    {
        QJsonObject o;
        o[QStringLiteral("toolType")]           = toolType;
        o[QStringLiteral("moduleStatusString")] = moduleStatusString;
        o[QStringLiteral("executionTimeMs")]    = executionTimeMs;

        QJsonArray reg;
        for (const auto &r : regions)
            reg.append(r.toJson());
        o[QStringLiteral("regions")]        = reg;

        o[QStringLiteral("codeQuantity")]   = codeQuantity;
        o[QStringLiteral("overallStatus")]  = overallStatus;
        o[QStringLiteral("similarity")]     = static_cast<double>(similarity);
        o[QStringLiteral("allCodesText")]   = allCodesText();

        return o;
    }

    // ── Generic results-table rendering (kept for a VizBot results view) ─────
    QStringList detailColumns() const
    {
        return { QStringLiteral("Detection Area"), QStringLiteral("Type"),
                 QStringLiteral("Info"),            QStringLiteral("Score"),
                 QStringLiteral("Judge") };
    }

    QList<QStringList> detailRows() const
    {
        QList<QStringList> rows;
        for (int i = 0; i < static_cast<int>(regions.size()); ++i) {
            const auto &r = regions[static_cast<size_t>(i)];
            rows.append({
                QStringLiteral("Area %1").arg(i + 1),
                r.codeType,
                r.codeInfo,
                QString::number(static_cast<double>(r.codeScore), 'f', 1),
                r.judgePass ? QStringLiteral("OK") : QStringLiteral("NG")
            });
        }
        return rows;
    }

    QString summaryText() const
    {
        if (regions.empty())
            return QStringLiteral("No codes");
        if (regions.size() == 1)
            return regions.front().codeInfo;
        return QStringLiteral("%1 codes").arg(codeQuantity);
    }

    float summaryScore() const
    {
        // NOTE: codeScore is stored on a 0-100 scale (matches the doc's Min
        // Score UI and CodeJudgeParams::minScore) but the summary-score
        // summaryScore()'s contract (see core/tool_result_base.h) is a 0-1
        // fraction, same as OcrToolResult::summaryScore()'s stringConfidence
        // — ResultsPanel::showSummary() multiplies by 100 once, uniformly,
        // regardless of which tool produced the result. Normalize here so
        // that contract holds for both result types.
        if (regions.empty())
            return -1.0f;
        float sum = 0.0f;
        for (const auto &r : regions)
            sum += r.codeScore;
        return (sum / static_cast<float>(regions.size())) / 100.0f;
    }
};

#endif // VIZBOT_VISION_CODE_DETECTION_RESULT_H
