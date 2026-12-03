#ifndef CODE_JUDGE_MODEL_H
#define CODE_JUDGE_MODEL_H

/*  code_judge_model.h
 *  ─────────────────────────────────────────────────────────────────────────────
 *  CodeJudgeMethod + CodeJudgeParams — the three OK/NG verdict modes from the
 *  Hikrobot "Code Recognition Module" doc's Judge Method section.
 *
 *  Deliberately a SEPARATE type from models/judge_method_model.h's JudgeMethod
 *  (OCR's CHAR_QUANTITY/CHAR_SCORE/REFERENCE_CHAR) — the two tools' judge
 *  semantics don't line up field-for-field (OCR judges character counts/scores
 *  of recognised text; Code judges code existence/score/quantity of decoded
 *  symbols), so sharing one enum would force meaningless fields onto one side
 *  or the other. Same pattern, different concrete model — mirrors how
 *  OcrToolParams and CodeDetectionParams are siblings, not a shared base.
 *
 *  A. CODE_EXISTENCE   — pass if (code found) == existenceIsOk
 *                         ("Existence Is OK" vs "Not Existence Is OK" toggle
 *                         in the doc)
 *  B. MIN_SCORE         — pass if every surviving code's score >= minScore
 *                         (doc's demo uses a 0-100 scale, not 0-1 — kept
 *                         that way here to match the UI's spin box directly)
 *  C. JUDGE_BY_QUANTITY — pass if decoded-code count is within
 *                         [quantityMin, quantityMax] (doc's "Quantity Range"
 *                         slider, default range shown in the doc is 1-10 of
 *                         a possible 1-400)
 *
 *  Note from the doc: "Similarity" in CodeDetectionResult is only meaningful
 *  when judgeMethod == MIN_SCORE — mirrored on CodeDetectionResult itself,
 *  not here.
 */

#include <QString>
#include <QJsonObject>

// ─────────────────────────────────────────────────────────────────────────────
enum class CodeJudgeMethod {
    CODE_EXISTENCE    = 0,
    MIN_SCORE         = 1,
    JUDGE_BY_QUANTITY = 2
};

inline QString codeJudgeMethodToString(CodeJudgeMethod m)
{
    switch (m) {
    case CodeJudgeMethod::CODE_EXISTENCE:    return QStringLiteral("CODE_EXISTENCE");
    case CodeJudgeMethod::MIN_SCORE:         return QStringLiteral("MIN_SCORE");
    case CodeJudgeMethod::JUDGE_BY_QUANTITY: return QStringLiteral("JUDGE_BY_QUANTITY");
    }
    return QStringLiteral("CODE_EXISTENCE");
}

inline CodeJudgeMethod codeJudgeMethodFromString(const QString &s)
{
    if (s == QStringLiteral("MIN_SCORE"))         return CodeJudgeMethod::MIN_SCORE;
    if (s == QStringLiteral("JUDGE_BY_QUANTITY"))  return CodeJudgeMethod::JUDGE_BY_QUANTITY;
    return CodeJudgeMethod::CODE_EXISTENCE;
}

// ─────────────────────────────────────────────────────────────────────────────
// CodeJudgeParams — holds all three modes' params; only the active mode's
// fields are used at runtime (same "hold everything, use what's relevant"
// pattern as OCR's JudgeParams in judge_method_model.h).
// ─────────────────────────────────────────────────────────────────────────────
struct CodeJudgeParams
{
    // ── A: CODE_EXISTENCE ────────────────────────────────────────────────────
    // true  = "Existence Is OK"     -> pass when >=1 code found
    // false = "Not Existence Is OK" -> pass when 0 codes found
    bool existenceIsOk = true;

    // ── B: MIN_SCORE ─────────────────────────────────────────────────────────
    // 0-100 scale, matches the doc's "Min. Score" spin box (default shown: 50)
    float minScore = 50.0f;

    // ── C: JUDGE_BY_QUANTITY ─────────────────────────────────────────────────
    // doc's "Quantity Range" slider; absolute bounds are 1-400, default
    // window shown in the doc's screenshots is 1-10
    int quantityMin = 1;
    int quantityMax = 10;

    // ── Serialization ─────────────────────────────────────────────────────────
    QJsonObject toJson() const
    {
        QJsonObject o;
        o[QStringLiteral("existenceIsOk")] = existenceIsOk;
        o[QStringLiteral("minScore")]      = static_cast<double>(minScore);
        o[QStringLiteral("quantityMin")]   = quantityMin;
        o[QStringLiteral("quantityMax")]   = quantityMax;
        return o;
    }

    static CodeJudgeParams fromJson(const QJsonObject &o)
    {
        CodeJudgeParams p;
        p.existenceIsOk = o.value(QStringLiteral("existenceIsOk")).toBool(true);
        p.minScore      = static_cast<float>(
                              o.value(QStringLiteral("minScore")).toDouble(50.0));
        p.quantityMin   = o.value(QStringLiteral("quantityMin")).toInt(1);
        p.quantityMax   = o.value(QStringLiteral("quantityMax")).toInt(10);
        return p;
    }
};

#endif // CODE_JUDGE_MODEL_H
