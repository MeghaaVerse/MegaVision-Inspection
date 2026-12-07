#ifndef VIZBOT_OCR_VERIFY_TOOL_RESULT_H
#define VIZBOT_OCR_VERIFY_TOOL_RESULT_H

/*  VerifyToolResult — what the OCR Tool feature produces, per character.
 *  ──────────────────────────────────────────────────────────────────────────
 *
 *  A verdict with no evidence behind it is not something an operator can act
 *  on, and a PLC told only PASS/FAIL cannot log which character went wrong. So
 *  everything that decided the outcome travels out: per character the expected
 *  label, whether it passed, which source objected, the alignment numbers, the
 *  four pixel ratios, the classifier's opinion, and where it is on the frame.
 *
 *  `experiment` is not decoration. A result from a recipe calibrated below the
 *  minimum number of presentations is labelled, so a bench number cannot be
 *  quoted as a capability.
 */

#include <QJsonArray>
#include <QJsonObject>
#include <QString>

#include <opencv2/core.hpp>

#include <vector>

struct VerifyCharacter
{
    QString label;              /* what was expected here */
    bool    ok = false;
    QString reason, source;
    double  posterior = 0, margin = 0;
    QString competitor;
    double  inkRatio = 0, contrastRatio = 0, strokeRatio = 0, widthRatio = 0;
    /*
     * What the recogniser actually READ here, as opposed to `label`, which is
     * what the recipe expected. On a mismatch these differ, and the difference
     * is the single most useful thing on the overlay: "expected 8, read B"
     * tells an operator what to look at, where "8" alone does not.
     *
     * Empty when there is no safe mapping -- see where it is filled. An empty
     * one is shown as nothing rather than guessed at.
     */
    QString recognised;
    double  recognisedScore = 0;
    QString recognisedRunnerUp;

    QString classifierLabel, classifierRunnerUp;
    double  classifierConfidence = 0, classifierMargin = 0;
    bool    classifierThinlyTaught = false;
    /* Empty when nothing was found where this character belongs -- which is a
     * finding, not a gap in the data. */
    cv::Rect box;

    QJsonObject toJson() const
    {
        QJsonObject o;
        o[QStringLiteral("label")] = label;
        o[QStringLiteral("ok")] = ok;
        o[QStringLiteral("reason")] = reason;
        o[QStringLiteral("source")] = source;
        o[QStringLiteral("posterior")] = posterior;
        o[QStringLiteral("margin")] = margin;
        if (!competitor.isEmpty()) o[QStringLiteral("competitor")] = competitor;
        if (!recognised.isEmpty()) {
            o[QStringLiteral("recognised")] = recognised;
            o[QStringLiteral("recognisedScore")] = recognisedScore;
            if (!recognisedRunnerUp.isEmpty())
                o[QStringLiteral("recognisedRunnerUp")] = recognisedRunnerUp;
        }
        o[QStringLiteral("inkRatio")] = inkRatio;
        o[QStringLiteral("contrastRatio")] = contrastRatio;
        o[QStringLiteral("strokeRatio")] = strokeRatio;
        o[QStringLiteral("widthRatio")] = widthRatio;
        if (!classifierLabel.isEmpty()) {
            o[QStringLiteral("classifierLabel")] = classifierLabel;
            o[QStringLiteral("classifierRunnerUp")] = classifierRunnerUp;
            o[QStringLiteral("classifierConfidence")] = classifierConfidence;
            o[QStringLiteral("classifierMargin")] = classifierMargin;
            o[QStringLiteral("classifierThinlyTaught")] = classifierThinlyTaught;
        }
        QJsonArray b;
        b.append(box.x); b.append(box.y); b.append(box.width); b.append(box.height);
        o[QStringLiteral("box")] = b;
        return o;
    }
};

struct VerifyToolResult
{
    bool    ran = false;
    /*
     * A real verdict was produced. False means EVALUATION: the evidence is
     * here and nothing was concluded, which is what an uncalibrated recipe
     * must report.
     */
    bool    haveVerdict = false;
    bool    pass = false;
    /* Calibrated below the minimum presentations: the shape of a verdict, and
     * explicitly not one. */
    bool    experiment = false;

    QString reason, detail;
    int     failedAt = -1;

    QString reading;            /* what the line reader read */
    QString characterReading;   /* what the character path spelled */
    QString matchedReference;
    QString chosenBecause;
    QString detectionMode, readerMode;

    /*
     * The confidence this result stands on, 0..1.
     *
     * In character-by-character mode it is the mean over the taught
     * classifier's cells -- its opinion of each character against the library
     * -- and an UNKNOWN cell counts as zero, because "nothing I was taught
     * looks like this" is the lowest confidence there is, not a missing
     * number. In line mode it is the line recogniser's own score.
     */
    double  meanScore = 0;
    /* How many characters that mean is over, so a single UNKNOWN in a long
     * string is visibly different from a whole row nobody could read. */
    int     scoredCharacters = 0;
    /* Cells the classifier refused outright. Any of these is a FAIL for the
     * score judge however high the rest scored. */
    int     unknownCharacters = 0;

    /*
     * The region no longer matches the one the characters were taught at.
     *
     * Carried separately from `detail` so it can be drawn ON the frame. It is
     * a setup fault, not a part fault, and an operator watching the overlay
     * should not have to go and read a log to find that out -- every part
     * will fail until it is fixed, and none of them is bad.
     */
    QString regionWarning;

    bool    readersCompared = false, readersAgree = true;
    QString readerDisagreement;
    bool    formatChecked = false, formatOk = true;
    QString formatDetail;

    std::vector<VerifyCharacter> characters;
    cv::Rect chosenRow;

    double  detectMs = 0, groupMs = 0, recogniseMs = 0, alignMs = 0,
            evidenceMs = 0, segmentMs = 0, classifyMs = 0, totalMs = 0;
    int     regions = 0;

    /* One line for the overlay and the log. Says EVALUATION rather than OK
     * where nothing was concluded, because a grey result read as a pass is the
     * failure mode this whole path exists to avoid. */
    /*
     * What was read, for the headline.
     *
     * The character path's spelling where it ran, otherwise the line reader's.
     * Quoted, so an empty reading is visibly empty rather than looking like a
     * missing field.
     */
    /*
     * The reading this result stands behind.
     *
     * The character path's spelling where it ran, the line reader's where it
     * did not -- the same choice the read pipeline itself makes. Anything that
     * judges or displays "what the part says" has to use this one accessor:
     * reading the line reader's field directly means an empty string in
     * character-by-character mode, where no line reader ran.
     */
    QString readingText() const
    {
        return (!characterReading.isEmpty() ? characterReading : reading).trimmed();
    }

    QString readingShown() const
    {
        return QStringLiteral("\"%1\"").arg(readingText());
    }

    QString summary() const
    {
        if (!ran) return QStringLiteral("OCR Tool: did not run");
        if (!haveVerdict)
            return QStringLiteral("EVALUATION, no verdict, read %1 — %2")
                .arg(readingShown(), detail.isEmpty() ? reason : detail);
        const QString head = pass ? QStringLiteral("OK") : QStringLiteral("NG");
        const QString at = failedAt >= 0
            ? QStringLiteral(" at character %1").arg(failedAt + 1) : QString();
        /*
         * The reading goes in the headline, not just the per-character boxes.
         * Overview shows this one line, and "NG CHARACTER_MISMATCH at 3" does
         * not say what the part actually carries -- which is the first thing
         * anybody asks when a part is rejected.
         */
        /*
         * The confidence belongs in the headline, not only on the character
         * boxes. Overview shows this one line, and on a part that may carry
         * any taught character "read N at 0.42" is the whole finding -- the
         * character AND how much the library actually agreed with it.
         */
        const QString conf = meanScore > 0
            ? QStringLiteral(" at %1").arg(meanScore, 0, 'f', 2) : QString();
        return QStringLiteral("%1%2 read %3%4 %5%6")
            .arg(experiment ? QStringLiteral("EXPERIMENT ") : QString(),
                 head, readingShown(), conf, reason, at);
    }

    /* VisionInspectionWizard: the short line drawn on the image -- what was
     * read and, when there is one, the verdict. The long summary() stays for
     * the log, Run Mode's table and the tooltip under the image. */
    QString headline() const
    {
        if (!ran) return QStringLiteral("OCR: did not run");
        if (!haveVerdict)
            return readingText().isEmpty() ? QStringLiteral("Nothing read")
                                           : QStringLiteral("Read ") + readingShown();
        QString s = (pass ? QStringLiteral("OK ") : QStringLiteral("NG ")) + readingShown();
        if (!pass && failedAt >= 0) s += QStringLiteral(" at character %1").arg(failedAt + 1);
        return s;
    }

    QJsonObject toJson() const
    {
        QJsonObject o;
        o[QStringLiteral("ran")] = ran;
        o[QStringLiteral("haveVerdict")] = haveVerdict;
        o[QStringLiteral("pass")] = pass;
        o[QStringLiteral("experiment")] = experiment;
        o[QStringLiteral("reason")] = reason;
        o[QStringLiteral("detail")] = detail;
        o[QStringLiteral("failedAt")] = failedAt;
        o[QStringLiteral("meanScore")] = meanScore;
        if (!regionWarning.isEmpty())
            o[QStringLiteral("regionWarning")] = regionWarning;
        o[QStringLiteral("scoredCharacters")] = scoredCharacters;
        o[QStringLiteral("unknownCharacters")] = unknownCharacters;
        o[QStringLiteral("reading")] = reading;
        o[QStringLiteral("characterReading")] = characterReading;
        o[QStringLiteral("matchedReference")] = matchedReference;
        o[QStringLiteral("chosenBecause")] = chosenBecause;
        o[QStringLiteral("detectionMode")] = detectionMode;
        o[QStringLiteral("readerMode")] = readerMode;
        o[QStringLiteral("regions")] = regions;
        if (readersCompared) {
            o[QStringLiteral("readersAgree")] = readersAgree;
            if (!readersAgree)
                o[QStringLiteral("readerDisagreement")] = readerDisagreement;
        }
        if (formatChecked) {
            o[QStringLiteral("formatOk")] = formatOk;
            if (!formatOk) o[QStringLiteral("formatDetail")] = formatDetail;
        }
        QJsonArray chars;
        for (const VerifyCharacter &c : characters) chars.append(c.toJson());
        o[QStringLiteral("characters")] = chars;
        QJsonObject t;
        t[QStringLiteral("detect")] = detectMs;
        t[QStringLiteral("group")] = groupMs;
        t[QStringLiteral("recognise")] = recogniseMs;
        t[QStringLiteral("align")] = alignMs;
        t[QStringLiteral("evidence")] = evidenceMs;
        t[QStringLiteral("segment")] = segmentMs;
        t[QStringLiteral("classify")] = classifyMs;
        t[QStringLiteral("total")] = totalMs;
        o[QStringLiteral("timingMs")] = t;
        o[QStringLiteral("summary")] = summary();
        return o;
    }
};

#endif // VIZBOT_OCR_VERIFY_TOOL_RESULT_H
