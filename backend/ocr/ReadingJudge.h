#ifndef VIZBOT_OCR_READING_JUDGE_H
#define VIZBOT_OCR_READING_JUDGE_H

/*  ReadingJudge — the three verdicts that judge the READING.
 *  ──────────────────────────────────────────────────────────────────────────
 *
 *  Character-by-character verification is the point of this feature, but it
 *  costs a taught font library and a calibration from thirty placements. These
 *  three ask a smaller question of the same reading and can answer it on the
 *  day the feature is added:
 *
 *    character count       is the number of characters within limits?
 *    reference string      does the reading equal one of the accepted strings?
 *    character score       is the recogniser's confidence high enough?
 *
 *  They are the same three the released OCR feature offers, with the same
 *  meanings, so a recipe moved across behaves as the operator expects. The
 *  reference match goes through the SAME matcher the released feature uses
 *  rather than a second implementation of "ignoring case and spaces".
 *
 *  WHAT THEY DO NOT DO
 *
 *  Each judges the text, not the marking. A double punch that still reads as
 *  the right character passes all three; so does a scratched character the
 *  recogniser is confident about, and so does a correct string stamped far too
 *  faintly. Only VerifyString looks at the ink. Each outcome therefore carries
 *  a `checked` line naming what was actually tested, so a PASS from here is
 *  never mistaken for a verified character.
 *
 *  Every path that cannot answer returns pass = false. A missing reference
 *  list, an empty reading, a score nobody set: none of them is a pass.
 */

#include <QString>
#include <QStringList>

#include <vector>

#include "ReferenceMatch.h"

namespace readingjudge {

struct Outcome
{
    bool    pass = false;
    QString reason;      /* a code, for the PLC and the log */
    QString detail;      /* one sentence for the operator */
    QString checked;     /* what this judge actually tested */
    QString matched;     /* the reference that matched, where one did */
    double  score = 0;   /* the number the judge compared */
};

/* Is the number of characters within the limits the recipe sets? */
inline Outcome byCount(const QString &reading, int minCount, int maxCount)
{
    Outcome o;
    o.checked = QStringLiteral(
        "the NUMBER of characters only; nothing about which characters they "
        "are or how well they are marked");
    const int n = reading.trimmed().length();
    o.score = n;

    if (minCount > maxCount) {
        o.reason = QStringLiteral("JUDGE_MISCONFIGURED");
        o.detail = QStringLiteral(
            "The minimum character count (%1) is above the maximum (%2), so no "
            "reading could ever pass. Correct the limits.")
            .arg(minCount).arg(maxCount);
        return o;
    }
    o.pass = n >= minCount && n <= maxCount;
    o.reason = o.pass ? QStringLiteral("COUNT_IN_RANGE")
                      : QStringLiteral("COUNT_OUT_OF_RANGE");
    o.detail = QStringLiteral("Read %1 character(s); the recipe allows %2 to %3.")
                   .arg(n).arg(minCount).arg(maxCount);
    return o;
}

/* Does the reading equal one of the accepted strings? */
inline Outcome byReference(const QString &reading, const QStringList &references)
{
    Outcome o;
    o.checked = QStringLiteral(
        "whether the TEXT equals an accepted string, ignoring case and "
        "spaces; nothing about how well the characters are marked");

    if (references.isEmpty()) {
        o.reason = QStringLiteral("NO_REFERENCE");
        o.detail = QStringLiteral(
            "No accepted string is set, so there is nothing to compare the "
            "reading against. Fill in Reference characters under Judge.");
        return o;
    }
    if (reading.trimmed().isEmpty()) {
        o.reason = QStringLiteral("NOTHING_READ");
        o.detail = QStringLiteral(
            "Nothing was read from the part, which is not a match for any "
            "accepted string.");
        return o;
    }

    QString matched;
    const int at = ocr_reference::matchIndex(
        references, reading, std::vector<QString>(), std::vector<float>(),
        &matched);
    o.pass = at >= 0;
    o.matched = matched;
    if (o.pass) {
        o.reason = QStringLiteral("REFERENCE_MATCHED");
        o.detail = QStringLiteral("Read \"%1\", which is accepted string %2 of %3.")
                       .arg(matched).arg(at + 1).arg(references.size());
    } else {
        o.reason = QStringLiteral("REFERENCE_MISMATCH");
        o.detail = QStringLiteral(
            "Read \"%1\", which is none of the %2 accepted string(s).")
            .arg(reading.trimmed()).arg(references.size());
    }
    return o;
}

/*
 * Is the recogniser confident enough?
 *
 * Confidence is the recogniser's opinion of its own reading, so this catches a
 * marking too damaged to read -- and nothing else. A confidently read WRONG
 * string passes, which is why this judge is the weakest of the three and why
 * its `checked` line says so.
 */
inline Outcome byScore(const QString &reading, double score, double minScore,
                       int unknownCharacters = 0)
{
    Outcome o;
    o.score = score;
    o.checked = QStringLiteral(
        "how confident the recogniser is in its own reading; NOT whether the "
        "reading is the right one");

    if (reading.trimmed().isEmpty()) {
        o.reason = QStringLiteral("NOTHING_READ");
        o.detail = QStringLiteral("Nothing was read from the part.");
        return o;
    }

    /*
     * A character the taught library cannot name.
     *
     * Refused whatever the average says, and before the threshold is even
     * looked at. This is the case this judge exists to catch on a part that
     * may carry any taught character: there is no expected string to compare
     * against, so "the library recognises every character here" IS the
     * inspection. One cell nothing taught resembles is a finding, and
     * averaging it away with its confident neighbours is how it would be lost.
     */
    if (unknownCharacters > 0) {
        o.reason = QStringLiteral("CLASSIFIER_UNKNOWN");
        o.detail = QStringLiteral(
            "Read \"%1\": %2 character(s) match nothing in the taught font "
            "library. Either the part carries a character that was never "
            "taught, or the marking is damaged enough that none of the taught "
            "examples resembles it.")
            .arg(reading.trimmed()).arg(unknownCharacters);
        return o;
    }
    if (score <= 0) {
        o.reason = QStringLiteral("NO_SCORE");
        o.detail = QStringLiteral(
            "The recogniser returned no confidence for this reading, so there "
            "is no number to judge.");
        return o;
    }
    o.pass = score >= minScore;
    o.reason = o.pass ? QStringLiteral("SCORE_MET")
                      : QStringLiteral("SCORE_BELOW_MINIMUM");
    o.detail = QStringLiteral("Read \"%1\" at confidence %2; the recipe needs %3.")
                   .arg(reading.trimmed())
                   .arg(score, 0, 'f', 3).arg(minScore, 0, 'f', 3);
    return o;
}

} // namespace readingjudge

#endif
