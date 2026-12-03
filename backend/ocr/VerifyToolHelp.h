#ifndef VIZBOT_OCR_VERIFY_TOOL_HELP_H
#define VIZBOT_OCR_VERIFY_TOOL_HELP_H

/*  VerifyToolHelp — the "i" button's text, in one place so it can be edited.
 *  ──────────────────────────────────────────────────────────────────────────
 *
 *  Plain language, in the order an operator actually does things. Separated
 *  from the plugin's XML because help text gets rewritten far more often than
 *  a parameter surface, and because it is the one part of this feature a
 *  non-programmer should be able to fix.
 *
 *  Served to the UI as text; the panel renders it.
 */

#include <QString>
#include <QStringList>

namespace verifyhelp {

/* The step-by-step. One entry per step, in order. */
inline QStringList steps()
{
    return {
        QStringLiteral(
            "1. Draw the region. Put the box around ONE row of text, close to "
            "the characters. A box much taller than the row lets a finer "
            "pattern inside it win, and the row is then read at the wrong size "
            "or not at all."),
        QStringLiteral(
            "2. Pick a detection mode. 'Detect text in the whole ROI' hunts for "
            "the text and costs about 1.5-2 seconds a frame; use it when the "
            "part moves. 'Bypass' hands your box straight to reading and costs "
            "about 11 milliseconds, but your box is then FIXED, so it only "
            "works when the part arrives in the same place every time - that is "
            "what a fixture is for. 'Fixture-bounded' takes the region from the "
            "located part, which is what makes a fixed box safe."),
        QStringLiteral(
            "3. Pick a reader. 'Pretrained line reader' reads the whole row with "
            "the shared model: fast, good at text in general, and it reads "
            "straight through damage. 'Character by character' cuts the row up "
            "first and checks each character against the ones YOU taught; it "
            "needs a font library and refuses without one. 'Hybrid' runs both "
            "and fails the part if they disagree - use it once you have a font."),
        QStringLiteral(
            "4. Open the Teach tab. Load a frame, confirm the region, and type "
            "the string you have read off the PART - not what the reader says, "
            "because that is the thing being checked. Press Cut into characters. "
            "You get numbered cells; correct any label that is wrong. Store "
            "stays disabled until the number of cells matches your string, "
            "because a crop with the wrong label teaches this recipe to accept "
            "the wrong character."),
        QStringLiteral(
            "5. Repeat for each placement. A placement means the part taken OUT "
            "of the fixture and put back. Another photograph of the same "
            "placement does not count and is refused. The page shows how many "
            "you have and what that implies: with 5 placements the limits alone "
            "would reject about 17% of good parts, with 30 about 3%. That is why "
            "30 is the minimum."),
        QStringLiteral(
            "6. Calibrate. This measures the limits from the placements you "
            "taught and runs a self-test: your taught frames are replayed, then "
            "damaged copies of them are pushed through the same path. If any "
            "damaged part would have PASSED, the calibration is rejected. Below "
            "30 placements you can still calibrate in EXPERIMENT mode, and every "
            "result is then labelled EXPERIMENT and is not a production verdict."),
        QStringLiteral(
            "7. Run the Evaluate tab on a folder. Pick the folder, the modes, and "
            "press Run. You get one row per image, and clicking a row shows the "
            "picture with every character boxed, the chosen row and why, the "
            "reason code and where the time went. Export the table as CSV."),
        QStringLiteral(
            "8. Read the result. An uncalibrated recipe always says EVALUATION, "
            "no verdict - that is not a near-pass, it means nothing was checked. "
            "A real verdict says OK or NG with a reason code and the position of "
            "the first character that failed."),
    };
}

/* What the colours on the overlay mean. */
inline QStringList colourLegend()
{
    return {
        QStringLiteral("GREEN box - this character passed every check available."),
        QStringLiteral("RED box - this character failed; the reason code is under it."),
        QStringLiteral("AMBER box - the right character, but not by a wide enough "
                       "margin to accept."),
        QStringLiteral("DASHED RED cell - nothing was found where this character "
                       "should be. This is a missing character, not a gap in the "
                       "data."),
        QStringLiteral("BLUE box - read but NOT verified: no expected string was "
                       "given, so nothing about it has been checked. Blue is never "
                       "a pass."),
        QStringLiteral("GREY outline - EVALUATION only. This recipe is not "
                       "calibrated, so no verdict was produced."),
        QStringLiteral("The number on top of each box is its score: the "
                       "classifier's confidence where the character path ran, "
                       "otherwise the line reader's."),
    };
}

/* Every reason code, with a one-line meaning and what to do. */
inline QList<QPair<QString, QString>> reasonCodes()
{
    return {
        { QStringLiteral("NO_TEXT"),
          QStringLiteral("Nothing that looks like marking was found. If the marking "
                         "is a SINGLE CHARACTER the detector will never find it at "
                         "any threshold - use Bypass with a box round it.") },
        { QStringLiteral("NO_INK"),
          QStringLiteral("Nothing is marked where a character should be.") },
        { QStringLiteral("LOW_CONTRAST"),
          QStringLiteral("The row is too faint to judge. This is lighting, not the "
                         "part.") },
        { QStringLiteral("GLARE"),
          QStringLiteral("A saturated highlight sits over the marking. A saturated "
                         "pixel carries no information at all.") },
        { QStringLiteral("ROI_TRUNCATED"),
          QStringLiteral("The row runs out of your region, so the reading may be a "
                         "fragment of the real string.") },
        { QStringLiteral("SKEW_EXCEEDED"),
          QStringLiteral("The row is further off-axis than the deskew range.") },
        { QStringLiteral("TEXT_TOO_SMALL"),
          QStringLiteral("Too few pixels per character to resolve. Optics, not the "
                         "part: a partial read of an unreadable row looks exactly "
                         "like missing characters on a good one.") },
        { QStringLiteral("AMBIGUOUS_ROW"),
          QStringLiteral("Two rows were too alike to choose between.") },
        { QStringLiteral("REGION_TOO_LARGE"),
          QStringLiteral("Your region is most of the picture. Draw it round the "
                         "text, not the part.") },
        { QStringLiteral("UNSUPPORTED_LAYOUT"),
          QStringLiteral("The marking is arranged in a way this path does not "
                         "handle. The message names the mode that does.") },
        { QStringLiteral("NO_REFERENCE"),
          QStringLiteral("No expected string was supplied, so there is nothing to "
                         "verify against.") },
        { QStringLiteral("AMBIGUOUS_REFERENCE"),
          QStringLiteral("Two of your accepted strings cannot be told apart by any "
                         "image - for example they differ only in spacing. Remove "
                         "one.") },
        { QStringLiteral("UNMAPPABLE_REFERENCE"),
          QStringLiteral("Your expected string contains a character the recogniser "
                         "has no class for, so it cannot be verified at all.") },
        { QStringLiteral("NOT_CALIBRATED"),
          QStringLiteral("This recipe has no measured limits, or too few "
                         "placements behind them. Teach and calibrate.") },
        { QStringLiteral("CHARACTER_MISSING"),
          QStringLiteral("An expected character is absent.") },
        { QStringLiteral("CHARACTER_UNREADABLE"),
          QStringLiteral("Something is there; the model cannot name it.") },
        { QStringLiteral("CHARACTER_MISMATCH"),
          QStringLiteral("A different character is there.") },
        { QStringLiteral("LOW_CONFIDENCE"),
          QStringLiteral("The expected character wins, but not by enough. "
                         "'Probably right' is not something a part can ship on.") },
        { QStringLiteral("GLYPH_DEGRADED"),
          QStringLiteral("The pixels are outside the taught range - too faint, or "
                         "too much ink. A double punch raises ink and stroke width "
                         "without anything being faint.") },
        { QStringLiteral("EXTRA_CHARACTER"),
          QStringLiteral("A character was read with no counterpart in the expected "
                         "string. The right number plus something else is not the "
                         "part that was specified.") },
        { QStringLiteral("ALIGNMENT_REFUSED"),
          QStringLiteral("The expected string could not be aligned to the reading "
                         "at all.") },
        { QStringLiteral("CLASSIFIER_UNKNOWN"),
          QStringLiteral("Nothing you taught for that character looks like this. "
                         "The classifier declined rather than naming the nearest "
                         "class.") },
        { QStringLiteral("SEGMENTATION_DISAGREEMENT"),
          QStringLiteral("The line reader and the character path disagree about "
                         "what is on the part. Two methods that disagree are not "
                         "evidence that the right thing is there.") },
        { QStringLiteral("FORMAT_VIOLATION"),
          QStringLiteral("The reading does not have the shape your template "
                         "describes. It is reported, never corrected - correcting "
                         "would supply the character being checked for.") },
        { QStringLiteral("TIMEOUT"),
          QStringLiteral("A stage ran past its hard cap. Not a quality judgement: "
                         "the inspection could not finish in the time allowed.") },
    };
}

} // namespace verifyhelp

#endif // VIZBOT_OCR_VERIFY_TOOL_HELP_H
