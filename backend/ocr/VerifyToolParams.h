#ifndef VIZBOT_OCR_VERIFY_TOOL_PARAMS_H
#define VIZBOT_OCR_VERIFY_TOOL_PARAMS_H

/*  VerifyToolParams — the recipe for the OCR Tool feature.
 *  ──────────────────────────────────────────────────────────────────────────
 *
 *  Its OWN schema, deliberately separate from OcrToolParams.
 *
 *  Sharing one struct between the released reader and this would mean every
 *  verification field travelled in every existing recipe, every existing recipe
 *  got rewritten on its next save, and one renumbered index could change what a
 *  shipped part is judged against. Two features, two schemas, no shared
 *  numbering: the released feature cannot be affected by anything added here.
 *
 *  WHAT MAY CALL A RESULT A VERDICT
 *
 *  Not a build flag -- there isn't one. A result is a production verdict only
 *  when this recipe is calibrated from at least `minPresentations` independent
 *  presentations. Below that, EXPERIMENT mode still lets an engineer calibrate
 *  and see the whole path work, and every result it produces is labelled
 *  EXPERIMENT and the recipe is marked experimental. The label is not
 *  decoration: it is what stops a bench number being quoted as a capability.
 */

#include "VerifyString.h"
#include "RotatedRoi.h"

#include <QJsonArray>
#include <QJsonObject>
#include <QString>
#include <QStringList>

/* How the region to read is arrived at. Mirrors readpipe::Mode; an int in the
 * recipe so the stored file does not depend on a C++ type's layout. */
enum class VerifyDetectionMode { Detector = 0, Bypass = 1, FixtureBounded = 2 };

/* How the characters are read. Mirrors readpipe::Reader. */
enum class VerifyReaderMode { Line = 0, Char = 1, Hybrid = 2 };

/* What this feature is allowed to conclude. */
enum class VerifyJudge {
    VerifyString = 0,   /* character by character, the point of the feature */
    EvaluateOnly = 1,   /* read and measure, never conclude */

    /* ---- appended; never renumber, a saved recipe stores these by value ----
     *
     * Three judges that ask a question of the READING rather than of the ink.
     * They need no font library and no calibration, so a feature can give a
     * verdict the day it is added -- and they see correspondingly less. A
     * double punch that still reads correctly passes all three. Each result
     * says what it checked, so that limit travels with the verdict.
     */
    CharacterCount  = 2,   /* the number of characters is within limits */
    ReferenceString = 3,   /* the reading equals an accepted string */
    CharacterScore  = 4    /* the recogniser is confident enough */
};

/* Does this judge look at the pixels, or only at the text? */
inline bool judgeReadsInk(VerifyJudge j)
{
    return j == VerifyJudge::VerifyString;
}

struct VerifyToolParams
{
    // ── where to look ───────────────────────────────────────────────────────
    std::vector<RotatedROI> detectionAreas;
    bool    useFixture = false;

    VerifyDetectionMode detectionMode = VerifyDetectionMode::Detector;
    VerifyReaderMode    readerMode    = VerifyReaderMode::Line;
    VerifyJudge         judge         = VerifyJudge::VerifyString;

    /* For the three judges that read the text rather than the ink. Defaults
     * match the released OCR feature so a recipe carried across behaves the
     * same way. */
    int     minCount = 1;
    int     maxCount = 32;
    double  minScore = 0.70;

    // ── the engine ──────────────────────────────────────────────────────────
    QString engineType = QStringLiteral("openvino");
    /* 0 means "leave the engine's own default", which is 4. Exposed because the
     * choice changes cost and never the reading, so it is a measurement knob
     * rather than a tuning one. */
    int     threads = 0;

    // ── detector controls (detection mode 1 only) ───────────────────────────
    float   unclipRatio = 2.00f;
    float   detThresh   = 0.20f;
    float   boxThresh   = 0.30f;
    int     maxSideLen  = 640;

    // ── finding the row ─────────────────────────────────────────────────────
    /* 0 best match to the expected string, 1 sharpest, 2 tallest, 3 most ink,
     * 4 all rows. Only 0 cannot be fooled by a crisp row carrying wrong text. */
    int     rowPolicy = 0;
    int     topK = 3;
    double  minCharHeightPx = 10.0;     /* below this, TEXT_TOO_SMALL */
    double  maxFrameFraction = 0.25;    /* above this, REGION_TOO_LARGE */
    double  maxTotalMs = 15000.0;       /* a hard cap, not a budget */

    /* 0 auto, 1 dark marking on a light part, 2 light marking on a dark part.
     * Auto decides from the image, which is right far more often than not. */
    int     polarity = 0;

    /* A named bundle of settings. Anything other than "default" is shown
     * UNVALIDATED in the UI until there is validation data for it. */
    QString preset = QStringLiteral("default");

    // ── polar unwrap, for text around a rim ─────────────────────────────────
    bool    polarEnabled = false;
    bool    polarAutoCentre = true;
    double  polarInnerRadius = 100.0, polarOuterRadius = 300.0;
    bool    polarClockwise = true;

    // ── what the marking should say ─────────────────────────────────────────
    /* One per line, any-of. A row that satisfies two of them refuses
     * AMBIGUOUS_REFERENCE rather than choosing. */
    QStringList expectedStrings;
    /* Supplied at inspection time by a PLC or MES; overrides the list for that
     * part only, and is never written back into the recipe. */
    bool    acceptRuntimeString = false;
    /* The shape the reading must have. Violations are REPORTED, never
     * corrected: correcting toward a template would supply the very character
     * the part is being checked for. */
    QString formatMask;
    /* The characters this part can carry. Blank means anything the model has. */
    QString charset;
    /* Characters that must never be substituted for one another, as pairs
     * "0O,1I" -- an operator's statement about their own marking. */
    QString neverSubstitute;

    // ── the font library and its classifier ─────────────────────────────────
    QString fontLibraryDir;

    // ── calibration ─────────────────────────────────────────────────────────
    /*
     * Set by Teach, never by a widget. A widget can tighten a limit; only
     * Teach can say a recipe is calibrated, because the claim is about
     * evidence that a widget does not have.
     */
    bool    calibrated = false;
    /*
     * A hash over everything the limits were computed against: the references,
     * the charset, the mask, the ROI geometry, both modes, the detector
     * parameters and the font library's own content hash. When any of those
     * changes the binding stops matching and the recipe is NOT_CALIBRATED
     * again. A calibration cannot outlive the configuration it describes.
     */
    QString calibrationBinding;
    QString calibratedBy, calibratedAt;
    int     presentations = 0;
    int     minPresentations = 30;

    /*
     * EXPERIMENT mode. Lets calibration complete below the minimum so the path
     * can be exercised end to end, at the cost of every result being labelled
     * EXPERIMENT and the recipe being marked experimental. Production verdicts
     * still require the full minimum.
     */
    bool    experimentMode = false;

    verify::Limits limits;

    /* One entry per loosening or guard change, appended never rewritten:
     * "<ISO timestamp>|<user>|<what changed>". Tightening is free; loosening
     * is a decision somebody has to own. */
    QStringList limitAudit;
    int     recipeVersion = 0;

    // ── display ─────────────────────────────────────────────────────────────
    bool    drawOverlay = true;
    bool    showCharacterBoxes = true;
    /* Write the frame with its overlay when a part fails, so the failure can be
     * looked at later rather than described from memory. */
    bool    saveNgFrames = true;

    /*
     * May this configuration produce a production verdict at all?
     *
     * The one place that question is answered, so it cannot be answered
     * differently in two places. EvaluateOnly never can; an uncalibrated
     * recipe never can; EXPERIMENT mode produces a labelled result that is
     * explicitly not one.
     */
    bool mayProduceVerdict() const
    {
        switch (judge) {
        case VerifyJudge::EvaluateOnly:
            /* Asked to read and measure, never to conclude. */
            return false;

        case VerifyJudge::VerifyString:
            /* The ink is being judged, so the limits that say what good ink
             * looks like have to have been measured, and measured from enough
             * placements to stand behind. */
            if (!calibrated) return false;
            if (presentations < minPresentations) return false;
            return !experimentMode;

        case VerifyJudge::CharacterCount:
        case VerifyJudge::ReferenceString:
        case VerifyJudge::CharacterScore:
            /*
             * These judge the READING. There are no pixel limits involved, so
             * there is nothing for calibration to supply and no honest reason
             * to withhold the verdict -- the recipe's own count, reference
             * list or score threshold is the whole of what they need.
             *
             * Their own prerequisites (a reference list that is not empty, a
             * score that exists) are checked where the judge runs, and each
             * failure is a FAIL with a reason, never a silent pass.
             */
            return true;
        }
        return false;
    }

    /* Calibrated enough to show the whole path working, verdict or not. */
    bool mayShowVerdictShape() const
    {
        return judge == VerifyJudge::VerifyString && calibrated
            && (experimentMode || presentations >= minPresentations);
    }

    QJsonObject toJson() const
    {
        QJsonObject o;
        o[QStringLiteral("detectionMode")] = int(detectionMode);
        o[QStringLiteral("readerMode")]    = int(readerMode);
        o[QStringLiteral("judge")]         = int(judge);
        o[QStringLiteral("minCount")]      = minCount;
        o[QStringLiteral("maxCount")]      = maxCount;
        o[QStringLiteral("minScore")]      = minScore;
        o[QStringLiteral("engineType")]    = engineType;
        o[QStringLiteral("threads")]       = threads;
        o[QStringLiteral("unclipRatio")]   = double(unclipRatio);
        o[QStringLiteral("detThresh")]     = double(detThresh);
        o[QStringLiteral("boxThresh")]     = double(boxThresh);
        o[QStringLiteral("maxSideLen")]    = maxSideLen;
        o[QStringLiteral("rowPolicy")]     = rowPolicy;
        o[QStringLiteral("topK")]          = topK;
        o[QStringLiteral("minCharHeightPx")]  = minCharHeightPx;
        o[QStringLiteral("maxFrameFraction")] = maxFrameFraction;
        o[QStringLiteral("maxTotalMs")]    = maxTotalMs;
        o[QStringLiteral("polarity")]      = polarity;
        o[QStringLiteral("preset")]        = preset;
        o[QStringLiteral("polarEnabled")]  = polarEnabled;
        o[QStringLiteral("polarAutoCentre")] = polarAutoCentre;
        o[QStringLiteral("polarInnerRadius")] = polarInnerRadius;
        o[QStringLiteral("polarOuterRadius")] = polarOuterRadius;
        o[QStringLiteral("polarClockwise")] = polarClockwise;
        o[QStringLiteral("expectedStrings")] = QJsonArray::fromStringList(expectedStrings);
        o[QStringLiteral("acceptRuntimeString")] = acceptRuntimeString;
        o[QStringLiteral("formatMask")]    = formatMask;
        o[QStringLiteral("charset")]       = charset;
        o[QStringLiteral("neverSubstitute")] = neverSubstitute;
        o[QStringLiteral("fontLibraryDir")] = fontLibraryDir;
        o[QStringLiteral("calibrated")]    = calibrated;
        o[QStringLiteral("calibrationBinding")] = calibrationBinding;
        o[QStringLiteral("calibratedBy")]  = calibratedBy;
        o[QStringLiteral("calibratedAt")]  = calibratedAt;
        o[QStringLiteral("presentations")] = presentations;
        o[QStringLiteral("minPresentations")] = minPresentations;
        o[QStringLiteral("experimentMode")] = experimentMode;
        o[QStringLiteral("drawOverlay")]   = drawOverlay;
        o[QStringLiteral("showCharacterBoxes")] = showCharacterBoxes;
        o[QStringLiteral("saveNgFrames")]  = saveNgFrames;
        o[QStringLiteral("limitAudit")]    = QJsonArray::fromStringList(limitAudit);
        o[QStringLiteral("recipeVersion")] = recipeVersion;

        QJsonObject l;
        l[QStringLiteral("calibrated")]    = limits.calibrated;
        l[QStringLiteral("presentations")] = limits.presentations;
        l[QStringLiteral("minPosterior")]  = limits.minPosterior;
        l[QStringLiteral("minMargin")]     = limits.minMargin;
        l[QStringLiteral("minInkRatio")]   = limits.minInkRatio;
        l[QStringLiteral("minContrastRatio")] = limits.minContrastRatio;
        l[QStringLiteral("minStrokeRatio")]   = limits.minStrokeRatio;
        l[QStringLiteral("minWidthRatio")]    = limits.minWidthRatio;
        l[QStringLiteral("maxInkRatio")]      = limits.maxInkRatio;
        l[QStringLiteral("maxContrastRatio")] = limits.maxContrastRatio;
        l[QStringLiteral("maxStrokeRatio")]   = limits.maxStrokeRatio;
        l[QStringLiteral("maxWidthRatio")]    = limits.maxWidthRatio;
        /*
         * The class references, for characters inspected on their own. Without
         * these a lone character has nothing to be a ratio to, so leaving them
         * out of the recipe would disable its pixel evidence entirely.
         */
        if (!limits.labelReference.empty()) {
            QJsonObject refs;
            for (const auto &entry : limits.labelReference) {
                QJsonObject one;
                one[QStringLiteral("ink")]      = entry.second.ink;
                one[QStringLiteral("contrast")] = entry.second.contrast;
                one[QStringLiteral("stroke")]   = entry.second.stroke;
                one[QStringLiteral("width")]    = entry.second.width;
                refs[QString::fromStdString(entry.first)] = one;
            }
            l[QStringLiteral("labelReference")] = refs;
        }
        l[QStringLiteral("minExemplarCorr")]  = limits.minExemplarCorr;
        l[QStringLiteral("minClassifierConfidence")] = limits.minClassifierConfidence;
        l[QStringLiteral("minClassifierMargin")]     = limits.minClassifierMargin;
        l[QStringLiteral("minRowContrast")]   = limits.minRowContrast;
        l[QStringLiteral("maxGlareFrac")]     = limits.maxGlareFrac;
        l[QStringLiteral("refuseClassifierUnknown")] = limits.refuseClassifierUnknown;
        l[QStringLiteral("refuseThinlyTaught")]      = limits.refuseThinlyTaught;
        l[QStringLiteral("requireReaderAgreement")]  = limits.requireReaderAgreement;
        l[QStringLiteral("guardLowContrast")]  = limits.guardLowContrast;
        l[QStringLiteral("guardGlare")]        = limits.guardGlare;
        l[QStringLiteral("guardRoiTruncated")] = limits.guardRoiTruncated;
        l[QStringLiteral("guardTextTooSmall")] = limits.guardTextTooSmall;
        o[QStringLiteral("limits")] = l;
        return o;
    }

    static VerifyToolParams fromJson(const QJsonObject &o)
    {
        VerifyToolParams p;
        const auto mode = [](int v, int hi) { return v < 0 || v > hi ? 0 : v; };
        p.detectionMode = VerifyDetectionMode(
            mode(o.value(QStringLiteral("detectionMode")).toInt(0), 2));
        p.readerMode = VerifyReaderMode(
            mode(o.value(QStringLiteral("readerMode")).toInt(0), 2));
        /* 4 is the highest judge; an unknown value falls back to 0, which is
         * VerifyString -- the strictest, and one that refuses outright without
         * a calibration rather than passing anything. */
        p.judge = VerifyJudge(mode(o.value(QStringLiteral("judge")).toInt(0), 4));
        p.minCount = o.value(QStringLiteral("minCount")).toInt(1);
        p.maxCount = o.value(QStringLiteral("maxCount")).toInt(32);
        p.minScore = o.value(QStringLiteral("minScore")).toDouble(0.70);
        p.engineType = o.value(QStringLiteral("engineType"))
                           .toString(QStringLiteral("openvino"));
        p.threads = o.value(QStringLiteral("threads")).toInt(0);
        p.unclipRatio = float(o.value(QStringLiteral("unclipRatio")).toDouble(2.0));
        p.detThresh   = float(o.value(QStringLiteral("detThresh")).toDouble(0.20));
        p.boxThresh   = float(o.value(QStringLiteral("boxThresh")).toDouble(0.30));
        p.maxSideLen  = o.value(QStringLiteral("maxSideLen")).toInt(640);
        p.rowPolicy   = mode(o.value(QStringLiteral("rowPolicy")).toInt(0), 4);
        p.topK        = qMax(1, o.value(QStringLiteral("topK")).toInt(3));
        p.minCharHeightPx = o.value(QStringLiteral("minCharHeightPx")).toDouble(10.0);
        p.maxFrameFraction = o.value(QStringLiteral("maxFrameFraction")).toDouble(0.25);
        p.maxTotalMs  = o.value(QStringLiteral("maxTotalMs")).toDouble(15000.0);
        p.polarity    = mode(o.value(QStringLiteral("polarity")).toInt(0), 2);
        p.preset      = o.value(QStringLiteral("preset"))
                            .toString(QStringLiteral("default"));
        p.polarEnabled = o.value(QStringLiteral("polarEnabled")).toBool(false);
        p.polarAutoCentre = o.value(QStringLiteral("polarAutoCentre")).toBool(true);
        p.polarInnerRadius = o.value(QStringLiteral("polarInnerRadius")).toDouble(100.0);
        p.polarOuterRadius = o.value(QStringLiteral("polarOuterRadius")).toDouble(300.0);
        p.polarClockwise = o.value(QStringLiteral("polarClockwise")).toBool(true);
        for (const QJsonValue &v : o.value(QStringLiteral("expectedStrings")).toArray())
            p.expectedStrings << v.toString();
        p.acceptRuntimeString =
            o.value(QStringLiteral("acceptRuntimeString")).toBool(false);
        p.formatMask = o.value(QStringLiteral("formatMask")).toString();
        p.charset    = o.value(QStringLiteral("charset")).toString();
        p.neverSubstitute = o.value(QStringLiteral("neverSubstitute")).toString();
        p.fontLibraryDir = o.value(QStringLiteral("fontLibraryDir")).toString();
        p.calibrated = o.value(QStringLiteral("calibrated")).toBool(false);
        p.calibrationBinding = o.value(QStringLiteral("calibrationBinding")).toString();
        p.calibratedBy = o.value(QStringLiteral("calibratedBy")).toString();
        p.calibratedAt = o.value(QStringLiteral("calibratedAt")).toString();
        p.presentations = o.value(QStringLiteral("presentations")).toInt(0);
        p.minPresentations = o.value(QStringLiteral("minPresentations")).toInt(30);
        p.experimentMode = o.value(QStringLiteral("experimentMode")).toBool(false);
        p.drawOverlay = o.value(QStringLiteral("drawOverlay")).toBool(true);
        p.showCharacterBoxes =
            o.value(QStringLiteral("showCharacterBoxes")).toBool(true);
        p.saveNgFrames = o.value(QStringLiteral("saveNgFrames")).toBool(true);
        for (const QJsonValue &v : o.value(QStringLiteral("limitAudit")).toArray())
            p.limitAudit << v.toString();
        p.recipeVersion = o.value(QStringLiteral("recipeVersion")).toInt(0);

        const QJsonObject l = o.value(QStringLiteral("limits")).toObject();
        p.limits.calibrated = l.value(QStringLiteral("calibrated")).toBool(false);
        p.limits.presentations = l.value(QStringLiteral("presentations")).toInt(0);
        p.limits.minPresentations = p.minPresentations;
        p.limits.minPosterior = l.value(QStringLiteral("minPosterior")).toDouble(0.50);
        p.limits.minMargin = l.value(QStringLiteral("minMargin")).toDouble(0.10);
        p.limits.minInkRatio = l.value(QStringLiteral("minInkRatio")).toDouble(0.0);
        p.limits.minContrastRatio = l.value(QStringLiteral("minContrastRatio")).toDouble(0.0);
        p.limits.minStrokeRatio = l.value(QStringLiteral("minStrokeRatio")).toDouble(0.0);
        p.limits.minWidthRatio = l.value(QStringLiteral("minWidthRatio")).toDouble(0.0);
        const QJsonObject refs =
            l.value(QStringLiteral("labelReference")).toObject();
        for (auto it = refs.begin(); it != refs.end(); ++it) {
            const QJsonObject one = it.value().toObject();
            verify::Limits::LabelReference ref;
            ref.ink      = one.value(QStringLiteral("ink")).toDouble(0.0);
            ref.contrast = one.value(QStringLiteral("contrast")).toDouble(0.0);
            ref.stroke   = one.value(QStringLiteral("stroke")).toDouble(0.0);
            ref.width    = one.value(QStringLiteral("width")).toDouble(0.0);
            if (ref.usable())
                p.limits.labelReference[it.key().toStdString()] = ref;
        }
        p.limits.maxInkRatio = l.value(QStringLiteral("maxInkRatio")).toDouble(0.0);
        p.limits.maxContrastRatio = l.value(QStringLiteral("maxContrastRatio")).toDouble(0.0);
        p.limits.maxStrokeRatio = l.value(QStringLiteral("maxStrokeRatio")).toDouble(0.0);
        p.limits.maxWidthRatio = l.value(QStringLiteral("maxWidthRatio")).toDouble(0.0);
        p.limits.minExemplarCorr = l.value(QStringLiteral("minExemplarCorr")).toDouble(0.0);
        p.limits.minClassifierConfidence =
            l.value(QStringLiteral("minClassifierConfidence")).toDouble(0.0);
        p.limits.minClassifierMargin =
            l.value(QStringLiteral("minClassifierMargin")).toDouble(0.0);
        p.limits.minRowContrast = l.value(QStringLiteral("minRowContrast")).toDouble(0.0);
        p.limits.maxGlareFrac = l.value(QStringLiteral("maxGlareFrac")).toDouble(0.0);
        /* Guards default ON when a key is missing: an older recipe must never
         * load with a guard silently off. */
        p.limits.refuseClassifierUnknown =
            l.value(QStringLiteral("refuseClassifierUnknown")).toBool(true);
        p.limits.refuseThinlyTaught =
            l.value(QStringLiteral("refuseThinlyTaught")).toBool(true);
        p.limits.requireReaderAgreement =
            l.value(QStringLiteral("requireReaderAgreement")).toBool(true);
        p.limits.guardLowContrast = l.value(QStringLiteral("guardLowContrast")).toBool(true);
        p.limits.guardGlare = l.value(QStringLiteral("guardGlare")).toBool(true);
        p.limits.guardRoiTruncated =
            l.value(QStringLiteral("guardRoiTruncated")).toBool(true);
        p.limits.guardTextTooSmall =
            l.value(QStringLiteral("guardTextTooSmall")).toBool(true);
        p.limits.minCharHeightPx = p.minCharHeightPx;
        return p;
    }
};

#endif // VIZBOT_OCR_VERIFY_TOOL_PARAMS_H
