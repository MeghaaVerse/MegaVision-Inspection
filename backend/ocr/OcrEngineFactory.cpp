#include "OcrEngineFactory.h"
#include "PaddleOcrEngine.h"

/*
 * PORT NOTE -- OpenVINO is build-gated here, PaddleOCR/ORT is not.
 *
 * The donor requires both SDKs unconditionally. In VizBot, ONNX Runtime is a
 * genuine dependency (it is installed and linked, and paddle_ort is the default
 * engine), but OpenVINO is not present on the target at all -- including
 * openvino/openvino.hpp would simply fail to compile.
 *
 * So OpenvinoOcrEngine.{h,cpp} are ported in full and sit next to this file,
 * but only build with -DVIZBOT_WITH_OPENVINO=ON. This mirrors exactly how the
 * donor's own CMakeLists gates ZXing. The "openvino" engine stays in
 * availableTypes() either way so a saved program that selects it still loads;
 * it reports unavailable at create() time rather than silently falling back to
 * a different engine, which would make an engine comparison meaningless.
 */
#ifdef VIZBOT_WITH_OPENVINO
#include "OpenvinoOcrEngine.h"
#endif

#include <QDir>
#include <QFile>
#include <QDebug>
#include <QByteArray>

// ─────────────────────────────────────────────────────────────────────────────
// Env-var threshold overrides — for quick A/B tuning on a hard visual domain
// (e.g. PCB silkscreen) without a rebuild per value. Same pattern as the
// existing QOCR_ENGINE override in ProjectTabWidget. No UI exposes these
// yet; set QOCR_DET_THRESH / QOCR_BOX_THRESH / QOCR_UNCLIP_RATIO in the
// environment to override the "recommended for industrial stamped parts"
// defaults below. Unset or unparsable -> falls back to that default.
static float envFloatOr(const char *name, float fallback)
{
    QByteArray v = qgetenv(name);
    if (v.isEmpty()) return fallback;
    bool ok = false;
    float f = v.toFloat(&ok);
    return ok ? f : fallback;
}

// ─────────────────────────────────────────────────────────────────────────────
// availableTypes
// ─────────────────────────────────────────────────────────────────────────────
QStringList OcrEngineFactory::availableTypes()
{
    return {
        QStringLiteral("paddle_ort"),
        QStringLiteral("openvino")
        // Future: "tesseract", "paddle_trt"
    };
}

// ─────────────────────────────────────────────────────────────────────────────
// create
//
//  modelDir layout expected (must match filenames deployed on disk):
//    modelDir/det_v5_server.onnx
//    modelDir/rec_v5_server.onnx
//    modelDir/cls_v2_mobile.onnx
//    modelDir/ppocrv5_dict.txt
//
//  These match the constants in ocr_barcode_feature.cpp and the files under:
//    /home/qualviz/osm-vizbot/Process/models/
// ─────────────────────────────────────────────────────────────────────────────
std::unique_ptr<OcrEngineBase>
OcrEngineFactory::create(const QString &engineType,
                          const QString &modelDir,
                          const QString &customRecPath,
                          const QString &customDictPath)
{
    qDebug() << "[OcrEngineFactory] Creating engine:"
             << engineType << "from" << modelDir;

    if (engineType == QStringLiteral("paddle_ort")) {

        // Build paths — use QDir for cross-platform separator handling
        QDir dir(modelDir);
        std::string det  = dir.filePath(QStringLiteral("det_v5_mobile.onnx"))
                               .toStdString();
        std::string cls  = dir.filePath(QStringLiteral("cls_v2_mobile.onnx"))
                               .toStdString();

        // rec + dict: use the fine-tuned custom pair if both were supplied
        // and actually exist on disk, otherwise fall back to the shared
        // pretrained rec model — det/cls are always shared regardless.
        bool useCustom = !customRecPath.isEmpty() && !customDictPath.isEmpty()
                          && QFile::exists(customRecPath)
                          && QFile::exists(customDictPath);

        std::string rec  = (useCustom ? customRecPath
                                       : dir.filePath(QStringLiteral("rec_v5_mobile.onnx")))
                               .toStdString();
        std::string dict = (useCustom ? customDictPath
                                       : dir.filePath(QStringLiteral("ppocrv5_dict.txt")))
                               .toStdString();

        if (useCustom) {
            qDebug() << "[OcrEngineFactory] Using CUSTOM recognizer:" << customRecPath
                     << "dict:" << customDictPath;
        } else if (!customRecPath.isEmpty() || !customDictPath.isEmpty()) {
            qWarning() << "[OcrEngineFactory] Custom recognizer requested but files"
                          " not found — falling back to pretrained rec model."
                       << "rec:" << customRecPath << "dict:" << customDictPath;
        }

        // Warn about missing files but let initialize() decide what's fatal
        auto warnMissing = [&](const std::string &path, const char *label) {
            if (!QFile::exists(QString::fromStdString(path)))
                qWarning() << "[OcrEngineFactory] Missing" << label
                           << ":" << QString::fromStdString(path);
        };
        warnMissing(det,  "det model");
        warnMissing(rec,  "rec model");
        warnMissing(dict, "char dict");
        // cls is optional — no warning

        auto engine = std::make_unique<PaddleOcrEngine>(det, rec, cls, dict);

        // Apply recommended thresholds for industrial stamped parts
        // (same values used in ocr_barcode_feature load_model_path) —
        // overridable via QOCR_DET_THRESH / QOCR_BOX_THRESH /
        // QOCR_UNCLIP_RATIO, see envFloatOr()'s own comment above.
        engine->setDetThreshold(envFloatOr("QOCR_DET_THRESH", 0.10f));
        engine->setBoxThreshold(envFloatOr("QOCR_BOX_THRESH", 0.15f));
        engine->setRecThreshold(0.05f);
        engine->setUnclipRatio (envFloatOr("QOCR_UNCLIP_RATIO", 2.00f));   // match ocr_barcode_feature default
        // Detection network's own internal input cap (resizeForDet) --
        // separate from and stacked underneath runOCR()'s own ~1500px cap
        // on the crop as a whole. Default 1000px was silencing small
        // in-package component markings (e.g. an SMD part's own printed
        // code) on a "whole PCB in one crop" detection area: by the time
        // a small marking reaches the detector it's been shrunk twice
        // (once by runOCR()'s cap, again by this one), often below a
        // legible pixel size. Raise via QOCR_MAX_SIDE_LEN to trade
        // det/rec runtime for resolution.
        engine->setMaxSideLen(static_cast<int>(envFloatOr("QOCR_MAX_SIDE_LEN", 1000.0f)));
        // Both OFF by default, and measured, not assumed: on the 238x128 label
        // photo (whole label, 15 boxes, character error rate vs the true text,
        // after the unclip fix) the default scored 12.9%, flexible rec width
        // 12.9%, crops from the original 11.9% -- the only change being a
        // bullet "•" read as a space. No word read better. Left as switches
        // because a sharp full-resolution frame may differ.
        engine->setRecDynamicWidth(envFloatOr("QOCR_REC_DYNAMIC", 0.0f) > 0.5f);
        engine->setRecFromOriginal(envFloatOr("QOCR_REC_FROM_ORIGINAL", 0.0f) > 0.5f);

        return engine;
    }

    if (engineType == QStringLiteral("openvino")) {
#ifndef VIZBOT_WITH_OPENVINO
        qWarning() << "[OcrEngineFactory] The 'openvino' engine was selected but"
                      " this build has no OpenVINO runtime. Rebuild with"
                      " -DVIZBOT_WITH_OPENVINO=ON, or select 'paddle_ort'.";
        return nullptr;
#else

        // Same modelDir convention as paddle_ort, but .xml IR files instead
        // of .onnx. The matching .bin siblings must sit next to each .xml —
        // that's where convert_to_ir.py writes them.
        QDir dir(modelDir);
        std::string det  = dir.filePath(QStringLiteral("det_v5_mobile.xml"))
                               .toStdString();
        std::string cls  = dir.filePath(QStringLiteral("cls_v2_mobile.xml"))
                               .toStdString();

        bool useCustom = !customRecPath.isEmpty() && !customDictPath.isEmpty()
                          && QFile::exists(customRecPath)
                          && QFile::exists(customDictPath);

        std::string rec  = (useCustom ? customRecPath
                                       : dir.filePath(QStringLiteral("rec_v5_mobile.xml")))
                               .toStdString();
        std::string dict = (useCustom ? customDictPath
                                       : dir.filePath(QStringLiteral("ppocrv5_dict.txt")))
                               .toStdString();

        if (useCustom) {
            qDebug() << "[OcrEngineFactory] Using CUSTOM recognizer:" << customRecPath
                     << "dict:" << customDictPath;
        } else if (!customRecPath.isEmpty() || !customDictPath.isEmpty()) {
            qWarning() << "[OcrEngineFactory] Custom recognizer requested but files"
                          " not found — falling back to pretrained rec model."
                       << "rec:" << customRecPath << "dict:" << customDictPath;
        }

        auto warnMissing = [&](const std::string &path, const char *label) {
            if (!QFile::exists(QString::fromStdString(path)))
                qWarning() << "[OcrEngineFactory] Missing" << label
                           << ":" << QString::fromStdString(path);
        };
        warnMissing(det,  "det IR");
        warnMissing(rec,  "rec IR");
        warnMissing(dict, "char dict");

        auto engine = std::make_unique<OpenvinoOcrEngine>(det, rec, cls, dict);

        // Same thresholds as paddle_ort — this is a backend swap only,
        // detection/recognition tuning must not diverge between engines
        // or a timing/accuracy comparison between them is meaningless.
        // Overridable via the same QOCR_* env vars as paddle_ort above.
        engine->setDetThreshold(envFloatOr("QOCR_DET_THRESH", 0.10f));
        engine->setBoxThreshold(envFloatOr("QOCR_BOX_THRESH", 0.15f));
        engine->setRecThreshold(0.05f);
        engine->setUnclipRatio (envFloatOr("QOCR_UNCLIP_RATIO", 2.00f));
        // See paddle_ort branch above for why this exists.
        engine->setMaxSideLen(static_cast<int>(envFloatOr("QOCR_MAX_SIDE_LEN", 1000.0f)));
        // Both OFF by default, and measured, not assumed: on the 238x128 label
        // photo (whole label, 15 boxes, character error rate vs the true text,
        // after the unclip fix) the default scored 12.9%, flexible rec width
        // 12.9%, crops from the original 11.9% -- the only change being a
        // bullet "•" read as a space. No word read better. Left as switches
        // because a sharp full-resolution frame may differ.
        engine->setRecDynamicWidth(envFloatOr("QOCR_REC_DYNAMIC", 0.0f) > 0.5f);
        engine->setRecFromOriginal(envFloatOr("QOCR_REC_FROM_ORIGINAL", 0.0f) > 0.5f);

        return engine;
#endif // VIZBOT_WITH_OPENVINO
    }

    qWarning() << "[OcrEngineFactory] Unknown engine type:" << engineType;
    return nullptr;
}
