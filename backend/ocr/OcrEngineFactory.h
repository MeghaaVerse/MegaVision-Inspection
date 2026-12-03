#ifndef OCR_ENGINE_FACTORY_H
#define OCR_ENGINE_FACTORY_H

/*  ocr_engine_factory.h
 *  ─────────────────────────────────────────────────────────────────────────────
 *  OcrEngineFactory — creates OCR engine instances by type string.
 *
 *  Registered types (add more as backends are ported):
 *    "paddle_ort"  — PaddleOCR via ONNX Runtime (CUDA or CPU)
 *
 *  Usage:
 *    auto engine = OcrEngineFactory::create("paddle_ort", modelDir);
 *    if (!engine || !engine->initialize()) { ... handle error ... }
 *
 *  modelDir convention:
 *    The factory constructs model file paths as:
 *      modelDir/det_model.onnx
 *      modelDir/rec_model.onnx
 *      modelDir/cls_model.onnx
 *      modelDir/en_dict.txt
 *    This matches your existing deployment layout under
 *    /home/qualviz/osm-vizbot/Process/models/
 */

#include <QString>
#include <memory>

#include "OcrEngineBase.h"

class OcrEngineFactory
{
public:
    // Create and return a new engine instance (not yet initialized).
    // Returns nullptr if type is unknown.
    //
    // customRecPath/customDictPath: when both non-empty, override the
    // pretrained rec model + char dict with a fine-tuned model (produced by
    // training/train_pipeline.py's onnx stage) while det/cls still load from
    // modelDir as usual — lets a project use a custom recognizer without
    // needing its own det/cls models.
    static std::unique_ptr<OcrEngineBase> create(const QString &engineType,
                                                  const QString &modelDir,
                                                  const QString &customRecPath  = QString(),
                                                  const QString &customDictPath = QString());

    // List available type keys
    static QStringList availableTypes();
};

#endif // OCR_ENGINE_FACTORY_H
