#ifndef CODE_ENGINE_FACTORY_H
#define CODE_ENGINE_FACTORY_H

/*  code_engine_factory.h
 *  ─────────────────────────────────────────────────────────────────────────────
 *  CodeEngineFactory — creates code decoding engine instances by type string.
 *  Mirrors ocr/ocr_engine_factory.h's role for OcrEngineBase.
 *
 *  Registered types:
 *    "zbar_dmtx" — zbar (1D + QR) + libdmtx (DataMatrix), see
 *                  zbar_dmtx_code_engine.h. Default (CodeDetectionParams::
 *                  engineType).
 *
 *  Usage:
 *    auto engine = CodeEngineFactory::create("zbar_dmtx");
 *    if (!engine || !engine->initialize()) { ... handle error ... }
 */

#include <QString>
#include <QStringList>
#include <memory>

#include "CodeEngineBase.h"

class CodeEngineFactory
{
public:
    static std::unique_ptr<CodeEngineBase> create(const QString &engineType);
    static QStringList availableTypes();
};

#endif // CODE_ENGINE_FACTORY_H
