#include "CodeEngineFactory.h"

#include <QDebug>

#include "ZbarDmtxCodeEngine.h"

std::unique_ptr<CodeEngineBase> CodeEngineFactory::create(const QString &engineType)
{
    if (engineType == QStringLiteral("zbar_dmtx") || engineType.isEmpty())
        return std::make_unique<ZbarDmtxCodeEngine>();

    // Unknown type — no fallback silently substituted, matches
    // OcrEngineFactory::create()'s "nullptr means caller must handle it"
    // contract. Said out loud, because a typo'd engine name in a saved
    // program otherwise looks like "detects nothing".
    qWarning() << "[CodeEngineFactory] Unknown engine type" << engineType
               << "-- available:" << availableTypes().join(QStringLiteral(", "));
    return nullptr;
}

QStringList CodeEngineFactory::availableTypes()
{
    return { QStringLiteral("zbar_dmtx") };
}
