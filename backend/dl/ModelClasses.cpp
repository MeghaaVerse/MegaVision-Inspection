#include "ModelClasses.h"

#include <onnxruntime_cxx_api.h>

#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QJsonArray>
#include <QJsonDocument>
#include <QJsonObject>

#include <algorithm>
#include <map>
#include <set>

namespace model_classes {

QString outputName(Output output)
{
    switch (output) {
    case Output::Ok:     return QStringLiteral("OK");
    case Output::Ignore: return QStringLiteral("IGNORE");
    case Output::Nok:    break;
    }
    return QStringLiteral("NOK");
}

Output outputFromName(const QString& name)
{
    const QString n = name.trimmed().toUpper();
    if (n == QLatin1String("OK"))
        return Output::Ok;
    if (n == QLatin1String("IGNORE"))
        return Output::Ignore;
    return Output::Nok;
}

bool readCategoryInfo(const QString& modelPath, std::vector<ClassInfo>* out,
                      Numbering numbering, QString* error)
{
    /*
     * The lowest id that is a class at all. A mask's plane 0 is the
     * background and Qualviz never lists it; a classifier's position 0 is
     * its first class and Qualviz DOES list it -- the export that found this
     * reads "nok_class_ids": [0, 1], "id_to_class_name": {"0": "top",
     * "1": "bottom"}. Dropping the 0 left a table that could only say
     * "Class 0 not assigned", which fails the part and cannot be corrected
     * from the editor because the class is not in the list.
     */
    const int lowest = numbering == Numbering::Labels ? 0 : 1;
    const QString path = QFileInfo(modelPath).dir().filePath(
        QStringLiteral("class_category_info.json"));
    QFile file(path);
    if (!file.open(QIODevice::ReadOnly))
        return false;

    QJsonParseError parseError;
    const QJsonDocument doc = QJsonDocument::fromJson(file.readAll(), &parseError);
    if (!doc.isObject()) {
        if (error)
            *error = QStringLiteral("class_category_info.json: %1").arg(parseError.errorString());
        return false;
    }
    const QJsonObject root = doc.object();

    std::map<int, Output> assigned;
    const auto collect = [&](const char* key, Output output) {
        for (const QJsonValue& id : root.value(QLatin1String(key)).toArray())
            assigned[id.toInt()] = output;
    };
    collect("nok_class_ids", Output::Nok);
    collect("ok_class_ids", Output::Ok);
    collect("ignore_class_ids", Output::Ignore);

    std::map<int, QString> names;
    const QJsonObject idToName = root.value(QStringLiteral("id_to_class_name")).toObject();
    for (auto it = idToName.begin(); it != idToName.end(); ++it) {
        bool ok = false;
        const int id = it.key().toInt(&ok);
        if (ok && id >= lowest)
            names[id] = it.value().toString();
    }

    std::set<int> ids;
    for (const auto& [id, name] : names) ids.insert(id);
    for (const auto& [id, output] : assigned) if (id >= lowest) ids.insert(id);

    out->clear();
    for (int id : ids) {
        ClassInfo info;
        info.id = id;
        const auto name = names.find(id);
        info.name = name != names.end() && !name->second.isEmpty()
                        ? name->second : QStringLiteral("Class %1").arg(id);
        const auto output = assigned.find(id);
        info.output = output != assigned.end() ? output->second : Output::Nok;
        out->push_back(info);
    }
    return !out->empty();
}

std::vector<ClassInfo> genericClasses(int classCount, Numbering numbering)
{
    std::vector<ClassInfo> classes;
    if (numbering == Numbering::Labels) {
        /*
         * Every position in the score vector, counted from 0. Not
         * classCount - 1 of them: a two-class classifier has two classes and
         * the argmax reports either, so a table of one could never describe
         * the answer it gave half the time.
         */
        for (int id = 0; id < classCount; ++id)
            classes.push_back({id, QStringLiteral("Class %1").arg(id), Output::Nok});
        return classes;
    }
    if (classCount == 1) {
        classes.push_back({1, QStringLiteral("Defect"), Output::Nok});
        return classes;
    }
    for (int id = 1; id < classCount; ++id)
        classes.push_back({id, QStringLiteral("Class %1").arg(id), Output::Nok});
    return classes;
}

int outputPlanes(const QString& modelPath, QString* error)
{
    QFile file(modelPath);
    if (!file.open(QIODevice::ReadOnly)) {
        if (error) *error = QStringLiteral("cannot open %1").arg(modelPath);
        return 0;
    }
    QByteArray bytes = file.readAll();
    if (bytes.isEmpty()) {
        if (error) *error = QStringLiteral("the model file is empty");
        return 0;
    }
    // The donor's encrypted format: a valid ONNX file starts with 0x08.
    if (static_cast<unsigned char>(bytes[0]) != 0x08)
        for (char& b : bytes)
            b = static_cast<char>(static_cast<unsigned char>(b) - 195);

    try {
        // Leaked on purpose, as in the plugin: never destroyed after a session.
        static Ort::Env* env = new Ort::Env(ORT_LOGGING_LEVEL_WARNING, "vizbot-model-classes");
        Ort::SessionOptions options;
        options.SetIntraOpNumThreads(1);
        // Only the graph's declared shape is wanted; optimising it is wasted work.
        options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_DISABLE_ALL);
        Ort::Session session(*env, bytes.constData(), static_cast<size_t>(bytes.size()), options);
        Ort::TypeInfo type = session.GetOutputTypeInfo(0);
        const std::vector<int64_t> shape = type.GetTensorTypeAndShapeInfo().GetShape();
        // Dimension 1 either way: [1, K, H, W] for a mask, [1, K] for scores.
        if (shape.size() >= 2 && shape[1] > 0)
            return static_cast<int>(shape[1]);
        if (error) *error = QStringLiteral("the model's class count is not fixed");
    } catch (const std::exception& e) {
        if (error) *error = QString::fromUtf8(e.what());
    }
    return 0;
}

ClassTable defaultTable(const QString& modelPath, Numbering numbering,
                        QString* error)
{
    ClassTable table;
    table.model = modelPath;
    if (readCategoryInfo(modelPath, &table.classes, numbering, error))
        return table;
    table.classes = genericClasses(outputPlanes(modelPath, error), numbering);
    return table;
}

QString toJson(const ClassTable& table)
{
    QJsonArray classes;
    for (const ClassInfo& c : table.classes)
        classes.append(QJsonObject{{QStringLiteral("id"), c.id},
                                   {QStringLiteral("name"), c.name},
                                   {QStringLiteral("output"), outputName(c.output)}});
    const QJsonObject root{{QStringLiteral("model"), table.model},
                           {QStringLiteral("classes"), classes}};
    return QString::fromUtf8(QJsonDocument(root).toJson(QJsonDocument::Compact));
}

bool fromJson(const QString& json, ClassTable* table)
{
    const QJsonDocument doc = QJsonDocument::fromJson(json.toUtf8());
    if (!doc.isObject())
        return false;
    const QJsonObject root = doc.object();
    table->model = root.value(QStringLiteral("model")).toString();
    table->classes.clear();
    for (const QJsonValue& value : root.value(QStringLiteral("classes")).toArray()) {
        const QJsonObject c = value.toObject();
        ClassInfo info;
        /*
         * isDouble, not a value test: `toInt()` answers 0 for a missing or
         * unparseable id, and 0 is a real class id for a classifier. The two
         * have to be told apart here or a malformed entry would become
         * class 0 -- the one class whose verdict nobody chose.
         */
        const QJsonValue id = c.value(QStringLiteral("id"));
        if (!id.isDouble())
            continue;
        info.id = id.toInt();
        if (info.id < 0)
            continue;
        info.name = c.value(QStringLiteral("name")).toString();
        if (info.name.isEmpty())
            info.name = QStringLiteral("Class %1").arg(info.id);
        info.output = outputFromName(c.value(QStringLiteral("output")).toString());
        table->classes.push_back(info);
    }
    std::sort(table->classes.begin(), table->classes.end(),
              [](const ClassInfo& a, const ClassInfo& b) { return a.id < b.id; });
    return true;
}

int tableSlot(const std::vector<QString>& tPick)
{
    for (std::size_t k = 0; k < tPick.size(); ++k)
        if (tPick[k].trimmed().compare(QLatin1String("classes"), Qt::CaseInsensitive) == 0)
            return static_cast<int>(k);
    return -1;
}

} // namespace model_classes
