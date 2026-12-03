#include "sv_deep_learning_tool.h"

#include <QDir>
#include <QElapsedTimer>
#include <QFileInfo>

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <exception>

#ifdef VIW_HAVE_DL
#include "ModelClasses.h"
#include "OpenvinoEngine.h"
#include "dl_nvidia_anomaly.h"
#include "dl_nvidia_classify.h"
#include "dl_nvidia_segmentation.h"
#endif

namespace sv_deep_learning {

using tool_params::Kind;

// ============================================================================
// Parameter surface -- vizbot's feature XML for each model, in its numbering:
//   extraParams[0..5]  = cParam1..6 (each model uses its own first few)
//   extraParams[8]     = the engine, sParam[2] ("" / "ort" / "openvino" / "dnn")
//   extraParams[9, 10] = Min, Max
// Settings vizbot reads and then never uses (classification's Confidence and
// Min defect area, every Display, anomaly's Save images and Offset low) keep
// their slot -- the recipe is vizbot's -- but are not offered: a control that
// changes nothing only misleads.
// ============================================================================
namespace {

const QString kDetection = QStringLiteral("Detection");
const QString kMasking   = QStringLiteral("Part masking");
const QString kJudge     = QStringLiteral("Judge");
const QString kEngine    = QStringLiteral("Engine");

// The recipe's words (vizbot dl_backend::requested / engineFromName), in the
// order the Engine choice offers them.
const QStringList kEngineWords = { "", "ort", "openvino", "dnn" };

Param number(int slot, const QString& group, const QString& label, double init, double lo,
             double hi, const QString& tip = QString())
{
    Param p; p.kind = Kind::Number; p.slot = slot; p.group = group; p.label = label;
    p.initial = init; p.lo = lo; p.hi = hi; p.tip = tip;
    return p;
}
Param choice(int slot, const QString& group, const QString& label, const QStringList& options,
             int init, const QString& tip = QString())
{
    Param p; p.kind = Kind::Choice; p.slot = slot; p.group = group; p.label = label;
    p.choices = options; p.initial = init; p.lo = 0; p.hi = options.size() - 1; p.tip = tip;
    return p;
}

QStringList engineChoices(Model model)
{
    return { model == Model::Segmentation
                 ? QStringLiteral("Not chosen (ONNX Runtime)")
                 : QStringLiteral("Not chosen (the fastest that agrees)"),
             QStringLiteral("ONNX Runtime"), QStringLiteral("OpenVINO"),
             QStringLiteral("OpenCV dnn") };
}

QString engineHelp(Model model)
{
    const QString notChosen = model == Model::Segmentation
        ? QStringLiteral("NOT CHOSEN runs ONNX Runtime, as vizbot always has for segmentation.")
        : QStringLiteral("NOT CHOSEN loads the model into every engine this program has, times them, "
                         "and keeps the fastest of those whose results agree with ONNX Runtime.");
    return QStringLiteral(
        "Which engine runs the model. All three run the same file and must give the same answer; "
        "they differ only in speed.\n\n%1\n\n"
        "ONNX RUNTIME, OPENVINO, OPENCV DNN pick one. A pick is used only if its result matches "
        "ONNX Runtime on a test input when the model loads; if it does not - or the engine is not "
        "in this build, or cannot load the model - ONNX Runtime runs instead and the program's log "
        "says why. An engine choice can make an inspection slower, never wrong.\n\n"
        "The first run after choosing a model or an engine loads it. That takes seconds, and with "
        "NOT CHOSEN on a large model a minute or more, since every engine loads and is timed; choosing "
        "the engine that wins saves that wait.")
        .arg(notChosen);
}

const QString kJudgeHelpCount = QStringLiteral(
    "The feature's value is the NUMBER of NOK regions, checked against Min and Max.\n\n"
    "Min 0 / Max 0 (the default) fails a part with any NOK region. If the model marks something "
    "that must be PRESENT, make that class NOK in the Model section and set Min to 1 or more.\n\n"
    "A part the model could not look at - no model, a model that does not load, an inference "
    "error - always FAILS, whatever Min and Max say.");

const QString kMaskingHelp = QStringLiteral(
    "Only used when the model was trained on a masked part and its preprocessing file sits beside "
    "it (model.onnx with model.preprocessing.json, or a shared preprocessing.json in the same "
    "folder). Without that file these settings do nothing.\n\n"
    "THRESHOLD separates the part from the background; the part's outline is then traced, "
    "everything outside it blanked, and the part cropped square before the model sees it.\n\n"
    "OFFSET HIGH pushes the traced outline outwards, in pixels, so the part's edge is not cut off. "
    "OFFSET LOW pulls the inner hole of a hollow part inwards (negative values) for the same "
    "reason. Both can only keep more of the part, never less.\n\n"
    "Set them to match what the model was trained with.");

} // namespace

QString featureName(Model model)
{
    switch (model) {
    case Model::Segmentation:   return QStringLiteral("Segmentation");
    case Model::Classification: return QStringLiteral("Classification");
    case Model::Anomaly:        return QStringLiteral("Anomaly Detection");
    }
    return QString();
}

bool modelOf(const QString& name, Model* model)
{
    for (Model m : { Model::Segmentation, Model::Classification, Model::Anomaly })
        if (name == featureName(m)) {
            if (model) *model = m;
            return true;
        }
    return false;
}

const QVector<Group>& groups(Model model)
{
    static const QVector<Group> seg = {
        { kDetection, QStringLiteral(
              "What counts as a region, for every class that is not ignored.\n\n"
              "CONFIDENCE: a region is kept only if the model's average confidence over it reaches "
              "this, in percent. Each kept region is labelled with its class and C and its confidence "
              "on the image - read those on real defects and on good parts to set it. Raise it to "
              "drop doubtful marks, lower it if real defects are missed.\n\n"
              "MIN DEFECT AREA: regions smaller than this, in pixels of the ROI, are ignored. A long "
              "thin region (8 times longer than wide - a crack or scratch) is kept whatever its size. "
              "The image line \"DL areas : a : b\" gives the largest region that was too small (a) and "
              "the smallest that was kept (b); set the area between them.") },
        { kMasking, kMaskingHelp },
        { kJudge, kJudgeHelpCount },
        { kEngine, engineHelp(Model::Segmentation) },
    };
    static const QVector<Group> cls = {
        { kMasking, kMaskingHelp },
        { kJudge, QStringLiteral(
              "A classifier gives the part ONE class per frame, so the feature's value is the number "
              "of NOK readings: 1 when the class it read is NOK, 0 when it is OK or ignored. It is "
              "checked against Min and Max.\n\n"
              "Min 0 / Max 0 (the default) fails the part on any NOK class.\n\n"
              "A class that has no output assigned, or a part the model could not look at, always "
              "FAILS, whatever Min and Max say.") },
        { kEngine, engineHelp(Model::Classification) },
    };
    static const QVector<Group> ano = {
        { kDetection, QStringLiteral(
              "What counts as an anomalous region.\n\n"
              "CONFIDENCE: a region is kept only if the model's average confidence over it reaches "
              "this, in percent. Raise it to drop doubtful marks, lower it if real defects are "
              "missed.\n\n"
              "MIN DEFECT AREA: regions smaller than this, in pixels of the ROI, are ignored. A long "
              "thin region (8 times longer than wide) is kept whatever its size.") },
        { kMasking, QStringLiteral(
              "Only used when the model's preprocessing file sits beside it (model.onnx with "
              "model.preprocessing.json, or a shared preprocessing.json in the same folder). Without "
              "that file this does nothing.\n\n"
              "THRESHOLD separates the part from the background. The largest part found is outlined "
              "in green, its centre marked, and a square of up to 1000 x 1000 pixels around that "
              "centre (blue) is what the model sees.\n\n"
              "Set it to match what the model was trained with.") },
        { kJudge, kJudgeHelpCount },
        { kEngine, engineHelp(Model::Anomaly) },
    };
    switch (model) {
    case Model::Segmentation:   return seg;
    case Model::Classification: return cls;
    case Model::Anomaly:        break;
    }
    return ano;
}

const QVector<Param>& params(Model model)
{
    const QString confTip = QStringLiteral("Average model confidence a region must reach, in percent");
    const QString areaTip = QStringLiteral("Smaller regions are ignored, in pixels of the ROI");
    auto tail = [](Model m) {
        return QVector<Param>{
            number(kMinSlot, kJudge, QStringLiteral("Min NOK count"), 0, 0, 100000),
            number(kMaxSlot, kJudge, QStringLiteral("Max NOK count"), 0, 0, 100000),
            choice(kEngineSlot, kEngine, QStringLiteral("Engine"), engineChoices(m), 0),
        };
    };
    static const QVector<Param> seg = QVector<Param>{
        number(0, kDetection, QStringLiteral("Confidence (%)"), 60, 0, 100, confTip),
        number(1, kDetection, QStringLiteral("Min defect area (px)"), 20, 0, 100000, areaTip),
        number(2, kMasking, QStringLiteral("Threshold"), 30, 0, 255),
        number(3, kMasking, QStringLiteral("Offset low"), 0, -1500, 1),
        number(4, kMasking, QStringLiteral("Offset high"), 0, 0, 1500),
    } + tail(Model::Segmentation);
    static const QVector<Param> cls = QVector<Param>{
        number(3, kMasking, QStringLiteral("Threshold"), 30, 0, 255),
        number(4, kMasking, QStringLiteral("Offset low"), 0, -1500, 1),
        number(5, kMasking, QStringLiteral("Offset high"), 0, 0, 1500),
    } + tail(Model::Classification);
    static const QVector<Param> ano = QVector<Param>{
        number(0, kDetection, QStringLiteral("Confidence (%)"), 60, 0, 100, confTip),
        number(1, kDetection, QStringLiteral("Min defect area (px)"), 20, 0, 100000, areaTip),
        number(4, kMasking, QStringLiteral("Threshold"), 30, 0, 255),
    } + tail(Model::Anomaly);
    switch (model) {
    case Model::Segmentation:   return seg;
    case Model::Classification: return cls;
    case Model::Anomaly:        break;
    }
    return ano;
}

QVector<double> defaultNumbers(Model model)
{
    // vizbot's cParam defaults for each model, including the ones not offered.
    QVector<double> n(kNumericSlots, 0.0);
    switch (model) {
    case Model::Segmentation:   n[0] = 60; n[1] = 20; n[2] = 30; break;            // conf, area, threshold
    case Model::Classification: n[0] = 60; n[1] = 20; n[3] = 30; break;            // conf, area, -, threshold
    case Model::Anomaly:        n[0] = 60; n[1] = 20; n[4] = 30; break;            // conf, area, -, -, threshold
    }
    return n;   // engine "not chosen", Min 0, Max 0
}

QStringList defaultTexts(Model)
{
    return QStringList{ QString(), QString() };
}

QString modelHelp(Model model)
{
    QString what;
    switch (model) {
    case Model::Segmentation:
        what = QStringLiteral(
            "The trained segmentation model this feature runs. It marks defect pixels in the ROI, and "
            "the feature counts the regions they form.");
        break;
    case Model::Classification:
        what = QStringLiteral(
            "The trained classification model this feature runs. It gives the part ONE class per "
            "frame.");
        break;
    case Model::Anomaly:
        what = QStringLiteral(
            "The trained anomaly model this feature runs. It marks what does not look like the good "
            "parts it was trained on, and the feature counts the regions.");
        break;
    }
    QString classes = model == Model::Classification
        ? QStringLiteral(
              "CLASS OUTPUTS: say what each class means for the part. A frame read as a NOK class "
              "fails the part; an OK class passes it; an IGNORE class is not judged at all.")
        : QStringLiteral(
              "CLASS OUTPUTS: say what each class means for the part. NOK classes are drawn red and "
              "COUNTED - that count is what Min and Max judge. OK classes are drawn and labelled but "
              "never fail the part. IGNORE classes are not looked at.");
    return what + QStringLiteral(
               " Each feature has its own model, so several can check different things side by "
               "side.\n\n"
               "MODEL FILE: choose the .onnx, or the folder Qualviz's Download Model unpacks to (a "
               ".zip must be unpacked first). Keep the files that came with the model beside it: "
               "class_category_info.json carries the class names and outputs, preprocessing.json the "
               "part masking, roi.json the rectangles a segmentation model was trained on. The model "
               "sees this feature's ROI after the window's preprocessing, so draw the ROI over what "
               "the model was trained on and leave out preprocessing it was not trained with.\n\n") +
           classes + QStringLiteral(
               " A model that came with class_category_info.json starts with the outputs chosen at "
               "download; a bare .onnx lists its classes as Class 1, Class 2... all NOK. The choices "
               "are saved with the project.\n\n"
               "Until a model loads, every part FAILS and the result line says why.") +
           (model == Model::Segmentation
                ? QString()
                : QStringLiteral("\n\nSeveral %1 features with DIFFERENT models take turns loading "
                                 "them - seconds per part. Share one model between them where you "
                                 "can.").arg(featureName(model)));
}

// ---- availability -------------------------------------------------------------------
bool available(QString* why)
{
#ifdef VIW_HAVE_DL
    if (why) why->clear();
    return true;
#else
    if (why)
        *why = QStringLiteral(
            "The deep learning engine is not in this build: ONNX Runtime (and OpenCV's dnn module) "
            "were not found when it was built. Run ./setup.sh to build with it.");
    return false;
#endif
}

QString engineNote(const QVector<double>& numbers)
{
#ifdef VIW_HAVE_DL
    const int e = int(std::lround(numbers.value(kEngineSlot, 0)));
    if (e == 2 && !dl_openvino::builtIn())
        return QStringLiteral("OpenVINO is not in this build, so ONNX Runtime runs the model.");
#else
    (void)numbers;
#endif
    return QString();
}

// ---- model file -------------------------------------------------------------------------
QString resolveModel(const QString& fileOrFolder, QString* why)
{
    const QFileInfo info(fileOrFolder.trimmed());
    auto fail = [why](const QString& reason) { if (why) *why = reason; return QString(); };
    if (fileOrFolder.trimmed().isEmpty())
        return fail(QStringLiteral("No model chosen."));
    if (!info.exists())
        return fail(QStringLiteral("Not found: %1").arg(info.absoluteFilePath()));
    if (info.isDir()) {
        const QDir dir(info.absoluteFilePath());
        const QStringList models = dir.entryList({ QStringLiteral("*.onnx") }, QDir::Files, QDir::Name);
        if (models.isEmpty())
            return fail(QStringLiteral("There is no .onnx model in %1.").arg(dir.absolutePath()));
        // Qualviz's download names it model.onnx; otherwise the only one, or the first.
        const QString pick = models.contains(QStringLiteral("model.onnx")) ? QStringLiteral("model.onnx")
                                                                           : models.first();
        if (why) why->clear();
        return dir.absoluteFilePath(pick);
    }
    if (info.suffix().compare(QStringLiteral("zip"), Qt::CaseInsensitive) == 0)
        return fail(QStringLiteral("Unpack the .zip first, then choose the folder it unpacks to."));
    if (info.suffix().compare(QStringLiteral("onnx"), Qt::CaseInsensitive) != 0)
        return fail(QStringLiteral("Not an .onnx model: %1").arg(info.fileName()));
    if (why) why->clear();
    return info.absoluteFilePath();
}

// ---- class outputs ----------------------------------------------------------------------
#ifdef VIW_HAVE_DL
namespace {
model_classes::Numbering numberingOf(Model model)
{
    // A classifier's class 0 is a class; a mask's plane 0 is the background.
    return model == Model::Classification ? model_classes::Numbering::Labels
                                          : model_classes::Numbering::Planes;
}
ClassOutput fromVizbot(model_classes::Output o)
{
    switch (o) {
    case model_classes::Output::Ok:     return ClassOutput::Ok;
    case model_classes::Output::Ignore: return ClassOutput::Ignore;
    case model_classes::Output::Nok:    break;
    }
    return ClassOutput::Nok;
}
model_classes::Output toVizbot(ClassOutput o)
{
    switch (o) {
    case ClassOutput::Ok:     return model_classes::Output::Ok;
    case ClassOutput::Ignore: return model_classes::Output::Ignore;
    case ClassOutput::Nok:    break;
    }
    return model_classes::Output::Nok;
}
} // namespace
#endif

QVector<ClassRow> classRows(Model model, const QString& modelPath, const QString& tableJson,
                            bool* fromModel, QString* error)
{
    QVector<ClassRow> rows;
    if (fromModel) *fromModel = false;
    if (error) error->clear();
#ifdef VIW_HAVE_DL
    if (modelPath.isEmpty())
        return rows;
    model_classes::ClassTable table;
    // The saved table only while it was made for this very file -- vizbot's
    // staleness rule: a swapped model must not be judged by the old table.
    const bool saved = model_classes::fromJson(tableJson, &table) && table.model == modelPath &&
                       !table.classes.empty();
    if (!saved) {
        QString why;
        table = model_classes::defaultTable(modelPath, numberingOf(model), &why);
        if (fromModel) *fromModel = true;
        // An anomaly model reports ONE mask, so it has one class whatever its
        // graph says about the count -- vizbot's "Defect", NOK.
        if (table.classes.empty() && model == Model::Anomaly) {
            table.model = modelPath;
            table.classes = model_classes::genericClasses(1, model_classes::Numbering::Planes);
        }
        if (table.classes.empty() && error)
            *error = why.isEmpty() ? QStringLiteral("The model's classes could not be read.") : why;
    }
    for (const model_classes::ClassInfo& c : table.classes) {
        if (model == Model::Segmentation && c.id <= 0)
            continue;   // plane 0 is the background; segmentation never inspects it
        rows.push_back({ c.id, c.name, fromVizbot(c.output) });
    }
#else
    (void)model; (void)modelPath; (void)tableJson;
#endif
    return rows;
}

QString classTableJson(const QString& modelPath, const QVector<ClassRow>& rows)
{
#ifdef VIW_HAVE_DL
    model_classes::ClassTable table;
    table.model = modelPath;
    for (const ClassRow& r : rows) {
        model_classes::ClassInfo c;
        c.id = r.id; c.name = r.name; c.output = toVizbot(r.output);
        table.classes.push_back(c);
    }
    std::sort(table.classes.begin(), table.classes.end(),
              [](const model_classes::ClassInfo& a, const model_classes::ClassInfo& b) { return a.id < b.id; });
    return model_classes::toJson(table);
#else
    (void)modelPath; (void)rows;
    return QString();
#endif
}

// ---- run ---------------------------------------------------------------------------------
namespace {

// What the plugin drew on its crop-sized canvas, put onto `overlay` through the
// crop -> overlay mapping. Only the pixels the plugin changed are copied, so
// the overlay's own drawing underneath survives. The mapping is affine (identity
// on the Tools page, AlignedCrop::toFrame in Run Mode), so three points fix it.
void composite(const cv::Mat& drawn, const cv::Mat& before, cv::Mat& overlay, const ToOverlay& toOverlay)
{
    if (overlay.empty() || drawn.empty() || overlay.type() != CV_8UC3 || drawn.type() != CV_8UC3)
        return;
    cv::Mat diff, mask;
    cv::absdiff(drawn, before, diff);
    cv::cvtColor(diff, mask, cv::COLOR_BGR2GRAY);
    mask = mask > 0;
    if (cv::countNonZero(mask) == 0)
        return;
    const float w = float(std::max(1, drawn.cols)), h = float(std::max(1, drawn.rows));
    const cv::Point2f src[3] = { { 0.f, 0.f }, { w, 0.f }, { 0.f, h } };
    cv::Point2f dst[3];
    for (int k = 0; k < 3; ++k)
        dst[k] = toOverlay ? toOverlay(src[k]) : src[k];
    const bool identity = drawn.size() == overlay.size() &&
                          cv::norm(dst[0] - src[0]) < 1e-3 && cv::norm(dst[1] - src[1]) < 1e-3 &&
                          cv::norm(dst[2] - src[2]) < 1e-3;
    if (identity) {
        drawn.copyTo(overlay, mask);
        return;
    }
    const cv::Mat M = cv::getAffineTransform(src, dst);
    cv::Mat warped, warpedMask;
    cv::warpAffine(drawn, warped, M, overlay.size(), cv::INTER_LINEAR);
    cv::warpAffine(mask, warpedMask, M, overlay.size(), cv::INTER_NEAREST);
    warped.copyTo(overlay, warpedMask);
}

cv::Mat asBgr(const cv::Mat& img)
{
    cv::Mat src = img;
    if (src.depth() != CV_8U) {
        double lo = 0, hi = 0;
        cv::minMaxLoc(src.reshape(1), &lo, &hi);
        src.convertTo(src, CV_8U, hi > lo ? 255.0 / (hi - lo) : 1.0, hi > lo ? -lo * 255.0 / (hi - lo) : 0.0);
    }
    cv::Mat bgr;
    if (src.channels() == 1) cv::cvtColor(src, bgr, cv::COLOR_GRAY2BGR);
    else if (src.channels() == 4) cv::cvtColor(src, bgr, cv::COLOR_BGRA2BGR);
    else bgr = src.clone();
    return bgr;
}

QString countWord(Model model, int n)
{
    switch (model) {
    case Model::Segmentation:   return QStringLiteral("%1 NOK region%2").arg(n).arg(n == 1 ? "" : "s");
    case Model::Classification: return QStringLiteral("%1 NOK reading%2").arg(n).arg(n == 1 ? "" : "s");
    case Model::Anomaly:        break;
    }
    return QStringLiteral("%1 anomalous region%2").arg(n).arg(n == 1 ? "" : "s");
}

} // namespace

Result run(Model model, int instanceId, const cv::Mat& processed, const QVector<double>& numbers,
           const QStringList& texts, cv::Mat& overlay, const ToOverlay& toOverlay)
{
    Result out;
#ifndef VIW_HAVE_DL
    (void)model; (void)instanceId; (void)processed; (void)numbers; (void)texts; (void)overlay; (void)toOverlay;
    available(&out.summary);
    return out;
#else
    if (processed.empty() || processed.cols < 3 || processed.rows < 3) {
        out.summary = QStringLiteral("No image to inspect (the ROI is empty).");
        return out;
    }
    QString why;
    const QString modelPath = resolveModel(texts.value(kModelText), &why);
    if (modelPath.isEmpty()) {
        out.summary = texts.value(kModelText).trimmed().isEmpty()
                          ? QStringLiteral("No model chosen - every part fails until one is.")
                          : QStringLiteral("Model not usable - every part fails.");
        out.detail = texts.value(kModelText).trimmed().isEmpty()
                         ? QStringLiteral("Choose the model file (.onnx) in the Model section.")
                         : why;
        return out;
    }

    // ---- the recipe, as vizbot's feature XML holds it ----
    features f;
    f.name = QStringLiteral("%1 #%2").arg(featureName(model)).arg(instanceId);
    const int engine = qBound(0, int(std::lround(numbers.value(kEngineSlot, 0))), kEngineWords.size() - 1);
    f.sParam = { QString(), QString(), kEngineWords[engine], QString(), modelPath };
    // Segmentation's bParam[0] is "Use GPU", and an empty bParam means ON. The
    // plugin only runs OpenVINO / OpenCV dnn when the model is NOT on the GPU,
    // so with a CUDA GPU present the Engine choice was silently ignored and
    // ONNX Runtime ran every time. Choosing OpenVINO or OpenCV dnn here therefore
    // also chooses the CPU (both are CPU engines in this program); "Not chosen"
    // and "ONNX Runtime" keep the GPU.
    if (model == Model::Segmentation && (kEngineWords[engine] == QLatin1String("openvino")
                                         || kEngineWords[engine] == QLatin1String("dnn")))
        f.bParam = { 0.0 };
    const int cCount = model == Model::Segmentation ? 5 : 6;
    for (int k = 0; k < cCount; ++k)
        f.cParam.push_back(numbers.value(k, defaultNumbers(model).value(k)));
    f.min = numbers.value(kMinSlot, 0);
    f.max = numbers.value(kMaxSlot, 0);
    f.tPick = { QStringLiteral("classes") };
    f.tParam = { texts.value(kClassesText) };
    f.mParam = { -1.0, -1.0 };
    f.decision = 0;     // fail closed: only the plugin's judge passes a part

    // ---- run it on the whole crop: the crop IS the feature's ROI ----
    const cv::Mat img = processed.depth() == CV_8U && processed.channels() != 4 ? processed : asBgr(processed);
    cv::Mat canvas = asBgr(img);
    const cv::Mat before = canvas.clone();
    const cv::Rect rt(0, 0, img.cols, img.rows);
    common_variables1_args camera;
    bool decision = true;
    QElapsedTimer watch;
    watch.start();
    try {
        switch (model) {
        case Model::Segmentation:
            ns_dl_nvidia_segmentation::dl_segmentation_caller(img, rt, camera, canvas, &f, decision, false, 0);
            break;
        case Model::Classification:
            ns_dl_nvidia_classification::dl_classify_model_1_caller(img, rt, camera, canvas, &f, decision, false, 0);
            break;
        case Model::Anomaly:
            ns_dl_nvidia_anomaly::dl_anomaly_model_1_caller(img, rt, camera, canvas, &f, decision, false, 0);
            break;
        }
    } catch (const std::exception& e) {
        f.mParam = { -1.0, -1.0 };
        f.decision = 0;
        f.result = QStringLiteral("Inference failed - %1").arg(QString::fromLocal8Bit(e.what()));
    } catch (...) {
        f.mParam = { -1.0, -1.0 };
        f.decision = 0;
        f.result = QStringLiteral("Inference failed");
    }
    out.ms = double(watch.nsecsElapsed()) / 1e6;
    composite(canvas, before, overlay, toOverlay);

    // ---- what came out ----
    out.value = f.mParam.empty() ? -1.0 : f.mParam[0];
    out.ran = out.value >= 0;
    out.pass = out.ran && f.decision != 0 && decision;
    const int count = out.ran ? int(std::lround(out.value)) : 0;
    const QString result = f.result.trimmed();
    if (!out.ran) {
        // The plugin's own words, made to say what to do here.
        if (result == QLatin1String("No model uploaded"))
            out.summary = QStringLiteral("No model chosen - every part fails until one is.");
        else if (result.startsWith(QLatin1String("Model : Not Loaded")) || result.contains(QLatin1String("Not Loaded")))
            out.summary = QStringLiteral("The model did not load - every part fails.");
        else if (!result.isEmpty())
            out.summary = result;
        else
            out.summary = QStringLiteral("Inference failed - the part was not inspected.");
        out.detail = out.summary.contains(QLatin1String("did not load"))
                         ? QStringLiteral("Check that %1 is a complete ONNX model with a fixed input size; the "
                                          "program's log has the engine's message.").arg(QFileInfo(modelPath).fileName())
                         : (out.summary.contains(QLatin1String("not assigned"))
                                ? QStringLiteral("Give that class an output in the Model section.")
                                : QString());
        if (result.contains(QLatin1String("not assigned"))) {
            out.summary = result + QStringLiteral(" - the part fails.");
            out.detail = QStringLiteral("Give that class an output in the Model section (Reload classes "
                                        "if it is missing from the list).");
        }
        return out;
    }
    // Classification's result is the class it read ("top (OK)"); the others
    // describe the regions -- anomaly only when its class is OK / ignored.
    if (model == Model::Classification)
        out.summary = result.isEmpty() ? countWord(model, count) : result;
    else if (model == Model::Anomaly)
        out.summary = result.isEmpty() ? countWord(model, count) : result + QStringLiteral(" - not counted");
    else
        out.summary = result.isEmpty() ? countWord(model, count) : result;
    if (!out.pass) {
        const double lo = f.min, hi = std::max(f.min, f.max);
        out.detail = QStringLiteral("%1, allowed %2 to %3 (Judge section).")
                         .arg(countWord(model, count)).arg(lo).arg(hi);
    }
    return out;
#endif
}

} // namespace sv_deep_learning
