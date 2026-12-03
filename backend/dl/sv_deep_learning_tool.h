#pragma once
// ============================================================================
// Deep Learning - vizbot's three model-based features, adapted to this
// project's tools:
//
//   Segmentation        vizbot `segmentation`         (dl_nvidia_segmentation)
//   Classification      vizbot `dl_classify_model_1`  (dl_nvidia_classify)
//   Anomaly Detection   vizbot `dl_anomaly_model_1`   (dl_nvidia_anomaly)
// ----------------------------------------------------------------------------
// The plugins are vizbot's, copied into backend/dl and called exactly as
// vizbot calls them: one `features` recipe in, the verdict and the overlay
// out. This file is the glue that vizbot keeps in its feature XML and its
// model upload:
//
//   - the parameter surface, in vizbot's cParam order, stored in
//     DetectionFeature::extraParams, followed by the engine choice and the
//     Min / Max judge at fixed slots;
//   - the model file (textParams[kModelText]) and the operator's class
//     outputs (textParams[kClassesText], vizbot's class-table JSON);
//   - run(): like every other tool here it receives the window's PREPROCESSED
//     crop of its source ROI (ROI-aligned when ROI Alignment is on) and runs
//     the model on the whole crop, which is the feature's ROI in vizbot.
//
// Built without ONNX Runtime (VIW_HAVE_DL undefined) the same API compiles and
// reports that the deep learning engine is not available.
// ============================================================================

#include <QString>
#include <QStringList>
#include <QVector>
#include <opencv2/core.hpp>

#include <functional>

#include "../tool_params.h"

namespace sv_deep_learning {

using Param = tool_params::Param;
using Group = tool_params::Group;

enum class Model { Segmentation, Classification, Anomaly };

// The Tools page names, and which of the three a feature name is.
QString featureName(Model model);
bool modelOf(const QString& featureName, Model* model);

// extraParams layout: [0 .. 5] vizbot cParam1..6 (each model uses its own
// first few), then these.
constexpr int kEngineSlot = 8;    // index into engineChoices()
constexpr int kMinSlot = 9;       // the judge: NOK count must be within Min..Max
constexpr int kMaxSlot = 10;
constexpr int kNumericSlots = 11;

// textParams layout.
constexpr int kModelText = 0;     // the .onnx file
constexpr int kClassesText = 1;   // class outputs, vizbot's class-table JSON
constexpr int kTextSlots = 2;

const QVector<Group>& groups(Model model);
const QVector<Param>& params(Model model);
QVector<double> defaultNumbers(Model model);
QStringList defaultTexts(Model model);

// The model panel's help (vizbot's, for this program).
QString modelHelp(Model model);

// ---- availability -----------------------------------------------------------
bool available(QString* why = nullptr);
// A line for the panel when the chosen engine is not in this build, else empty.
QString engineNote(const QVector<double>& numbers);

// ---- model file ------------------------------------------------------------------
// A picked file or folder -> the .onnx to run. A folder (the one Qualviz's
// download unpacks to) gives the .onnx inside it. Empty + `why` when there is none.
QString resolveModel(const QString& fileOrFolder, QString* why = nullptr);

// ---- class outputs -----------------------------------------------------------------
enum class ClassOutput { Nok = 0, Ok = 1, Ignore = 2 };   // the order the panel offers them
struct ClassRow { int id = 0; QString name; ClassOutput output = ClassOutput::Nok; };

// The classes for `modelPath`: the saved table when it was made for this very
// file, else the model's own (class_category_info.json beside it, or generic
// names, all NOK). `fromModel` says which; `error` says why none could be read.
QVector<ClassRow> classRows(Model model, const QString& modelPath, const QString& tableJson,
                            bool* fromModel = nullptr, QString* error = nullptr);
QString classTableJson(const QString& modelPath, const QVector<ClassRow>& rows);

// ---- run ------------------------------------------------------------------------
struct Result {
    bool ran = false;        // the model judged the part (false: no model, load or inference failed)
    bool pass = false;       // the verdict
    double value = -1;       // NOK regions / NOK readings, -1 when not judged
    double ms = 0;           // the whole feature, model load included on the first run
    QString summary;         // the operator-facing headline (the plugin's own result)
    QString detail;          // why it failed / what to change
};
// Maps a point in the processed crop's coordinates to the overlay being drawn.
using ToOverlay = std::function<cv::Point2f(const cv::Point2f&)>;

// `processed`: the window's preprocessed crop of the source ROI (any channels).
// `overlay`/`toOverlay`: where the plugin's own drawing goes (may be empty).
Result run(Model model, int instanceId, const cv::Mat& processed,
           const QVector<double>& numbers, const QStringList& texts,
           cv::Mat& overlay, const ToOverlay& toOverlay);

} // namespace sv_deep_learning
