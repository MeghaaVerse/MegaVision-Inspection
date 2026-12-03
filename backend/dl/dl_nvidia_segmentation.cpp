#include "DnnGuard.h"   // VisionInspectionWizard
#include "dl_nvidia_segmentation.h"

#include "FixtureBinding.h"
#include "../fixture/FixtureLocator.h"
#include "../fixture/RectifiedPatch.h"
#include "OnnxShape.h"
#include "OrtDevice.h"
#include "QuantizeService.h"

#include <QCoreApplication>
#include <QDebug>
#include <QDir>
#include <QFileInfo>

#include <nlohmann/json.hpp>
#include <opencv2/dnn.hpp>

#ifdef VIZBOT_WITH_OPENVINO
#include <openvino/openvino.hpp>
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <condition_variable>
#include <fstream>
#include <iterator>
#include <map>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <sys/stat.h>
#include <thread>
#include <tuple>

using json = nlohmann::json;

namespace ns_dl_nvidia_segmentation {

string xmlSnippet;

std::string with_gpu_switch(std::string xml)
{
    using ort_device::Provider;
    if (!ort_device::available(Provider::Cuda))
        return xml;
    const bool tensorRt = ort_device::available(Provider::TensorRt);

    const std::string noToggle = "widgetT10=\"0\"";
    const size_t at = xml.find(noToggle);
    if (at != std::string::npos)
        xml.replace(at, noToggle.size(),
                    std::string(tensorRt ? "widgetT10=\"2\"\n" : "widgetT10=\"1\"\n") +
                    "  bParam1=\"1\"   bLabel1=\"Use GPU\"\n"
                    "  bGroup1=\"Model\"" +
                    (tensorRt ? "\n  bParam2=\"0\"   bLabel2=\"TensorRT FP16\"\n"
                                "  bGroup2=\"Model\"   bShow2=\"b1=1\"   bStatus2=\"engine\""
                              : ""));

    const std::string help = "PanelHelp1=\"";
    const size_t open = xml.find(help);
    const size_t close = open == std::string::npos
                             ? std::string::npos
                             : xml.find('"', open + help.size());
    if (close != std::string::npos)
        xml.insert(close,
                   std::string(
                   "&#10;&#10;USE GPU: run the model on this board's GPU - about ten "
                   "times faster than the CPU, and at full precision, so parts are "
                   "judged as they are on the CPU. Switch it off to run on the CPU. "
                   "If the GPU runs out of memory the feature carries on, on the CPU, "
                   "and the log says so; close programs on the board's own desktop "
                   "(a web browser there takes most of it) and restart the service "
                   "to go back to the GPU.") +
                   (tensorRt
                        ? "&#10;&#10;TENSORRT FP16: about two and a half times faster "
                          "again. The first time a model runs this way the board builds "
                          "an engine for it - a few minutes for a large model - while "
                          "inspection carries on with Use GPU alone; the log says when "
                          "it has switched over. The engine is kept, so after that it "
                          "loads in seconds. FP16 is half precision: defect areas and "
                          "confidences move slightly, so recheck Confidence and Min "
                          "defect area on a few known good and bad parts after turning "
                          "it on."
                        : ""));
    return xml;
}

/*
 * See the declaration. The attribute's VALUE is the model kind the quantizer
 * runs with, so naming it here is all a plugin has to do to join in.
 */
std::string with_quantize_switch(std::string xml)
{
    /*
     * One implementation, in dl_engine_catalog, now that classification
     * declares the attribute too. Kept as a named function here because the
     * catalog entry below reads better for it and because the plugin's own
     * header already promises it.
     */
    return dl_engine_catalog::with_quantize_switch(std::move(xml), "segmentation");
}

/*
 * One compiled OpenVINO model and the request that runs it.
 *
 * Defined here, in the named namespace, because dl_nvidia_segmentation.h
 * forward-declares it there: a copy inside the anonymous namespace below
 * would be a DIFFERENT type and would never complete the shared_ptr in
 * DNNModel.
 *
 * The request is not thread-safe. DNNModel::mtx already serialises every
 * inference, which is what the ORT path relies on too.
 */
#ifdef VIZBOT_WITH_OPENVINO
struct OpenvinoSession {
    ov::Core core;
    ov::CompiledModel compiled;
    ov::InferRequest request;
};
#else
// Without OpenVINO the type still has to exist for the shared_ptr member to
// be destructible; nothing ever constructs one.
struct OpenvinoSession {};
#endif

namespace {

/*
 * One environment for every segmentation model, created on first use.
 *
 * Deliberately never destroyed: the model cache below is a namespace-scope
 * static constructed BEFORE this, so at exit it would be destroyed AFTER it,
 * and an Ort::Session released after its Env is a crash on shutdown.
 */
Ort::Env& ort_env()
{
    static Ort::Env* env = new Ort::Env(ORT_LOGGING_LEVEL_WARNING, "vizbot-segmentation");
    return *env;
}

/* ------------------------------------------------------------------ *
 *  Model cache.
 *
 *  The donor kept four global models, one per catalog entry, loaded by the
 *  old UI's upload handler. Here the model path is the feature's own
 *  (sParam[4], written by the upload command and saved with the program), and
 *  the model is loaded the first time a feature needs it.
 *
 *  Keyed on the model FILE, not the feature: two features added from the
 *  catalog are both called "segmentation", and a name-keyed cache would
 *  reload on every frame as they took turns. Two features using the same file
 *  share one session, which is safe -- Run is serialised per model.
 *
 *  The file's size and modification time are part of the entry. Uploading a
 *  retrained model under the same name overwrites the same path, and must not
 *  keep running the old one.
 *
 *  A file that failed to load is remembered as failed until it changes, so a
 *  broken upload costs one read, not one per frame.
 * ------------------------------------------------------------------ */
struct CacheEntry {
    long long size = -1;
    long long mtime_ns = 0;
    std::shared_ptr<DNNModel> model;
    std::string error;
};

std::mutex g_cacheMutex;
/*
 * Deliberately never destroyed, like ort_env(): a GPU session freed during
 * static destruction runs after the CUDA runtime has shut down, and the
 * failing cudaFree aborts the process on every exit.
 */
std::map<std::string, CacheEntry>& g_cache = *new std::map<std::string, CacheEntry>;

/*
 * Set when a GPU session fails to RUN -- on a Jetson the GPU shares system
 * RAM and cannot use swap, so a busy desktop is enough to starve it. From
 * then on every model loads on the CPU until the service restarts, rather
 * than failing parts one GPU attempt at a time.
 */
std::atomic<bool> g_gpuFailed{false};

/*
 * Why a frame was not inspected, written to the journal once per change per
 * feature -- every frame would flood it in Run mode. The same scheme as
 * sv_ocr's. An empty message clears it silently.
 */
std::mutex g_logMutex;
std::map<std::string, QString> g_lastReason;

void noteReason(const features* ftri, const QString& reason)
{
    std::lock_guard<std::mutex> lock(g_logMutex);
    QString& last = g_lastReason[ftri->name.toStdString()];
    if (last == reason)
        return;
    last = reason;
    if (!reason.isEmpty())
        qWarning().noquote() << "[segmentation]" << ftri->name << "-" << reason;
}

/*
 * What the journal says about inspected frames. Two lines, because there are
 * two questions.
 *
 * WHICH MODEL IS THIS FRAME ACTUALLY RUNNING. Named per frame, by file. After
 * generating a quantized copy an operator wants to see that the copy is the
 * thing inspecting parts, and wants to see it now -- not after a hundred of
 * them, which at three seconds a frame is five minutes away. The line says
 * what is running, the file it is running from, and what the frame cost.
 *
 * WHAT IT COSTS. The 100-frame average, which is the only honest way to state
 * a time on a board that throttles: one frame is weather, a hundred is
 * climate. The model's own time sits next to the whole of segmentation's,
 * because the program's exectime counts every other feature and the overlay
 * too, so it cannot show what a quantized copy or the GPU saved.
 *
 * The per-frame line is held to one a second. At three seconds a frame that
 * is every frame; on a Jetson at 70 ms it is one line in fourteen instead of
 * a flood. A change of model, precision or device prints at once whatever the
 * clock says -- that is the event worth seeing, and it is why the rate limit
 * survives the counter reset.
 */
struct Timing {
    std::string device;
    std::string file;          // the model file this feature actually runs
    int frames = 0;
    double model_ms = 0, total_ms = 0, model_worst = 0;
    std::chrono::steady_clock::time_point lastLine{};
};
std::map<std::string, Timing> g_timing;   // guarded by g_logMutex

/*
 * What is running, in the operator's words rather than a file name.
 *
 * The three cases are deliberately distinct: a copy IS inspecting, a copy was
 * asked for and is NOT inspecting (stale, missing or unreadable -- the
 * fallback, and the one case worth noticing), or nothing was asked for.
 */
QString runningWhat(const std::string& modelFile, const std::string& uploadedFile,
                    dl_quantize::Precision precision)
{
    const QString asked =
        QString::fromLatin1(dl_quantize::precisionName(precision)).toUpper();
    if (!uploadedFile.empty() && modelFile != uploadedFile)
        return QStringLiteral("the %1 copy").arg(asked);
    if (precision != dl_quantize::Precision::None)
        return QStringLiteral("FP32 - the %1 copy is NOT in use").arg(asked);
    return QStringLiteral("FP32, the model as uploaded");
}

void noteTiming(const features* ftri, const std::string& device,
                const std::string& modelFile, const std::string& uploadedFile,
                dl_quantize::Precision precision,
                double model_ms, double total_ms)
{
    const auto now = std::chrono::steady_clock::now();
    std::lock_guard<std::mutex> lock(g_logMutex);
    Timing& t = g_timing[ftri->name.toStdString()];

    // A different file or a different device makes every average before it
    // meaningless, so the window starts again -- but the rate limit does not,
    // or the change itself would be followed by a second line a moment later.
    const bool changed = t.device != device || t.file != modelFile;
    if (changed) {
        const auto held = t.lastLine;
        t = Timing{device, modelFile};
        t.lastLine = held;
    }
    ++t.frames;
    t.model_ms += model_ms;
    t.total_ms += total_ms;
    t.model_worst = std::max(t.model_worst, model_ms);

    const QString file = QFileInfo(QString::fromStdString(modelFile)).fileName();
    const double since =
        std::chrono::duration<double, std::milli>(now - t.lastLine).count();
    if (changed || since >= 1000.0) {
        t.lastLine = now;
        qInfo().noquote()
            << "[segmentation]" << ftri->name << "- running"
            << runningWhat(modelFile, uploadedFile, precision)
            << QString("(%1) - model %2 ms, segmentation %3 ms, on %4")
                   .arg(file)
                   .arg(model_ms, 0, 'f', 1)
                   .arg(total_ms, 0, 'f', 1)
                   .arg(QString::fromStdString(device));
    }

    if (t.frames < 100)
        return;
    qInfo().noquote()
        << "[segmentation]" << ftri->name << "on" << QString::fromStdString(device)
        << QString("- last %1 frames of %2: model %3 ms, segmentation %4 ms on"
                   " average (model worst %5 ms)")
               .arg(t.frames)
               .arg(file)
               .arg(t.model_ms / t.frames, 0, 'f', 1)
               .arg(t.total_ms / t.frames, 0, 'f', 1)
               .arg(t.model_worst, 0, 'f', 1);
    const auto held = t.lastLine;
    t = Timing{device, modelFile};
    t.lastLine = held;
}

std::shared_ptr<DNNModel> modelFor(const std::string& path, Device device,
                                   Engine engine, std::string& error_out,
                                   const std::string& describes = std::string())
{
    using ort_device::Provider;
    if (device == Device::TensorRtFp16 && !ort_device::available(Provider::TensorRt))
        device = Device::Cuda;
    if (device != Device::Cpu && (!ort_device::available(Provider::Cuda) || g_gpuFailed))
        device = Device::Cpu;
    if (path.empty()) {
        error_out = "No model uploaded";
        return nullptr;
    }
    struct stat st{};
    if (stat(path.c_str(), &st) != 0) {
        error_out = "Model file not found: " + path;
        return nullptr;
    }
    const long long size = static_cast<long long>(st.st_size);
    const long long mtime_ns =
        static_cast<long long>(st.st_mtim.tv_sec) * 1000000000LL + st.st_mtim.tv_nsec;

    std::lock_guard<std::mutex> lock(g_cacheMutex);
    // One entry per device AND per engine: a feature switched to CPU must not
    // get the GPU session, and a feature switched to OpenVINO must not get
    // handed back the ONNX Runtime one it had a moment ago.
    static const char* const suffix[] = {"", "#cuda", "#tensorrt"};
    // One key per engine as well as per device, so switching the dropdown
    // cannot hand back the session the feature had a moment ago. Keyed off
    // the recipe's own word, so a fourth engine needs nothing here.
    const std::string engine_key =
        engine == Engine::Ort ? std::string()
                              : std::string("#") + engineSlug(engine);
    const std::string key =
        path + suffix[static_cast<int>(device)] + engine_key;
    CacheEntry& entry = g_cache[key];
    if (entry.size == size && entry.mtime_ns == mtime_ns) {
        error_out = entry.error;
        return entry.model;
    }

    const auto started = std::chrono::steady_clock::now();
    std::string error;
    std::shared_ptr<DNNModel> model =
        load_ort_model_in_memory(path, error, device, engine, describes);
    const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                        std::chrono::steady_clock::now() - started).count();

    entry.size = size;
    entry.mtime_ns = mtime_ns;
    entry.model = model;
    entry.error = model ? std::string() : error;

    if (model) {
        qInfo().noquote()
            << "[segmentation] loaded" << QString::fromStdString(path)
            << QString("- input %1x%2x%3, %4 class plane(s), %5 ms on %9%6%7%8")
                   .arg(model->channels).arg(model->img_h).arg(model->img_w)
                   .arg(model->num_classes).arg(ms)
                   .arg(model->do_preprocessing
                            ? QString(", part masking from %1")
                                  .arg(QString::fromStdString(model->preprocessing_file))
                            : QString())
                   .arg(model->preprocessing_type.empty()
                            ? QString()
                            : QString(", preprocessing \"%1\"")
                                  .arg(QString::fromStdString(model->preprocessing_type)))
                   .arg(model->rois.empty()
                            ? QString()
                            : QString(", %1 ROI(s) from roi.json").arg(model->rois.size()))
                   .arg(QString::fromStdString(model->device) +
                        QStringLiteral(" via ") +
                        QString::fromLatin1(model->engine));
    } else {
        qWarning().noquote() << "[segmentation] failed to load"
                             << QString::fromStdString(path) << "-"
                             << QString::fromStdString(error);
    }
    error_out = entry.error;
    return model;
}

/*
 * The donor's preprocessing.json, read the way its cv::dnn loader read it (its
 * ONNX Runtime loader never did, so on the Pi masking was always off).
 *
 * Every uploaded model lands in the same Model folder, so a single
 * preprocessing.json there would apply to all of them. A file named after the
 * model is looked for first; the donor's shared name is the fallback.
 */
void read_preprocessing(const std::string& onnx_path, DNNModel& net)
{
    const QFileInfo info(QString::fromStdString(onnx_path));
    const QStringList candidates = {
        info.dir().filePath(info.completeBaseName() + QStringLiteral(".preprocessing.json")),
        info.dir().filePath(QStringLiteral("preprocessing.json"))};

    net.do_preprocessing = false;
    for (const QString& candidate : candidates) {
        if (!QFileInfo::exists(candidate))
            continue;
        std::ifstream ifs(candidate.toStdString());
        if (!ifs.is_open())
            continue;
        try {
            json prep_json;
            ifs >> prep_json;
            if (prep_json.contains("type") && prep_json["type"].is_string())
                net.preprocessing_type = prep_json["type"].get<std::string>();
            if (prep_json.contains("thresh")) {
                net.do_preprocessing = true;
                // Threshold and both offsets are the feature's own controls;
                // the rest belongs to how the model was trained.
                net.isHollow = prep_json.value("isHollow", false);
                net.thresh_type = prep_json.value("thresh_type", "");
                net.fithull = prep_json.value("fitHull", false);
                net.contIdx = prep_json.value("contIdx", 0);
                net.withBackground = prep_json.value("withBackground", false);
                net.preprocessing_file = QFileInfo(candidate).fileName().toStdString();
            }
        } catch (const std::exception& e) {
            qWarning().noquote() << "[segmentation] cannot parse" << candidate << "-" << e.what();
        }
        return;   // the first file present decides, even when it says "none"
    }
}

/*
 * Qualviz's roi.json beside the model: {"roi": [{"rectList": [x, y, w, h]}]},
 * fractions of the image the model was trained on. Kept as fractions; the
 * caller scales them to the feature's ROI. A rectangle that is not a usable
 * fraction is dropped with a warning rather than guessed at.
 */
void read_rois(const std::string& onnx_path, DNNModel& net)
{
    net.rois.clear();
    const QString path = QFileInfo(QString::fromStdString(onnx_path))
                             .dir().filePath(QStringLiteral("roi.json"));
    std::ifstream ifs(path.toStdString());
    if (!ifs.is_open())
        return;
    try {
        json roi_json;
        ifs >> roi_json;
        if (!roi_json.contains("roi") || !roi_json["roi"].is_array())
            return;
        for (const json& entry : roi_json["roi"]) {
            if (!entry.contains("rectList") || !entry["rectList"].is_array() ||
                entry["rectList"].size() != 4) {
                qWarning().noquote() << "[segmentation]" << path << "- skipping an ROI without a 4-number rectList";
                continue;
            }
            const json& r = entry["rectList"];
            const cv::Rect2f rect(r[0].get<float>(), r[1].get<float>(),
                                  r[2].get<float>(), r[3].get<float>());
            if (rect.x < 0 || rect.y < 0 || rect.width <= 0 || rect.height <= 0 ||
                rect.x + rect.width > 1.001f || rect.y + rect.height > 1.001f) {
                qWarning().noquote() << "[segmentation]" << path
                                     << "- skipping an ROI that is not a fraction of the image:"
                                     << rect.x << rect.y << rect.width << rect.height;
                continue;
            }
            net.rois.push_back(rect);
        }
    } catch (const std::exception& e) {
        qWarning().noquote() << "[segmentation] cannot parse" << path << "-" << e.what();
    }
}

void ensure_overlay_color(const cv::Mat& src, cv::Mat& overlay)
{
    if (overlay.empty()) {
        if (src.channels() == 1)
            cv::cvtColor(src, overlay, cv::COLOR_GRAY2BGR);
        else if (src.channels() == 3)
            overlay = src.clone();
        else if (src.channels() == 4)
            cv::cvtColor(src, overlay, cv::COLOR_BGRA2BGR);
    } else if (overlay.channels() == 1) {
        cv::cvtColor(overlay, overlay, cv::COLOR_GRAY2BGR);
    }
}

double cparam(const features* ftri, size_t i, double fallback)
{
    return ftri->cParam.size() > i ? ftri->cParam[i] : fallback;
}

void set_value(features* ftri, double value)
{
    if (ftri->mParam.size() < 2)
        ftri->mParam.resize(2, 0.0);
    ftri->mParam[0] = value;
    ftri->mParam[1] = value;
}

/*
 * A frame that could not be inspected. Always a FAILURE with a defect counted:
 * a model that did not run has not shown the part to be good, and with Min 0 a
 * count of zero would have passed it.
 */
double fail(features* ftri, bool& decision, cv::Mat& OverlayImage,
            const QString& headline, const QString& reason)
{
    ftri->result = QStringLiteral("Segmentation: %1").arg(reason);
    noteReason(ftri, reason);
    set_value(ftri, -1.0);
    ftri->decision = false;
    decision = false;
    ftri->defectCount++;

    if (!OverlayImage.empty()) {
        // The donor's "Model : Not Loaded" placement and scale, plus why.
        const double fontScale = std::max(0.3, double(OverlayImage.cols) / 1024);
        const int fontthickness = std::max(1, int(double(OverlayImage.cols) / 409));
        cv::putText(OverlayImage, headline.toStdString(), cv::Point(100, 200),
                    cv::FONT_HERSHEY_DUPLEX, fontScale, cv::Scalar(0, 0, 255), fontthickness);
        cv::putText(OverlayImage, reason.toStdString(),
                    cv::Point(100, 200 + int(40 * fontScale)),
                    cv::FONT_HERSHEY_DUPLEX, fontScale * 0.7, cv::Scalar(0, 0, 255),
                    std::max(1, fontthickness - 1));
    }
    return -1.0;
}

/*
 * True when an ONNX Runtime / TensorRT error is the GPU running out of memory.
 * On a Jetson the GPU shares the board's RAM, so a busy desktop is enough; a
 * cached engine that "could not deserialize" is this too -- the file is fine,
 * there was no room to load it.
 */
bool isOutOfMemory(const std::string& what)
{
    for (const char* sign : {"out of memory", "OutOfMemory", "Failed to allocate",
                             "could not deserialize", "ALLOC_FAILED"})
        if (what.find(sign) != std::string::npos)
            return true;
    return false;
}

/*
 * Worth trying again after a pause: running out of memory, and a build that
 * "failed to create engine from network" -- TensorRT's word for a build whose
 * tactics were refused memory, on this board always the same shortage.
 */
bool worthRetrying(const std::string& what)
{
    return isOutOfMemory(what) || what.find("failed to create engine") != std::string::npos;
}

/*
 * One engine is prepared at a time: building one takes much of the GPU's
 * memory, and two at once (a model uploaded again mid-build) starved each
 * other and the CUDA session inspecting meanwhile.
 */
std::mutex g_tensorRtBuildMutex;

/*
 * Engine threads not yet finished. They are detached and TensorRT cannot be
 * interrupted, so a process exiting under one would tear the CUDA runtime and
 * the status registry down beneath it and crash. Exiting with one running ends
 * the process at once instead -- with a failure code, as it did not finish its
 * work -- and an engine not yet written is simply built on the next start.
 *
 * Checked when the application starts quitting: by the time exit handlers run
 * it is too late, as cuDNN's own, registered after ours, has already torn the
 * GPU down. The exit handler stays for a process that never runs an event loop.
 */
std::atomic<int> g_tensorRtRunning{0};

void exitIfTensorRtRunning()
{
    if (g_tensorRtRunning.load() == 0)
        return;
    std::fprintf(stderr, "[TensorRT] exiting while an engine is being prepared - stopping"
                         " at once; an engine not yet saved is built on the next start\n");
    std::fflush(stdout);
    std::fflush(stderr);
    std::_Exit(EXIT_FAILURE);
}

/* "45 s", "3 min 58 s" -- as the UI writes it. */
QString formatSeconds(double seconds)
{
    const int whole = std::max(0, (int)std::lround(seconds));
    if (whole < 60)
        return QString("%1 s").arg(whole);
    return whole % 60 ? QString("%1 min %2 s").arg(whole / 60).arg(whole % 60)
                      : QString("%1 min").arg(whole / 60);
}

void stopTicker(std::mutex& m, std::condition_variable& cv, bool& done, std::thread& ticker)
{
    {
        std::lock_guard<std::mutex> lock(m);
        done = true;
    }
    cv.notify_all();
    if (ticker.joinable())
        ticker.join();
}

/*
 * Load `bytes` with TensorRT FP16 and swap the session into `net` once it is
 * ready, on a thread of its own: building an engine for a large model takes
 * minutes, and inspection carries on with the model's CUDA session meanwhile.
 * A cached engine makes this seconds.
 *
 * `net` is held weakly. A model replaced before or while its engine builds (a
 * new upload) is not resurrected, and leaves the status to its replacement --
 * an engine it finished is in the cache for the next load anyway.
 * If anything fails the model stays on CUDA and the status says why.
 *
 * Detached, so a service stopped mid-build may exit untidily; the engine is
 * only written to the cache once complete, so the next start builds it again.
 *
 * Measured on the Jetson with the 768x768 model: during the 4 min build, CUDA
 * inference carried on at a mean of 72 ms (worst 212); during a 3.6 s cached
 * load, at 117 ms. The one exception is the FIRST run of a freshly loaded CUDA
 * session, which waits for a cached engine's load to finish -- one frame after
 * a reload is a few seconds slower.
 */
void startTensorRtBuild(const std::shared_ptr<DNNModel>& net,
                        std::vector<unsigned char> bytes, std::string path,
                        Ort::SessionOptions base)
{
    using State = ort_device::EngineStatus::State;
    static std::once_flag exitHandler;
    std::call_once(exitHandler, [] {
        if (QCoreApplication* app = QCoreApplication::instance())
            QObject::connect(app, &QCoreApplication::aboutToQuit, app, exitIfTensorRtRunning);
        ort_device::atExit(exitIfTensorRtRunning);
    });
    ort_device::setEngineStatus(path, State::Building);
    ++g_tensorRtRunning;
    std::thread([weak = std::weak_ptr<DNNModel>(net), bytes = std::move(bytes),
                 path = std::move(path), base = std::move(base)]() mutable {
        struct Finished {
            ~Finished() { --g_tensorRtRunning; }
        } finished;
        const QString model = QString::fromStdString(path);
        std::unique_lock<std::mutex> one(g_tensorRtBuildMutex, std::try_to_lock);
        if (!one.owns_lock()) {
            qInfo().noquote() << "[TensorRT]" << model
                              << "- waiting for another engine to finish first";
            one.lock();
        }
        if (weak.expired()) {
            qInfo().noquote() << "[TensorRT]" << model
                              << "- skipped: the model was replaced before its turn";
            return;
        }
        // Restarted: the wait for an earlier build is not this one's build time.
        ort_device::setEngineStatus(path, State::Building);
        const auto started = std::chrono::steady_clock::now();
        const auto elapsed = [&started] {
            return std::chrono::duration<double>(
                       std::chrono::steady_clock::now() - started).count();
        };

        // Every 30 s while it builds, so a quiet log is not mistaken for a hang.
        std::mutex tickMutex;
        std::condition_variable tickDone;
        bool done = false;
        std::thread ticker;

        try {
            const std::string cacheDir = ort_device::engineCacheDir(bytes, path);
            if (cacheDir.empty())
                throw std::runtime_error("cannot create the engine cache folder");
            const bool cached = ort_device::hasCachedEngine(cacheDir);
            if (cached) {
                ort_device::setEngineStatus(path, State::Loading);
                qInfo().noquote() << "[TensorRT]" << model
                                  << "- loading the saved FP16 engine from"
                                  << QString::fromStdString(cacheDir)
                                  << "- inspecting on CUDA meanwhile";
            } else {
                qInfo().noquote() << "[TensorRT]" << model
                                  << "- no saved engine, building a new FP16 engine into"
                                  << QString::fromStdString(cacheDir)
                                  << "- this takes minutes for a large model; inspecting"
                                     " on CUDA meanwhile";
                ticker = std::thread([&] {
                    std::unique_lock<std::mutex> lock(tickMutex);
                    while (!tickDone.wait_for(lock, std::chrono::seconds(30),
                                              [&done] { return done; }))
                        qInfo().noquote() << "[TensorRT]" << model
                                          << QString("- still building, %1 so far")
                                                 .arg(formatSeconds(elapsed()));
                });
            }
            // Out of memory is usually brief: at a service start the CUDA session's
            // first runs claim theirs at the same moment, and with little free RAM
            // even a cached engine's 24 MB was refused. So it is tried again, after
            // a pause, before the model is left on CUDA for good.
            constexpr int kRetryWaitS[] = {15, 45, 120};
            constexpr int kAttempts = 1 + int(std::size(kRetryWaitS));
            std::unique_ptr<Ort::Session> session;
            for (int attempt = 1; !weak.expired(); ++attempt) {
                Ort::SessionOptions options = base.Clone();
                ort_device::appendTensorRtFp16(options, cacheDir);
                try {
                    session = std::make_unique<Ort::Session>(
                        ort_env(), bytes.data(), bytes.size(), options);
                    break;
                } catch (const std::exception& e) {
                    if (attempt == kAttempts || !worthRetrying(e.what()))
                        throw;
                    const int wait = kRetryWaitS[attempt - 1];
                    qWarning().noquote() << "[TensorRT]" << model
                                         << QString("- attempt %1 of %2 failed (%3), trying"
                                                    " again in %4 - still on CUDA")
                                                .arg(attempt).arg(kAttempts)
                                                .arg(isOutOfMemory(e.what())
                                                         ? "out of GPU memory"
                                                         : "engine build refused")
                                                .arg(formatSeconds(wait));
                    std::this_thread::sleep_for(std::chrono::seconds(wait));
                }
            }
            stopTicker(tickMutex, tickDone, done, ticker);

            const std::shared_ptr<DNNModel> live = session ? weak.lock() : nullptr;
            if (!live) {
                qInfo().noquote() << "[TensorRT]" << model
                                  << (session ? "- engine finished but the model was replaced"
                                                " meanwhile; it is saved for the next load"
                                              : "- skipped: the model was replaced while"
                                                " waiting to try again");
                return;
            }
            {
                std::lock_guard<std::mutex> lock(live->mtx);
                live->ort_session.swap(session);
                live->device = "GPU (TensorRT FP16)";
            }
            ort_device::setEngineStatus(path, State::Ready);
            qInfo().noquote() << "[TensorRT]" << model
                              << QString("- READY: %1 in %2. Inspection now runs on TensorRT FP16")
                                     .arg(cached ? "saved engine loaded" : "new engine built and saved")
                                     .arg(formatSeconds(elapsed()));
        } catch (const std::exception& e) {
            stopTicker(tickMutex, tickDone, done, ticker);
            qWarning().noquote() << "[TensorRT]" << model
                                 << QString("- FAILED after %1, staying on CUDA:")
                                        .arg(formatSeconds(elapsed()))
                                 << e.what();
            if (weak.expired())
                return;
            ort_device::setEngineStatus(
                path, State::Failed,
                isOutOfMemory(e.what())
                    ? "the GPU ran out of memory (it shares the board's RAM) on every "
                      "try, so it runs on CUDA. Close programs on the board, such as a "
                      "browser, then restart the service to try again"
                    : std::string("running on CUDA instead - ") + e.what());
        }
    }).detach();
}

/*
 * ONE inference, whichever engine the model was built on.
 *
 * Both engines are driven from here so that the warm-up at load time and
 * every frame afterwards go through identical code: the blob in, the output
 * plane out, the stopwatch around the call and nothing else. When this was
 * two copies, only one of them was ever right.
 *
 * The returned struct OWNS the output. ONNX Runtime hands back values that
 * free themselves, and OpenVINO's tensor points into the request's own
 * memory, which the next inference overwrites -- so `data` is only valid
 * while the Inference is alive, and the caller is done with it before the
 * next frame.
 */
struct Inference {
    bool ok = false;
    std::string error;
    const float* data = nullptr;
    std::vector<int64_t> shape;

    std::vector<Ort::Value> ort_held;
#ifdef VIZBOT_WITH_OPENVINO
    ov::Tensor ov_held;
#endif
    // OpenCV dnn's output. forward() returns a Mat that owns its data, so the
    // Inference has to keep it alive exactly as it keeps the other two.
    cv::Mat dnn_held;
};

Inference runModel(DNNModel& net, float* blob, std::size_t count, double* run_ms)
{
    Inference out;
    const std::vector<int64_t> input_shape = {1, net.channels, net.img_h, net.img_w};

    std::lock_guard<std::mutex> lock(net.mtx);
    const auto started = std::chrono::steady_clock::now();
    const auto stop = [&] {
        if (run_ms)
            *run_ms = std::chrono::duration<double, std::milli>(
                          std::chrono::steady_clock::now() - started).count();
    };

    if (net.ov) {
#ifdef VIZBOT_WITH_OPENVINO
        const ov::Shape shape(input_shape.begin(), input_shape.end());
        net.ov->request.set_input_tensor(ov::Tensor(ov::element::f32, shape, blob));
        net.ov->request.infer();
        out.ov_held = net.ov->request.get_output_tensor(0);
        stop();
        if (out.ov_held.get_element_type() != ov::element::f32) {
            out.error = "model output is not float";
            return out;
        }
        const ov::Shape got = out.ov_held.get_shape();
        out.shape.assign(got.begin(), got.end());
        out.data = out.ov_held.data<const float>();
        out.ok = true;
#else
        out.error = "this build has no OpenVINO";
#endif
        return out;
    }

    if (!net.net.empty()) {
        /*
         * blobFromImage has already been applied by the caller, so the blob
         * goes in as it stands - setInput takes the NCHW tensor directly.
         */
        const cv::Mat input(int(input_shape.size()),
                            std::vector<int>(input_shape.begin(),
                                             input_shape.end()).data(),
                            CV_32F, blob);
        net.net.setInput(input);
        cv::Mat raw = net.net.forward();
        stop();
        if (raw.empty()) {
            out.error = "model returned no output";
            return out;
        }
        if (raw.type() != CV_32F) {
            out.error = "model output is not float";
            return out;
        }
        // Continuous, because the readers below index it as a flat array.
        out.dnn_held = raw.isContinuous() ? raw : raw.clone();
        out.shape.clear();
        for (int d = 0; d < out.dnn_held.dims; ++d)
            out.shape.push_back(out.dnn_held.size[d]);
        out.data = out.dnn_held.ptr<float>();
        out.ok = true;
        return out;
    }

    Ort::MemoryInfo mem_info =
        Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    Ort::Value input_tensor = Ort::Value::CreateTensor<float>(
        mem_info, blob, count, input_shape.data(), input_shape.size());
    const char* in_name = net.input_name.c_str();
    const char* out_name = net.output_name.c_str();
    out.ort_held = net.ort_session->Run(Ort::RunOptions{nullptr},
                                       &in_name, &input_tensor, 1, &out_name, 1);
    stop();
    if (out.ort_held.empty()) {
        out.error = "model returned no output";
        return out;
    }
    auto info = out.ort_held[0].GetTensorTypeAndShapeInfo();
    if (info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
        out.error = "model output is not float";
        return out;
    }
    out.shape = info.GetShape();
    out.data = out.ort_held[0].GetTensorData<float>();
    out.ok = true;
    return out;
}

} // namespace

/*
 * `onnx_path` is the file the WEIGHTS come from; `describes` is the model the
 * files beside it belong to.
 *
 * They are the same file for an uploaded model, and differ for a quantized
 * copy: model_int8.onnx carries the same classes, part masking and ROIs as
 * model.onnx, but those files are named after the model and live beside it.
 * Looking them up by the copy's own name would find none of them -- part
 * masking would silently switch itself off and every class would fall back to
 * NOK, which looks exactly like quantization having ruined the model.
 */
std::shared_ptr<DNNModel> load_ort_model_in_memory(const std::string& onnx_path,
                                                   std::string& error_out,
                                                   Device device,
                                                   Engine engine,
                                                   const std::string& describes)
{
    const std::string& meta = describes.empty() ? onnx_path : describes;
    auto net = std::make_shared<DNNModel>();

    try {
        // ── Step 1: Read entire file into memory ──────────────────────────────
        std::vector<unsigned char> modelBuffer;
        {
            std::ifstream fin(onnx_path, std::ios::binary);
            if (!fin.is_open()) {
                error_out = "Cannot open model file: " + onnx_path;
                return nullptr;
            }
            modelBuffer = std::vector<unsigned char>(
                std::istreambuf_iterator<char>(fin),
                std::istreambuf_iterator<char>());
        }
        if (modelBuffer.empty()) {
            error_out = "Model file is empty";
            return nullptr;
        }

        // ── Step 2: Decrypt ONLY if encrypted (valid ONNX starts with 0x08) ──
        if (modelBuffer[0] != 0x08) {
            for (auto& b : modelBuffer)
                b = static_cast<unsigned char>(b - 195);
        }

        // ── Step 3: Create ORT session from memory buffer ─────────────────────
        /*
         * Threads: one core fewer than the machine has, at most the donor's 4,
         * and workers that SLEEP between operations instead of spinning.
         *
         * The donor's fixed 4 was the slowest setting measured on the Pi 4: all
         * four cores flat out draw enough to sag the supply, the firmware cuts
         * the clock from 1800 to 600 MHz, and the frame takes longer than it
         * would on fewer threads. Same int8 model, same frame, service stopped,
         * 8 runs each, real clock sampled from the firmware:
         *
         *   4 threads (donor)       median 2049 ms  worst 3176  clock 1191 MHz
         *   3 threads               median 1389 ms  worst 1977  clock 1667 MHz
         *   3 threads, no spinning  median 1346 ms  worst 1518  clock 1755 MHz
         *   2 threads, no spinning  median 1640 ms  worst 1665  clock 1800 MHz
         *
         * On a supply that holds, 4 threads are a few percent faster (best
         * case 1210 vs 1260 ms); the spare core is then what the camera and
         * the preview stream run on. The output tensor is bit-identical across
         * every row -- the thread count changes when the work is done, not what
         * is computed.
         */
        const unsigned cores = std::thread::hardware_concurrency();
        const int threads = cores == 0 ? 4 : std::max(1, std::min(4, (int)cores - 1));
        Ort::SessionOptions session_options;
        session_options.SetIntraOpNumThreads(threads);
        session_options.SetInterOpNumThreads(1);
        session_options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        session_options.AddConfigEntry("session.intra_op.allow_spinning", "0");
        session_options.AddConfigEntry("session.memory.enable_memory_arena_shrinkage", "cpu:0");

        /*
         * GPU (vision/dl/OrtDevice.h has the numbers). CUDA first, whichever
         * GPU device was asked for: it loads in a fraction of a second. For
         * TensorRT FP16 the engine is then built -- or read from its cache --
         * on a thread of its own, and replaces the CUDA session when ready
         * (Step 6), so the first frame never waits minutes for it.
         */
        if (device != Device::Cpu) {
            try {
                Ort::SessionOptions gpu_options = session_options.Clone();
                ort_device::appendCuda(gpu_options);
                net->ort_session = std::make_unique<Ort::Session>(
                    ort_env(), modelBuffer.data(), modelBuffer.size(), gpu_options);
                net->on_gpu = true;
                net->device = device == Device::TensorRtFp16
                                  ? "GPU (CUDA until the TensorRT FP16 engine is ready)"
                                  : "GPU (CUDA)";
            } catch (const Ort::Exception& e) {
                qWarning().noquote() << "[segmentation] could not load on the GPU"
                                     << QString::fromStdString(onnx_path)
                                     << "- trying the CPU:" << e.what();
            }
        }
        /*
         * OpenVINO, when the feature asks for it and the build has it.
         *
         * From BYTES, never a path: stored models are obfuscated and a plain
         * copy of a customer's weights must not touch the disk. Verified on
         * this board that read_model from a buffer gives output identical to
         * the same file on disk, to the last bit.
         *
         * The thread count is the one the ORT path settled on above, for the
         * same reason - the fourth core is what the camera and the preview
         * stream run on - so the two engines are compared on equal terms.
         *
         * GPU is not offered here. This is the ARM CPU plugin; a feature set
         * to use the GPU keeps ONNX Runtime, which is what has the CUDA and
         * TensorRT paths.
         */
        if (engine == Engine::OpenVino && !net->on_gpu) {
#ifdef VIZBOT_WITH_OPENVINO
            auto ov_session = std::make_shared<OpenvinoSession>();
            const std::string bytes(reinterpret_cast<const char*>(modelBuffer.data()),
                                    modelBuffer.size());
            std::shared_ptr<ov::Model> parsed =
                ov_session->core.read_model(bytes, ov::Tensor());
            ov_session->compiled = ov_session->core.compile_model(
                parsed, "CPU", ov::num_streams(1),
                ov::inference_num_threads(threads));
            ov_session->request = ov_session->compiled.create_infer_request();
            net->ov = std::move(ov_session);
            net->engine = engineName(Engine::OpenVino);
            net->device = "CPU";
#else
            // Asked for an engine this build does not have. One line, then
            // ONNX Runtime: a missing engine is a slower inspection, never a
            // stopped one.
            qWarning().noquote()
                << "[segmentation]" << QString::fromStdString(onnx_path)
                << "- OpenVINO was asked for but this build has none"
                   " (VIZBOT_WITH_OPENVINO=OFF); running ONNX Runtime";
#endif
        }

        /*
         * OpenCV dnn, when the feature asks for it and the model is on the CPU.
         *
         * From the same de-obfuscated buffer as the other two, not the path:
         * readNetFromONNX on the stored file would be handed 0xcb where a
         * ModelProto starts 0x08.
         *
         * A graph it cannot parse throws, and the catch below falls through to
         * ONNX Runtime - OpenCV dnn refusing a quantised QDQ model is the
         * common case rather than an exception.
         */
        std::vector<int64_t> dnn_input_shape;
        if (engine == Engine::Dnn && !net->ov && !net->on_gpu) {
            try {
                // VisionInspectionWizard: opened in a child first -- OpenCV's importer can
                // crash on a graph it cannot handle (see DnnGuard.h).
                net->net = dl_dnn_guard::readNetFromONNXGuarded(
                    reinterpret_cast<const char*>(modelBuffer.data()),
                    modelBuffer.size());
                if (net->net.empty())
                    throw std::runtime_error("readNetFromONNX returned an empty network");
                /*
                 * cv::dnn::Net cannot be asked what shape or type it wants, so
                 * the input signature is read out of the ModelProto instead.
                 * Without it Step 4 would have no shape at all and refuse
                 * every model as "Model input is not [1, C, H, W]".
                 */
                const dl_onnx::InputInfo in =
                    dl_onnx::firstInput(modelBuffer.data(), modelBuffer.size());
                if (!in.ok)
                    throw std::runtime_error(
                        "the graph does not declare a tensor input");
                if (in.elem_type != dl_onnx::kFloat)
                    throw std::runtime_error("the graph's input is not float");
                if (in.dims.size() != 4)
                    throw std::runtime_error(
                        "the graph's input has " + std::to_string(in.dims.size()) +
                        " dimensions, not 4");
                dnn_input_shape.assign(in.dims.begin(), in.dims.end());
                net->engine = engineName(Engine::Dnn);
                net->device = "CPU";
            } catch (const std::exception& e) {
                net->net = cv::dnn::Net();
                dnn_input_shape.clear();
                qWarning().noquote()
                    << "[segmentation]" << QString::fromStdString(onnx_path)
                    << "- OpenCV dnn was asked for but could not take this model"
                    << "(" << e.what() << "); running ONNX Runtime";
            }
        }

        if (!net->ort_session && !net->ov && net->net.empty())
            net->ort_session = std::make_unique<Ort::Session>(
                ort_env(), modelBuffer.data(), modelBuffer.size(), session_options);

        // ── Step 4: Query model shape ──────────────────────────────────────────
        // The donor read these straight off the graph and trusted them. A
        // dynamic dimension comes back as -1, which it would have resized to;
        // that is refused here with a message instead.
        std::vector<int64_t> input_shape;
        std::vector<int64_t> output_shape;
        bool input_is_float = false;

        if (net->ov) {
#ifdef VIZBOT_WITH_OPENVINO
            const auto in = net->ov->compiled.input(0);
            input_is_float = in.get_element_type() == ov::element::f32;
            const ov::PartialShape ins = in.get_partial_shape();
            if (ins.is_static()) {
                const ov::Shape fixed = ins.get_shape();
                input_shape.assign(fixed.begin(), fixed.end());
            }
            // A dynamic output is normal here - this graph leaves its spatial
            // dims free - and the class count then comes from the warm-up
            // below, exactly as it does for ONNX Runtime.
            const ov::PartialShape outs = net->ov->compiled.output(0).get_partial_shape();
            if (outs.is_static()) {
                const ov::Shape fixed = outs.get_shape();
                output_shape.assign(fixed.begin(), fixed.end());
            }
#endif
        } else if (!net->net.empty()) {
            /*
             * OpenCV dnn exposes no input signature, so this was read out of
             * the ModelProto when the net loaded, and checked for four float
             * dimensions there. The OUTPUT shape stays empty on purpose: the
             * warm-up below reports the class count, exactly as it does for a
             * dynamic ONNX Runtime output.
             */
            input_shape = dnn_input_shape;
            input_is_float = true;
        } else {
            Ort::TypeInfo input_type = net->ort_session->GetInputTypeInfo(0);
            auto input_info = input_type.GetTensorTypeAndShapeInfo();
            input_shape = input_info.GetShape();
            input_is_float =
                input_info.GetElementType() == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
            output_shape = net->ort_session->GetOutputTypeInfo(0)
                               .GetTensorTypeAndShapeInfo()
                               .GetShape();
        }

        if (!input_is_float) {
            error_out = "Model input is not float";
            return nullptr;
        }
        if (input_shape.size() != 4) {
            error_out = "Model input is not [1, C, H, W]";
            return nullptr;
        }
        net->channels = (int)input_shape[1];
        net->img_h = (int)input_shape[2];
        net->img_w = (int)input_shape[3];
        if (net->channels != 1 && net->channels != 3) {
            error_out = "Model input must have 1 or 3 channels, it has " +
                        std::to_string(net->channels);
            return nullptr;
        }
        if (net->img_h <= 0 || net->img_w <= 0) {
            error_out = "Model input size is not fixed - export it with a fixed H and W";
            return nullptr;
        }

        net->num_classes = output_shape.size() == 4 ? (int)output_shape[1] : 0;

        // Only ONNX Runtime is driven by name; OpenVINO is driven by index.
        if (net->ort_session) {
            Ort::AllocatorWithDefaultOptions allocator;
            net->input_name = net->ort_session->GetInputNameAllocated(0, allocator).get();
            net->output_name = net->ort_session->GetOutputNameAllocated(0, allocator).get();
        }

        // ── Step 5: Warmup inference -- only when the class count needs it ──
        // The donor loaded at upload time, where a warm-up made the first real
        // frame fast. Here the model loads on the first frame, so a warm-up IS
        // a second full inference on that frame (~6 s on the Pi) and buys
        // nothing: the real run that follows does the same first-run setup.
        // It is still needed when the graph leaves the class axis dynamic,
        // which only a run can tell.
        if (net->num_classes <= 0) {
            std::vector<float> dummy((size_t)net->channels * net->img_h * net->img_w, 0.0f);
            const Inference warm = runModel(*net, dummy.data(), dummy.size(), nullptr);
            if (warm.ok && warm.shape.size() == 4)
                net->num_classes = (int)warm.shape[1];
        }
        if (net->num_classes <= 0) {
            error_out = "Model output is not [1, K, H, W]";
            return nullptr;
        }

        // ── Step 6: TensorRT FP16 in the background ──────────────────────────
        if (device == Device::TensorRtFp16 && net->on_gpu)
            startTensorRtBuild(net, std::move(modelBuffer), onnx_path,
                               session_options.Clone());
        else if (device == Device::TensorRtFp16)
            ort_device::setEngineStatus(
                onnx_path, ort_device::EngineStatus::State::Failed,
                "the GPU could not load this model, so it runs on the CPU");
    } catch (const Ort::Exception& e) {
        error_out = std::string("ONNX Runtime: ") + e.what();
        return nullptr;
    } catch (const std::exception& e) {
        error_out = e.what();
        return nullptr;
    }

    read_preprocessing(meta, *net);
    read_rois(meta, *net);
    if (!model_classes::readCategoryInfo(QString::fromStdString(meta),
                                         &net->default_classes))
        net->default_classes = model_classes::genericClasses(net->num_classes);
    return net;
}

/*
 * The donor's pred_segmentation_ort, which only ever read two planes, joined
 * to its single-plane twin (pred_on_segmentation_w_lar_comp) and to the
 * N-class argmax of pred_segmentation_19oct_2_class_w_crop. Those two ran only
 * on cv::dnn, which the Pi could not use, so a one-plane model there read past
 * the end of its output instead.
 *
 * The donor built ONE mask, for class 1. The argmax is the same; it is split
 * into a mask per requested class instead, each built exactly the way the
 * donor built class 1's.
 */
int pred_segmentation_ort(cv::Mat img, DNNModel& net,
                          std::vector<ClassMask>& masks,
                          const cv::Rect& boundingBox, const cv::Size& roiSize,
                          bool do_preprocessing, std::string& error_out,
                          double* run_ms)
{
    const cv::Size crp = img.size();   // the crop the result is resized back to

    if (img.channels() == 4)
        cv::cvtColor(img, img, cv::COLOR_BGRA2BGR);
    if (net.channels == 1 && img.channels() > 1)
        cv::cvtColor(img, img, cv::COLOR_BGR2GRAY);
    else if (net.channels == 3 && img.channels() == 1)
        cv::cvtColor(img, img, cv::COLOR_GRAY2BGR);

    cv::resize(img, img, cv::Size(net.img_w, net.img_h));

    // Preprocess: blobFromImage 1/255, swapRB -- the donor's ORT path exactly.
    // The swap only on colour: on one channel it does nothing but log an
    // OpenCV warning, which would be one journal line per frame.
    cv::Mat blob = cv::dnn::blobFromImage(img, 1.0 / 255.0,
                                          cv::Size(net.img_w, net.img_h),
                                          cv::Scalar(0), net.channels == 3, false);

    // Whichever engine this model was built on. The Inference owns the output
    // and must outlive every read of `out_data` below.
    const Inference inferred =
        runModel(const_cast<DNNModel&>(net), blob.ptr<float>(), blob.total(), run_ms);
    if (!inferred.ok) {
        error_out = inferred.error.empty() ? "model returned no output" : inferred.error;
        return -1;
    }

    // The output's own shape, not the input's: the donor assumed they matched
    // and indexed im_s * im_s per plane regardless.
    const std::vector<int64_t>& out_shape = inferred.shape;
    if (out_shape.size() != 4 || out_shape[0] != 1 ||
        out_shape[1] < 1 || out_shape[2] < 1 || out_shape[3] < 1) {
        error_out = "model output is not float [1, K, H, W]";
        return -1;
    }
    const int num_classes = (int)out_shape[1];
    const int oh = (int)out_shape[2];
    const int ow = (int)out_shape[3];
    const float* out_data = inferred.data;

    // Per pixel: the winning plane and its probability (K >= 2 only).
    cv::Mat winner, best;
    if (num_classes > 1) {
        winner = cv::Mat(oh, ow, CV_32S, cv::Scalar(-1));
        best = cv::Mat(oh, ow, CV_32F, cv::Scalar(0));
        // The donor's comparison, plane by plane in the same order, so ties
        // resolve the same way; written over raw rows rather than .at<>().
        const size_t total_pix = (size_t)oh * ow;
        for (int y = 0; y < oh; ++y) {
            int* win = winner.ptr<int>(y);
            float* top = best.ptr<float>(y);
            const float* row = out_data + (size_t)y * ow;
            for (int x = 0; x < ow; ++x) {
                float max_probability = -1;
                int max_index = -1;
                for (int j = 0; j < num_classes; ++j) {
                    const float probability = row[j * total_pix + x];
                    if (probability > max_probability) {
                        max_probability = probability;
                        max_index = j;
                    }
                }
                win[x] = max_index;
                top[x] = max_probability;
            }
        }
    }

    for (ClassMask& cm : masks) {
        cv::Mat mask_out, conf_msk;
        if (num_classes == 1) {
            if (cm.id != 1)
                continue;
            // ---- pred_on_segmentation_w_lar_comp ----
            // cv::Mat's wrapping constructor wants a non-const pointer. This
            // one is only read: "1 - mat" allocates its own result.
            cv::Mat msk = 1 - cv::Mat(oh, ow, CV_32F,
                                      const_cast<float*>(out_data));
            conf_msk = msk.clone();
            conf_msk = 100 * conf_msk;
            conf_msk.convertTo(conf_msk, CV_8UC1);
            cv::resize(conf_msk, conf_msk, crp, 0, 0, cv::INTER_NEAREST);

            msk = 255 * msk;
            msk.convertTo(msk, CV_8UC1);
            cv::resize(msk, msk, crp, 0, 0, cv::INTER_NEAREST);

            // by default it is 0-255, since it is production, it is from 104 which
            // is ~40% confident pixels only to capture core structure of the defect.
            cv::threshold(msk, mask_out, 104, 255, cv::THRESH_BINARY);
        } else {
            if (cm.id < 1 || cm.id >= num_classes)
                continue;
            // ---- pred_segmentation_19oct_2_class_w_crop / pred_segmentation_ort ----
            // The donor's mask for class 1, for class cm.id: set where it wins,
            // its probability there and 0 elsewhere.
            mask_out = (winner == cm.id);
            conf_msk = cv::Mat(oh, ow, CV_32F, cv::Scalar(0));
            best.copyTo(conf_msk, mask_out);

            conf_msk = 100 * conf_msk;
            conf_msk.convertTo(conf_msk, CV_8UC1);
            cv::resize(conf_msk, conf_msk, crp, 0, 0, cv::INTER_NEAREST);
            cv::resize(mask_out, mask_out, crp, 0, 0, cv::INTER_NEAREST);
        }

        // Masked runs inferred on the square crop; put it back where it came from.
        if (do_preprocessing) {
            cm.mask = cv::Mat::zeros(roiSize, CV_8UC1);
            cm.conf = cv::Mat::zeros(roiSize, CV_8UC1);
            mask_out.copyTo(cm.mask(boundingBox));
            conf_msk.copyTo(cm.conf(boundingBox));
        } else {
            cm.mask = mask_out;
            cm.conf = conf_msk;
        }
    }
    return 1;
}

// Optional: expand contour by offset distance
vector<Point> expandContour(const vector<Point>& contour, double offset)
{
    vector<Point> expanded;
    if (contour.empty())
        return expanded;

    // Compute centroid using moments
    Moments m = moments(contour);
    if (m.m00 == 0)
        return contour; // avoid division by zero

    double cx = m.m10 / m.m00;
    double cy = m.m01 / m.m00;

    for (const auto& pt : contour) {
        double dx = pt.x - cx;
        double dy = pt.y - cy;
        double dist = sqrt(dx * dx + dy * dy);
        if (dist > 0) {
            double scale = (dist + offset) / dist;
            expanded.push_back(Point(cvRound(cx + dx * scale), cvRound(cy + dy * scale)));
        } else {
            expanded.push_back(Point(cvRound(cx), cvRound(cy)));
        }
    }
    return expanded;
}

Mat apply_preprocessing(Mat img_roi,
                        Mat& mask,
                        int thresh,
                        string thresh_type,
                        int offsetHigh,
                        int offsetLow,
                        int contIdx,
                        bool isHollow,
                        bool fitHull,
                        bool withBackground,
                        Rect& bbox_out)
{
    // Convert to grayscale
    Mat gray;
    if (img_roi.channels() > 1)
        cvtColor(img_roi, gray, COLOR_BGR2GRAY);
    else
        gray = img_roi.clone();

    // Threshold
    Mat thresh_img;
    if (thresh_type == "BINARY")
        threshold(gray, thresh_img, thresh, 255, THRESH_BINARY);
    else
        threshold(gray, thresh_img, thresh, 255, THRESH_BINARY_INV);

    // Find contours
    vector<vector<Point>> contours;
    vector<Vec4i> hierarchy;
    findContours(thresh_img, contours, hierarchy, RETR_TREE, CHAIN_APPROX_SIMPLE);

    if (contours.empty())
        return img_roi.clone();

    // Filter contours
    vector<tuple<double, int, vector<Point>>> filtered;
    // small area filter
    const double min_area = 100.0;
    for (int i = 0; i < (int)contours.size(); i++) {
        Rect bbox = boundingRect(contours[i]);
        // ignoring border contours
        if (bbox.x <= 0 || bbox.y <= 0 ||
            bbox.x + bbox.width >= thresh_img.cols - 1 ||
            bbox.y + bbox.height >= thresh_img.rows - 1)
            continue;

        double area = contourArea(contours[i]);
        if (area >= min_area)
            filtered.push_back({area, i, contours[i]});
    }

    if (filtered.empty())
        return img_roi.clone();

    // Sort contours by area
    sort(filtered.begin(), filtered.end(),
         [](auto& a, auto& b) { return get<0>(a) > get<0>(b); });

    if (contIdx < 0 || contIdx >= (int)filtered.size())
        return img_roi.clone();

    // Get parent contour
    int parent_idx = get<1>(filtered[contIdx]);
    vector<Point> parent_contour = contours[parent_idx];
    if (parent_contour.empty())
        return img_roi.clone();
    if (offsetHigh != 0)
        parent_contour = expandContour(parent_contour, offsetHigh);
    if (fitHull) {
        std::vector<cv::Point> parent_hull;
        cv::convexHull(parent_contour, parent_hull);
        parent_contour = parent_hull;
    }

    mask = Mat::zeros(img_roi.size(), CV_8UC1);
    drawContours(mask, vector<vector<Point>>{parent_contour}, -1, Scalar(255), FILLED);

    // Hollow region (largest child contour)
    if (isHollow && !hierarchy.empty()) {
        double max_child_area = 0;
        int child_idx = -1;
        for (int i = 0; i < (int)contours.size(); i++) {
            if (hierarchy[i][3] == parent_idx) {
                double area = contourArea(contours[i]);
                if (area > max_child_area) {
                    max_child_area = area;
                    child_idx = i;
                }
            }
        }
        if (child_idx != -1) {
            vector<Point> child_contour = contours[child_idx];
            if (child_contour.empty())
                return img_roi.clone();

            if (offsetLow != 0)
                child_contour = expandContour(child_contour, offsetLow);
            if (fitHull) {
                std::vector<cv::Point> child_hull;
                cv::convexHull(child_contour, child_hull);
                child_contour = child_hull;
            }
            drawContours(mask, vector<vector<Point>>{child_contour}, -1, Scalar(0), FILLED);
        }
    }

    // Apply mask
    Mat img_masked;
    bitwise_and(img_roi, img_roi, img_masked, mask);
    // Add background if required
    if (withBackground) {
        Mat mask_inv, background;
        bitwise_not(mask, mask_inv);
        bitwise_and(img_roi, img_roi, background, mask_inv);
        add(img_masked, background, img_masked);
    }

    // Make the mask's bounding box square and crop the masked image to it.
    vector<Point> nonZeroPts;
    findNonZero(mask, nonZeroPts);

    if (!nonZeroPts.empty()) {
        Rect bbox = boundingRect(nonZeroPts);

        // Padding, 0% as the donor ships it.
        int padX = int(bbox.width * 0);
        int padY = int(bbox.height * 0);

        int x = bbox.x - padX;
        int y = bbox.y - padY;
        int w = bbox.width + 2 * padX;
        int h = bbox.height + 2 * padY;

        // Make square
        int side = max(w, h);
        int centerX = x + w / 2;
        int centerY = y + h / 2;

        x = centerX - side / 2;
        y = centerY - side / 2;

        // Clamp to image boundaries
        x = max(x, 0);
        y = max(y, 0);

        if (x + side > img_masked.cols)
            side = img_masked.cols - x;
        if (y + side > img_masked.rows)
            side = img_masked.rows - y;

        bbox_out = Rect(x, y, side, side);
        img_masked = img_masked(bbox_out);
    }

    return img_masked;
}

/*
 * The donor's do_postprocessing_segmentation, minus its drawing: see
 * SegmentationResult. Every filter and threshold is the donor's.
 */
void do_postprocessing_segmentation(Mat& mask_dl_out, Mat& conf_msk,
                                    int min_area, int conf_threshold,
                                    SegmentationResult& out)
{
    vector<vector<Point>> contours;
    vector<Vec4i> hierarchy;
    findContours(mask_dl_out, contours, hierarchy, RETR_CCOMP, CHAIN_APPROX_NONE);

    double max_area_less_than_min_area = -1;
    double min_area_greater_than_min_area = 1000000;
    vector<int> defect_idx;

    for (int i = 0; i < (int)contours.size(); i++) {
        double area_tmp = contourArea(contours[i]);

        // Fit a minimum area rotated rectangle
        RotatedRect rrect = minAreaRect(contours[i]);
        float w = rrect.size.width;
        float h = rrect.size.height;

        if (w == 0 || h == 0)
            continue;

        // If height is > X the width, directly push to defect_contours and skip rest
        if (h > 8 * w) {
            defect_idx.push_back(i);
            continue;
        }

        // Normal area-based processing
        if (area_tmp < min_area) {
            if (area_tmp > max_area_less_than_min_area)
                max_area_less_than_min_area = area_tmp;
            continue;
        }

        if (area_tmp < min_area_greater_than_min_area)
            min_area_greater_than_min_area = area_tmp;

        defect_idx.push_back(i);
    }

    if (min_area_greater_than_min_area > 999999)
        min_area_greater_than_min_area = -1;

    out.max_area_less_than_min_area = max_area_less_than_min_area;
    out.min_area_greater_than_min_area = min_area_greater_than_min_area;

    // Keep the contours whose mean confidence reaches the threshold.
    for (int i : defect_idx) {
        /*
         * The donor filled each contour into a mask the size of the whole ROI
         * and measured over all of it. A filled contour never leaves its own
         * bounding box, so the same pixels are measured inside that box alone
         * -- the same counts, mean and centroid, without allocating, filling
         * and scanning a full-size image once per candidate region.
         */
        const Rect box = boundingRect(contours[i]);
        Mat msk_tmp = Mat(box.size(), CV_8U, Scalar(0));
        drawContours(msk_tmp, contours, i, Scalar(255), -1, LINE_8, noArray(), INT_MAX, -box.tl());
        const Mat conf_box = conf_msk(box);

        int total_pixels = countNonZero(msk_tmp);
        int nonzero_pixels = countNonZero(conf_box & msk_tmp);

        bool keep = false;
        int confidence = -1;
        // A region enclosing more than 1000 zero-confidence pixels (one with a
        // hole in it) is kept without the confidence check.
        if (nonzero_pixels + 1000 < total_pixels) {
            keep = true;
        } else {
            Scalar mean1, std1;
            meanStdDev(conf_box, mean1, std1, msk_tmp);
            if (mean1[0] >= conf_threshold) {
                keep = true;
                confidence = int(mean1[0]);
            }
        }
        if (!keep)
            continue;

        // Moments of the box, moved back by its corner: m10 over the box is
        // m10 over the ROI minus box.x * m00, so this is the same centroid.
        const Moments M = moments(msk_tmp, true);
        out.centroid.push_back(M.m00 > 0 ? Point(int(M.m10 / M.m00 + box.x), int(M.m01 / M.m00 + box.y))
                                         : Point(box.x + box.width / 2, box.y + box.height / 2));
        out.confidence.push_back(confidence);
        out.defect_contours.push_back(contours[i]);
        /*
         * RETR_CCOMP lists a hole as a contour of its own, which the donor drew
         * and, returning a bool, never had to count. A ring is one defect, so
         * only outer contours are counted; the hole is still drawn.
         */
        const bool region = hierarchy[i][3] < 0;
        out.is_region.push_back(region);
        if (region)
            out.region_count++;
    }
}

namespace {

/*
 * The outputs this feature applies: its own table when it was made for the
 * model now in use, otherwise the model's defaults. A table naming another
 * file is from before the last upload (see vision/dl/ModelClasses.h).
 */
std::vector<model_classes::ClassInfo> classesFor(const features* ftri,
                                                 const std::string& model_path,
                                                 const DNNModel& net)
{
    const int slot = model_classes::tableSlot(ftri->tPick);
    if (slot >= 0 && slot < (int)ftri->tParam.size()) {
        model_classes::ClassTable table;
        if (model_classes::fromJson(ftri->tParam[slot], &table) &&
            table.model.toStdString() == model_path && !table.classes.empty()) {
            /*
             * Plane 0 is the background here, whatever a table says. Nothing
             * this program writes puts it in one -- a classifier's table
             * starts at 0 and a mask's at 1, and fromJson now keeps an id 0
             * for the classifier's sake -- but a hand-edited or
             * hand-imported program could, and inspecting the background as
             * a class would mark the whole part.
             */
            std::vector<model_classes::ClassInfo> planes;
            for (const model_classes::ClassInfo& info : table.classes)
                if (info.id > 0)
                    planes.push_back(info);
            if (!planes.empty())
                return planes;
        }
    }
    return net.default_classes;
}

struct ClassRun {
    model_classes::ClassInfo info;
    SegmentationResult result;
};

/*
 * The ROI's pixels and the way from them back to the frame.
 *
 * When the fixture has not moved the ROI, extractRectifiedPatchEx returns
 * exactly the plain crop (selftest [8] checks it pixel for pixel), but gets
 * there by warping the whole box through an identity matrix -- 15-70 ms on a
 * full frame for nothing. That case takes the crop directly; every other one
 * still goes through the rectified patch.
 */
struct PatchView {
    cv::Mat image;
    cv::Point offset;                         // crop case: where the ROI starts
    std::optional<RectifiedPatch> rectified;  // moved case

    cv::Point2f mapToFrame(const cv::Point2f& p) const
    {
        return rectified ? rectified->mapToFrame(p)
                         : p + cv::Point2f((float)offset.x, (float)offset.y);
    }
};

bool isIdentity(const FixtureTransform& t)
{
    if (t.matrix.rows != 2 || t.matrix.cols != 3 || t.matrix.type() != CV_64F)
        return false;
    const cv::Mat eye = (cv::Mat_<double>(2, 3) << 1, 0, 0, 0, 1, 0);
    return cv::countNonZero(t.matrix != eye) == 0;
}

/*
 * Where the model runs inside the ROI patch: each roi.json rectangle scaled to
 * it, or the whole patch once. A rectangle that rounds to almost nothing is
 * left out rather than handed to the model.
 */
std::vector<cv::Rect> cropsFor(const DNNModel& net, const cv::Size& patch)
{
    const cv::Rect whole(0, 0, patch.width, patch.height);
    std::vector<cv::Rect> crops;
    for (const cv::Rect2f& r : net.rois) {
        const cv::Rect crop = cv::Rect(cvRound(r.x * patch.width), cvRound(r.y * patch.height),
                                       cvRound(r.width * patch.width),
                                       cvRound(r.height * patch.height)) & whole;
        if (crop.width >= 8 && crop.height >= 8)
            crops.push_back(crop);
    }
    if (crops.empty())
        crops.push_back(whole);
    return crops;
}

// One crop's regions, moved into patch coordinates and added to the total.
void mergeInto(SegmentationResult& total, const SegmentationResult& part, cv::Point offset)
{
    for (size_t i = 0; i < part.defect_contours.size(); ++i) {
        std::vector<cv::Point> moved = part.defect_contours[i];
        for (cv::Point& p : moved) p += offset;
        total.defect_contours.push_back(std::move(moved));
        total.is_region.push_back(part.is_region[i]);
        total.centroid.push_back(part.centroid[i] + offset);
        total.confidence.push_back(part.confidence[i]);
    }
    total.region_count += part.region_count;
    total.max_area_less_than_min_area =
        std::max(total.max_area_less_than_min_area, part.max_area_less_than_min_area);
    if (part.min_area_greater_than_min_area >= 0 &&
        (total.min_area_greater_than_min_area < 0 ||
         part.min_area_greater_than_min_area < total.min_area_greater_than_min_area))
        total.min_area_greater_than_min_area = part.min_area_greater_than_min_area;
}

} // namespace

double dl_segmentation_caller(cv::Mat _img, cv::Rect rt,
                              common_variables1_args& camera_info1,
                              cv::Mat& OverlayImage, features* ftri,
                              bool& decision, bool is_calib, int frame_idx)
{
    (void)camera_info1;
    (void)is_calib;     // teaching and inspecting run the same inference
    (void)frame_idx;

    if (ftri == nullptr) {
        decision = false;
        return -1.0;
    }
    if (_img.empty())
        return fail(ftri, decision, OverlayImage, "Segmentation", "empty frame");
    ensure_overlay_color(_img, OverlayImage);
    const auto feature_started = std::chrono::steady_clock::now();
    double model_ms = 0;

    const FixtureTransform t = fixture_binding::transformOf(ftri);

    /*
     * ---- Fixture ON but not located ----
     *
     * Inspecting the taught position would judge whatever happens to be there
     * as the part. No defectCount: the fixture feature already counted the
     * miss. With no fixture in the program at all, `t` is identity and the ROI
     * is used as drawn.
     */
    if (ftri->use_fixture && !ftri->fixture_found &&
        fixture_binding::boundFixtureExists(ftri)) {
        ftri->result = QStringLiteral("Fixture not located - not inspected");
        noteReason(ftri, ftri->result);
        set_value(ftri, -1.0);
        ftri->decision = false;
        decision = false;
        if (!OverlayImage.empty())
            cv::putText(OverlayImage, ftri->result.toStdString(), cv::Point(25, 45),
                        cv::FONT_HERSHEY_SIMPLEX, 0.8, cv::Scalar(0, 0, 255), 2, cv::LINE_AA);
        return -1.0;
    }

    const std::string uploaded_path =
        ftri->sParam.size() > 4 ? ftri->sParam[4].trimmed().toStdString() : std::string();

    /*
     * The quantized copy, when the operator asked for one and it is valid.
     *
     * sParam[3] is "fp16", "int8" or empty. modelToRun gives back the
     * uploaded FP32 model unless the copy exists AND its sidecar still records
     * the SHA-256 of this exact file -- so a model retrained and re-uploaded
     * under the same name cannot go on being inspected with the old weights.
     * A missing or stale copy degrades to FP32 and says so in the log, which
     * is a slower inspection and never a wrong one.
     */
    const dl_quantize::Precision precision = dl_quantize::precisionFromName(
        ftri->sParam.size() > 3 ? ftri->sParam[3].trimmed().toStdString()
                                : std::string());
    const std::string model_path =
        dl_quantize::modelToRun(uploaded_path, precision);

    /*
     * WHICH ENGINE executes it: sParam[2], "openvino" or empty for ONNX
     * Runtime. Independent of the precision above - OpenVINO runs the
     * quantized copies too - and empty means ORT, so a program written before
     * this choice existed keeps the engine it has always run.
     */
    const Engine engine = engineFromName(
        ftri->sParam.size() > 2 ? ftri->sParam[2].trimmed().toStdString()
                                : std::string());
    std::string load_error;
    // "Use GPU" (bParam1) is on unless switched off; a feature saved before
    // the switch existed has no bParam and runs on the GPU when there is one.
    // "TensorRT FP16" (bParam2) is opt-in, so missing means off.
    Device device = Device::Cpu;
    if (ftri->bParam.empty() || ftri->bParam[0] != 0)
        device = ftri->bParam.size() > 1 && ftri->bParam[1] != 0 ? Device::TensorRtFp16
                                                                 : Device::Cuda;
    const std::shared_ptr<DNNModel> net =
        modelFor(model_path, device, engine, load_error, uploaded_path);
    if (!net)
        return fail(ftri, decision, OverlayImage, "Model : Not Loaded",
                    QString::fromStdString(load_error));

    // ---- The ROI's pixels, from where the part is now, upright ----
    PatchView patch;
    if (isIdentity(t) && rt.width >= 3 && rt.height >= 3 &&
        (rt & cv::Rect(0, 0, _img.cols, _img.rows)) == rt) {
        patch.image = _img(rt);
        patch.offset = rt.tl();
    } else {
        const cv::RotatedRect taught(
            cv::Point2f(rt.x + rt.width / 2.f, rt.y + rt.height / 2.f),
            cv::Size2f((float)rt.width, (float)rt.height), 0.f);
        patch.rectified =
            extractRectifiedPatchEx(_img, FixtureLocator::transformRotatedRect(t, taught));
        if (!patch.rectified->valid())
            return fail(ftri, decision, OverlayImage, "Segmentation",
                        QStringLiteral("ROI not usable - %1")
                            .arg(QString::fromStdString(patch.rectified->failReason)));
        patch.image = patch.rectified->image;
    }

    // Every class not ignored, with the output the operator gave it.
    std::vector<ClassRun> runs;
    /*
     * uploaded_path, not model_path: the table was written when the operator
     * uploaded the model and records THAT file's name. Comparing it against a
     * quantized copy's name would call the table stale and silently fall back
     * to "every class NOK", failing parts the operator had marked OK.
     */
    for (const model_classes::ClassInfo& info :
             classesFor(ftri, uploaded_path, *net))
        if (info.output != model_classes::Output::Ignore)
            runs.push_back({info, SegmentationResult()});
    const std::vector<cv::Rect> crops = cropsFor(*net, patch.image.size());

    try {
        const int conf_threshold = (int)cparam(ftri, 0, 60);
        const int min_area       = (int)cparam(ftri, 1, 20);
        const int threshold_val  = (int)cparam(ftri, 2, 30);
        const int offset_low     = (int)cparam(ftri, 3, 0);
        const int offset_high    = (int)cparam(ftri, 4, 0);

        for (const cv::Rect& crop : crops) {
            const Mat sel_roi_im = patch.image(crop);
            Rect bbox = Rect(0, 0, sel_roi_im.cols, sel_roi_im.rows);

            Mat mask;
            Mat sqaure_dl_img;
            if (net->do_preprocessing)
                sqaure_dl_img = apply_preprocessing(sel_roi_im, mask,
                                                    threshold_val, net->thresh_type,
                                                    offset_high, offset_low,
                                                    net->contIdx, net->isHollow,
                                                    net->fithull, net->withBackground,
                                                    bbox);
            else
                sqaure_dl_img = sel_roi_im;

            std::vector<ClassMask> masks;
            for (const ClassRun& run : runs)
                masks.push_back({run.info.id, Mat(), Mat()});

            std::string pred_error;
            double run_ms = 0;
            const int predicted = pred_segmentation_ort(sqaure_dl_img, *net, masks, bbox,
                                                        sel_roi_im.size(), net->do_preprocessing,
                                                        pred_error, &run_ms);
            model_ms += run_ms;
            if (predicted < 0)
                return fail(ftri, decision, OverlayImage, "Segmentation",
                            QStringLiteral("inference failed - %1")
                                .arg(QString::fromStdString(pred_error)));

            // A class the model does not have (a table for another model's
            // planes) comes back without a mask and is left out.
            for (size_t i = 0; i < runs.size(); ++i) {
                if (masks[i].mask.empty())
                    continue;
                SegmentationResult part;
                do_postprocessing_segmentation(masks[i].mask, masks[i].conf,
                                               min_area, conf_threshold, part);
                mergeInto(runs[i].result, part, crop.tl());
            }
        }
    } catch (const Ort::Exception& e) {
        // Nothing has been drawn or judged yet, so the frame can simply be
        // inspected again -- g_gpuFailed now sends it to the CPU.
        if (net->on_gpu && !g_gpuFailed.exchange(true)) {
            ort_device::setEngineStatus(
                model_path, ort_device::EngineStatus::State::Failed,
                isOutOfMemory(e.what())
                    ? "the GPU ran out of memory during inspection (it shares the board's "
                      "RAM), so models run on the CPU. Close programs on the board, such "
                      "as a browser, then restart the service"
                    : std::string("the GPU failed during inspection, so models run on "
                                  "the CPU until the service restarts - ") + e.what());
            qWarning().noquote() << "[segmentation] GPU inference failed, using the CPU"
                                    " until the service restarts:" << e.what();
            return dl_segmentation_caller(_img, rt, camera_info1, OverlayImage, ftri,
                                          decision, is_calib, frame_idx);
        }
        return fail(ftri, decision, OverlayImage, "Segmentation",
                    QStringLiteral("inference failed - %1").arg(e.what()));
    } catch (const cv::Exception& e) {
        return fail(ftri, decision, OverlayImage, "Segmentation",
                    QStringLiteral("OpenCV - %1").arg(e.what()));
    } catch (const std::exception& e) {
        return fail(ftri, decision, OverlayImage, "Segmentation",
                    QString::fromStdString(e.what()));
    }
    noteReason(ftri, QString());
    {
        std::string device;
        {
            std::lock_guard<std::mutex> lock(net->mtx);
            // The engine rides along with the device so that the log names
            // it, a change of engine resets the averages the same way a
            // change of device does, and the operator can tell from one line
            // which of the two is actually executing.
            device = net->device + std::string(" via ") + net->engine;
        }
        noteTiming(ftri, device, model_path, uploaded_path, precision, model_ms,
                   std::chrono::duration<double, std::milli>(
                       std::chrono::steady_clock::now() - feature_started).count());
    }

    // ---- Overlay: the donor's marks, mapped from the patch onto the frame ----
    // NOK in the donor's red, OK in green; each region named by its class.
    if (!OverlayImage.empty()) {
        const double fontScale = double(OverlayImage.cols) / 1024;
        const int fontthickness = std::max(1, int(double(OverlayImage.cols) / 409));
        const int lt = 2;
        const auto toFrame = [&patch](const cv::Point& p) {
            const cv::Point2f q = patch.mapToFrame(cv::Point2f((float)p.x, (float)p.y));
            return cv::Point(cvRound(q.x), cvRound(q.y));
        };

        // The roi.json rectangles the model ran on, when they are not simply
        // the whole ROI the host already outlines.
        const cv::Rect whole(0, 0, patch.image.cols, patch.image.rows);
        for (const cv::Rect& crop : crops) {
            if (crop == whole)
                continue;
            const cv::Point corners[4] = {crop.tl(), {crop.br().x, crop.y},
                                          crop.br(), {crop.x, crop.br().y}};
            for (int k = 0; k < 4; ++k)
                cv::line(OverlayImage, toFrame(corners[k]), toFrame(corners[(k + 1) % 4]),
                         cv::Scalar(255, 255, 0), 1);
        }

        double max_too_small = -1;
        double min_kept = -1;
        for (const ClassRun& run : runs) {
            const SegmentationResult& r = run.result;
            const bool nok = run.info.output == model_classes::Output::Nok;
            const Scalar colour = nok ? Scalar(0, 0, 255) : Scalar(0, 255, 0);

            vector<vector<Point>> drawn;
            drawn.reserve(r.defect_contours.size());
            for (const auto& contour : r.defect_contours) {
                vector<Point> mapped;
                mapped.reserve(contour.size());
                for (const Point& p : contour)
                    mapped.push_back(toFrame(p));
                drawn.push_back(std::move(mapped));
            }
            drawContours(OverlayImage, drawn, -1, colour, lt);

            for (size_t i = 0; i < r.defect_contours.size(); ++i) {
                if (!r.is_region[i])
                    continue;
                std::string label = run.info.name.toStdString();
                if (r.confidence[i] >= 0)
                    label += " C" + to_string(r.confidence[i]);
                putText(OverlayImage, label, toFrame(r.centroid[i]), FONT_HERSHEY_DUPLEX,
                        fontScale, colour, fontthickness);
            }

            max_too_small = std::max(max_too_small, r.max_area_less_than_min_area);
            if (r.min_area_greater_than_min_area >= 0 &&
                (min_kept < 0 || r.min_area_greater_than_min_area < min_kept))
                min_kept = r.min_area_greater_than_min_area;
        }

        putText(OverlayImage,
                "DL areas : " + to_string(int(max_too_small)) +
                    " : " + to_string(int(min_kept)),
                Point(100, 200), FONT_HERSHEY_DUPLEX, fontScale, Scalar(0, 255, 0),
                fontthickness);
    }

    // ---- Judge: the NOK region count against the feature's own Min/Max ----
    int count = 0;
    QStringList nokParts, okParts;
    for (const ClassRun& run : runs) {
        const int n = run.result.region_count;
        const bool nok = run.info.output == model_classes::Output::Nok;
        if (nok)
            count += n;
        if (n > 0)
            (nok ? nokParts : okParts) << QStringLiteral("%1 %2").arg(run.info.name).arg(n);
    }
    set_value(ftri, count);
    const double lo = ftri->min;
    const double hi = std::max(ftri->min, ftri->max);
    const bool ok = count >= lo && count <= hi;
    ftri->decision = ok;
    if (!ok) {
        decision = false;
        ftri->defectCount++;
    }
    ftri->result = QStringLiteral("%1 NOK region%2")
                       .arg(count)
                       .arg(count == 1 ? QString() : QStringLiteral("s"));
    if (!nokParts.isEmpty())
        ftri->result += QStringLiteral(" (%1)").arg(nokParts.join(QStringLiteral(", ")));
    if (!okParts.isEmpty())
        ftri->result += QStringLiteral("; OK: %1").arg(okParts.join(QStringLiteral(", ")));
    return count;
}

} // namespace ns_dl_nvidia_segmentation

// After xmlSnippet above: the constructor assigns to it, and objects in one
// translation unit are constructed in the order they are defined.
// VisionInspectionWizard: no static registration object -- nothing here reads
// vizbot's catalog; sv_deep_learning_tool.cpp calls the caller directly.
// static dl_nvidia_segmentation dl_nvidia_segmentation_dummy;
