#include "OrtDevice.h"

#include <QByteArray>
#include <QCryptographicHash>
#include <QDir>
#include <QFile>
#include <QFileInfo>

#include <chrono>
#include <cstdlib>
#include <map>
#include <memory>
#include <mutex>

namespace ort_device {

namespace {

bool hasProvider(const char* name)
{
    const OrtApi* api = OrtGetApiBase()->GetApi(ORT_API_VERSION);
    if (!api)
        return false;
    char** names = nullptr;
    int count = 0;
    if (OrtStatus* status = api->GetAvailableProviders(&names, &count)) {
        api->ReleaseStatus(status);
        return false;
    }
    bool found = false;
    for (int i = 0; i < count; ++i)
        found = found || std::string(names[i]) == name;
    api->ReleaseAvailableProviders(names, count);
    return found;
}

QString cacheRoot(const std::string& modelPath)
{
    const QString explicitRoot = qEnvironmentVariable("VIZBOT_TRT_CACHE_DIR");
    if (!explicitRoot.isEmpty())
        return explicitRoot;
    const QString dataRoot = qEnvironmentVariable("VIZBOT_DATA_ROOT");
    if (!dataRoot.isEmpty())
        return QDir(dataRoot).filePath(QStringLiteral("trt-cache"));
    return QFileInfo(QString::fromStdString(modelPath)).dir().filePath(QStringLiteral("trt-cache"));
}

struct StatusEntry {
    EngineStatus::State state;
    std::string message;
    std::chrono::steady_clock::time_point started;
    double took = 0;
};
std::mutex g_statusMutex;
std::map<std::string, StatusEntry> g_statuses;

std::mutex g_exitMutex;
std::vector<std::function<void()>>& exitHandlers()
{
    static auto* handlers = new std::vector<std::function<void()>>;
    return *handlers;
}

} // namespace

bool available(Provider provider)
{
    static const bool cuda = hasProvider("CUDAExecutionProvider");
    static const bool tensorRt = hasProvider("TensorrtExecutionProvider");
    return provider == Provider::Cuda ? cuda : tensorRt;
}

void appendCuda(Ort::SessionOptions& options)
{
    const OrtApi& api = Ort::GetApi();
    OrtCUDAProviderOptionsV2* raw = nullptr;
    Ort::ThrowOnError(api.CreateCUDAProviderOptions(&raw));
    std::unique_ptr<OrtCUDAProviderOptionsV2, decltype(api.ReleaseCUDAProviderOptions)>
        cuda(raw, api.ReleaseCUDAProviderOptions);
    const char* keys[] = {"arena_extend_strategy", "cudnn_conv_algo_search"};
    const char* values[] = {"kSameAsRequested", "HEURISTIC"};
    Ort::ThrowOnError(api.UpdateCUDAProviderOptions(cuda.get(), keys, values, 2));
    options.AppendExecutionProvider_CUDA_V2(*cuda);
}

void appendTensorRtFp16(Ort::SessionOptions& options, const std::string& cacheDir)
{
    const OrtApi& api = Ort::GetApi();
    OrtTensorRTProviderOptionsV2* raw = nullptr;
    Ort::ThrowOnError(api.CreateTensorRTProviderOptions(&raw));
    std::unique_ptr<OrtTensorRTProviderOptionsV2, decltype(api.ReleaseTensorRTProviderOptions)>
        tensorRt(raw, api.ReleaseTensorRTProviderOptions);
    const char* keys[] = {"trt_fp16_enable", "trt_engine_cache_enable", "trt_engine_cache_path"};
    const char* values[] = {"1", "1", cacheDir.c_str()};
    Ort::ThrowOnError(api.UpdateTensorRTProviderOptions(tensorRt.get(), keys, values, 3));
    options.AppendExecutionProvider_TensorRT_V2(*tensorRt);
    appendCuda(options);
}

std::string engineCacheDir(const std::vector<unsigned char>& modelBytes,
                           const std::string& modelPath)
{
    // QByteArray::fromRawData wraps the bytes without copying and works on
    // Qt 5 and Qt 6 (QByteArrayView exists only in Qt 6).
    const QByteArray digest = QCryptographicHash::hash(
        QByteArray::fromRawData(reinterpret_cast<const char*>(modelBytes.data()),
                                static_cast<int>(modelBytes.size())),
        QCryptographicHash::Sha256).toHex().left(16);
    const QString root = cacheRoot(modelPath);
    const QString dir = QDir(root).filePath(QString::fromLatin1(digest));
    if (!QDir().mkpath(dir))
        return std::string();
    const auto ownerOnly = QFile::ReadOwner | QFile::WriteOwner | QFile::ExeOwner;
    QFile::setPermissions(root, ownerOnly);
    QFile::setPermissions(dir, ownerOnly);
    return dir.toStdString();
}

void setEngineStatus(const std::string& modelPath, EngineStatus::State state,
                     const std::string& message)
{
    using State = EngineStatus::State;
    const auto now = std::chrono::steady_clock::now();
    std::lock_guard<std::mutex> lock(g_statusMutex);
    StatusEntry& entry = g_statuses[modelPath];
    const bool starting = state == State::Building || state == State::Loading;
    if (starting)
        entry.started = now;
    else
        entry.took = std::chrono::duration<double>(now - entry.started).count();
    entry.state = state;
    entry.message = message;
}

std::vector<std::pair<std::string, EngineStatus>> engineStatuses()
{
    using State = EngineStatus::State;
    const auto now = std::chrono::steady_clock::now();
    std::vector<std::pair<std::string, EngineStatus>> out;
    std::lock_guard<std::mutex> lock(g_statusMutex);
    for (const auto& [path, entry] : g_statuses) {
        EngineStatus status;
        status.state = entry.state;
        status.message = entry.message;
        const bool running = entry.state == State::Building || entry.state == State::Loading;
        status.seconds = running
                             ? std::chrono::duration<double>(now - entry.started).count()
                             : entry.took;
        out.emplace_back(path, status);
    }
    return out;
}

const char* stateName(EngineStatus::State state)
{
    switch (state) {
    case EngineStatus::State::Building: return "building";
    case EngineStatus::State::Loading:  return "loading";
    case EngineStatus::State::Ready:    return "ready";
    case EngineStatus::State::Failed:   return "failed";
    }
    return "failed";
}

bool hasCachedEngine(const std::string& cacheDir)
{
    return !QDir(QString::fromStdString(cacheDir))
                .entryList({QStringLiteral("*.engine")}, QDir::Files)
                .isEmpty();
}

void atExit(std::function<void()> fn)
{
    std::lock_guard<std::mutex> lock(g_exitMutex);
    // Registered on first use, so it runs before the destructors of every
    // static constructed earlier -- which is every model holder there is.
    static const bool registered = [] {
        std::atexit([] {
            std::lock_guard<std::mutex> lock(g_exitMutex);
            for (auto& handler : exitHandlers())
                handler();
        });
        return true;
    }();
    (void)registered;
    exitHandlers().push_back(std::move(fn));
}

} // namespace ort_device
