#ifndef VIZBOT_VISION_DL_ORT_DEVICE_H
#define VIZBOT_VISION_DL_ORT_DEVICE_H

#pragma once

// ============================================================================
// OrtDevice - where an ONNX Runtime model runs: TensorRT, CUDA or the CPU.
// ----------------------------------------------------------------------------
// Shared by every deep-learning feature, on every board. Which providers exist
// is a property of the ONNX Runtime build, not of the code: the Jetson's build
// has CUDA and TensorRT, the Pi's is CPU-only. So the same calls give the GPU
// where there is one and change nothing where there is not -- a caller adds a
// provider only when available() says so, and keeps its CPU settings as the
// base the GPU providers sit on (nodes they cannot run fall back to them).
//
// Measured on the Jetson Orin Nano, 768x768 three-class segmentation model:
//
//   CPU (4 threads)        ~760 ms per frame
//   CUDA                    ~65 ms   loads in 0.2 s, full precision
//   TensorRT FP16           ~26 ms   engine build ~4 min, 3.6 s from cache
//
// The GPU there shares system RAM and cannot use swap: the CUDA arena grows
// only by what is asked for, and cuDNN picks algorithms by heuristic instead
// of trying each with a large workspace.
// ============================================================================

#include <onnxruntime_cxx_api.h>

#include <functional>
#include <string>
#include <utility>
#include <vector>

namespace ort_device {

enum class Provider { Cuda, TensorRt };

// Whether this ONNX Runtime build has the provider. Through the C API, so it
// is safe from a plugin's static constructor (the catalog XML depends on it).
bool available(Provider provider);

// Add CUDA to `options`. Throws Ort::Exception if it cannot be added.
void appendCuda(Ort::SessionOptions& options);

// Add TensorRT FP16, its engine cached in `cacheDir`, then CUDA for whatever
// TensorRT does not take. Building the engine happens when the session is
// created -- minutes for a large model -- unless the cache already holds it.
// Throws Ort::Exception if a provider cannot be added.
void appendTensorRtFp16(Ort::SessionOptions& options, const std::string& cacheDir);

// The engine cache folder for one model, created with mode 0700 (an engine is
// the model's weights in the clear). One folder per model CONTENT: TensorRT's
// own cache key comes from the graph, not the weights, so a retrained model
// with the same layers would otherwise load the old model's engine.
//
// Under $VIZBOT_TRT_CACHE_DIR, else $VIZBOT_DATA_ROOT/trt-cache, else
// trt-cache beside the model file. Empty if the folder cannot be made.
std::string engineCacheDir(const std::vector<unsigned char>& modelBytes,
                           const std::string& modelPath);

// What a model's TensorRT engine is doing, for the UI: published in the
// snapshot as "dl_engines", keyed by model file, and shown under the switch
// that asked for it. `seconds` is the time so far while Building/Loading, and
// what it took once Ready.
struct EngineStatus {
    enum class State { Building, Loading, Ready, Failed };
    State state = State::Building;
    std::string message;    // why, for Failed; empty otherwise
    double seconds = 0;
};
void setEngineStatus(const std::string& modelPath, EngineStatus::State state,
                     const std::string& message = std::string());
std::vector<std::pair<std::string, EngineStatus>> engineStatuses();
const char* stateName(EngineStatus::State state);   // "building", "loading", ...

// Whether `cacheDir` already holds an engine -- Loading rather than Building.
bool hasCachedEngine(const std::string& cacheDir);

// Run `fn` when the process starts exiting, before static objects created
// earlier are destroyed. For a GPU session held in a namespace-scope object:
// destroyed after the CUDA runtime has shut down, its cudaFree throws and the
// process aborts on every exit. Releasing it here instead leaks it to the OS.
void atExit(std::function<void()> fn);

} // namespace ort_device

#endif // VIZBOT_VISION_DL_ORT_DEVICE_H
