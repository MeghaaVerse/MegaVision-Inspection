#ifndef VIZBOT_VISION_DL_OPENVINO_ENGINE_H
#define VIZBOT_VISION_DL_OPENVINO_ENGINE_H

#pragma once

// ============================================================================
// OpenvinoEngine - one OpenVINO CPU session, shared by every DL feature.
// ----------------------------------------------------------------------------
// Segmentation grew its own ov::Core / ov::CompiledModel / ov::InferRequest
// trio inside the plugin. Classification and anomaly detection need exactly
// the same three, so this is that code lifted out rather than copied twice.
//
// The OpenVINO headers stay INSIDE the .cpp. Session is opaque here, so a
// plugin that holds one does not drag ov/*.hpp into its own translation unit
// and does not have to be rebuilt when the OpenVINO include path moves. It is
// also why this compiles with and without VIZBOT_WITH_OPENVINO: without it,
// load() fails with a reason and nothing else in a plugin has to change.
//
// FROM BYTES, NEVER A PATH. Stored models carry +195 on every byte and a
// plain copy of a customer's weights must not reach the disk, so callers
// de-obfuscate into memory and hand the buffer over. Verified on this hardware
// that read_model from a buffer gives output identical to the same file on
// disk, to the last bit.
//
// NOT THREAD-SAFE. ov::InferRequest cannot be driven from two threads at once;
// every caller already serialises inference behind its own model mutex, which
// is what the ONNX Runtime path relies on too.
// ============================================================================

#include <cstddef>
#include <memory>
#include <string>
#include <vector>

namespace dl_openvino {

/**
 * Whether this binary was built against an OpenVINO runtime at all.
 *
 * DEFINED IN THE .cpp, deliberately, and not constexpr. As a header function
 * reading VIZBOT_WITH_OPENVINO it answered per translation unit, and the
 * define is set on a LIST OF FILES rather than on the target (see
 * CMakeLists.txt: on the target it would recompile every source whenever
 * OpenVINO is toggled). Every caller not on that list therefore asked "is
 * OpenVINO in this build?" and was told no: classification and anomaly
 * detection never entered OpenVINO in their engine race, so choosing it for
 * them changed the recipe and nothing else, silently. The .cpp IS on the
 * list, so one answer now serves everyone and a fourth feature needs no
 * CMake change -- which is what the comment there already promised.
 */
bool builtIn();

/** One compiled model and the request that runs it. Defined in the .cpp. */
struct Session;

/**
 * Compile a PLAIN ONNX ModelProto for the CPU.
 *
 * `bytes` must already be de-obfuscated - this does not guess. `threads` is
 * the inference thread count; <= 0 leaves OpenVINO's own default alone.
 *
 * Returns null and fills `error` when the build has no OpenVINO, when the
 * bytes are not a model, or when the graph has an operator the ARM plugin
 * cannot run. A null return is never fatal to the caller: it means "this
 * engine cannot have the model", which the feature reports and degrades from.
 */
std::shared_ptr<Session> load(const std::string& bytes, int threads,
                              std::string& error);

/** One output tensor of a finished inference. `data` is owned by Result::hold. */
struct Tensor {
    std::string name;
    std::vector<int64_t> shape;
    const float* data = nullptr;
    std::size_t count = 0;
};

/**
 * What one inference produced.
 *
 * `hold` owns the OpenVINO tensors the Tensor::data pointers refer to, so a
 * Result must outlive every read of them. Dropping it frees the output.
 */
struct Result {
    bool ok = false;
    std::string error;
    std::vector<Tensor> outputs;
    std::shared_ptr<void> hold;
};

/**
 * Run the model once on `blob`, which must hold the product of `inputShape`
 * floats laid out NCHW. Every output is returned, in the graph's own order,
 * because anomaly detection reads several and segmentation reads the first.
 *
 * A non-float output is an error rather than a reinterpretation: the callers
 * all read float, and quietly handing them other bytes would be a wrong
 * answer rather than a missing one.
 */
Result infer(Session& session, const float* blob,
             const std::vector<int64_t>& inputShape);

/** The graph's declared input shape; dynamic axes come back as -1. */
std::vector<int64_t> inputShape(const Session& session);

/** The graph's output names, in order. */
std::vector<std::string> outputNames(const Session& session);

/**
 * What the plugin actually compiled to - "f16" on a board whose OpenVINO
 * defaults to half precision, "f32" elsewhere.
 *
 * Worth reporting rather than assuming: on a Compute Module 5 the CPU plugin
 * reports FP16 among its capabilities and runs an FP32 file through f16
 * kernels, which is why an FP32 and an FP16 copy of one model time the same
 * there and why a log line saying "FP32" would be describing the file rather
 * than the arithmetic.
 */
std::string compiledPrecision(const Session& session);

} // namespace dl_openvino

#endif // VIZBOT_VISION_DL_OPENVINO_ENGINE_H
