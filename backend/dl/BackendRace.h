#ifndef VIZBOT_VISION_DL_BACKEND_RACE_H
#define VIZBOT_VISION_DL_BACKEND_RACE_H

#pragma once

// ============================================================================
// BackendRace - which engine runs an ONNX model: OpenCV dnn or ONNX Runtime.
// ----------------------------------------------------------------------------
// One .onnx file, two engines that can both execute it, and no reliable way to
// tell from the file which will be quicker on this board. So the feature loads
// the model into both, times each one, and keeps the faster. The loser is
// released, so only one engine's memory is held per model.
//
// Which engine wins is a property of the FILE and the BOARD, not of the kind
// of model. The rule of thumb -- OpenCV dnn for FP32, ONNX Runtime for INT8
// and FP16 -- holds often enough to be worth stating and not often enough to
// hardcode: OpenCV dnn usually refuses a quantised QDQ graph outright, and
// ONNX Runtime on a CPU without native FP16 runs an FP16 graph through Cast
// nodes. Neither is a certainty, and the losing choice costs milliseconds on
// every frame for the life of the recipe, so the board decides by the clock.
//
// No numbers are quoted here on purpose: the answer depends on the model, the
// opset, the ONNX Runtime build and the board, and a figure measured on one
// Pi would be read as a promise on a Jetson. The timings this picked from are
// logged at every model load, which is the number that is actually true.
//
// What it replaces: classify chose by looking for "INT8" in the file NAME. A
// quantised model exported as "model.onnx" went to the engine that cannot run
// it, and an FP32 model named "INT8_backup.onnx" went to the one that can but
// need not. Anomaly detection had no choice to make -- it was ORT only.
//
// TIME ALONE DOES NOT DECIDE. Both engines run the same graph, so on the same
// input they must produce the same numbers; OpenCV dnn does not always reject
// an operator it mis-handles, and a wrong-but-fast answer is the one failure
// this must never reward. So the two outputs are compared first, and speed
// only chooses among engines that agreed. If they disagree, ONNX Runtime wins
// whatever the clock said, and the disagreement is logged.
//
// ONNX Runtime is the incumbent for that reason: it is what segmentation and
// anomaly detection have always used, it handles every precision, and it is
// the reference the agreement check is measured against. OpenCV dnn has to be
// clearly faster -- see kDisplaceMargin -- to take a model off it, because a
// few percent is not worth running on the engine with less road behind it.
// ============================================================================

#include <opencv2/core.hpp>

#include <functional>
#include <string>
#include <vector>

namespace dl_backend {

enum class Backend { None, Dnn, Ort, OpenVino };

// "OpenCV dnn", "ONNX Runtime", "OpenVINO", "none" -- for logs and the overlay.
const char* name(Backend backend);

/*
 * The engine a recipe ASKS for, from sParam[2].
 *
 * One vocabulary for all three DL features, so a program moved between them
 * means the same thing, and so the editor has one set of values to write.
 * Anything unrecognised -- including empty -- is Backend::None, which means
 * "no preference": the feature then does what it has always done, which is
 * race the engines where it raced them and use ONNX Runtime where it did not.
 * That is what keeps a recipe saved before this choice existed running
 * exactly as before.
 */
Backend requested(const std::string& name);

// The value `requested` reads back: "dnn", "ort", "openvino", or "" for None.
const char* slug(Backend backend);

// How much faster OpenCV dnn must be, as a fraction, to displace ONNX Runtime.
inline constexpr double kDisplaceMargin = 0.10;

// How far two engines' outputs may differ on the same input and still count as
// the same answer. Absolute, on scores that are probabilities or normalised
// anomaly values. Kernel order and FMA give differences around 1e-4; a
// mis-parsed graph gives tenths.
inline constexpr float kAgreeTolerance = 0.02f;

// One engine's attempt at a model.
struct Candidate {
    Backend backend = Backend::None;
    bool loaded = false;            // false: loadError says why
    std::string loadError;
    double ms = -1.0;               // median latency; <0 means it never ran
    std::string runError;
    std::vector<float> probe;       // what it produced on the probe input
};

struct Choice {
    Backend backend = Backend::None;    // None: no engine can run this model
    double dnnMs = -1.0;
    double ortMs = -1.0;
    double ovMs = -1.0;                 // <0 when OpenVINO was not in the race
    bool agreed = true;                 // false: the engines disagreed
    float maxDiff = 0.0f;
    std::string reason;                 // one line, for the journal and the UI
};

// The median wall-clock milliseconds of `run`, over at most `maxReps` timed
// passes after `warmup` discarded ones. Stops early once the timed passes have
// taken `budgetMs` between them and at least three samples are in, so a slow
// model does not turn a model load into a minute of benchmarking.
//
// Returns -1 and fills `error` if `run` throws: an engine that cannot execute
// the graph is out of the race, not a crash.
double medianMs(const std::function<void()>& run,
                int maxReps = 5,
                int warmup = 1,
                double budgetMs = 1500.0,
                std::string* error = nullptr);

// A deterministic probe image -- the same pixels on every call and every board.
//
// Not zeros: a graph that is mis-parsed, or one whose quantisation has
// collapsed, still answers an all-zero input the same way the correct graph
// does, so agreement on zeros proves nothing. Pseudo-random pixels from a
// fixed seed exercise the real arithmetic and keep the comparison repeatable.
cv::Mat probeImage(int size, int channels);

// Whether two engines gave the same answer. False if the sizes differ at all.
// `maxDiff`, when given, receives the largest absolute difference.
bool outputsAgree(const std::vector<float>& a,
                  const std::vector<float>& b,
                  float tol = kAgreeTolerance,
                  float* maxDiff = nullptr);

// Pick the engine. See the header comment for the rules; in short: an engine
// that could not load or could not run is out, disagreement hands it to ONNX
// Runtime, and otherwise the faster one wins with OpenCV dnn needing `margin`.
//
// Backend::None means NO engine can run this model, which the caller must
// treat as "not inspected" -- a FAIL, never a pass.
Choice decide(const Candidate& dnn,
              const Candidate& ort,
              float tol = kAgreeTolerance,
              double margin = kDisplaceMargin);

/*
 * The same decision with OpenVINO in the race as well.
 *
 * The rules do not change, and ONNX Runtime stays the reference: a candidate
 * whose numbers do not match ORT's is out whatever the clock said, because a
 * wrong-but-fast answer is the one failure this must never reward. Among the
 * engines that agreed, the fastest wins; displacing ORT still needs `margin`,
 * since a few percent is not worth leaving the engine with the most road
 * behind it.
 *
 * OpenVINO is held to the same bar as OpenCV dnn rather than trusted for
 * being newer. Measured on this hardware it returns identical pixels on an
 * unquantized model, which is a reason to offer it, not a reason to skip the
 * check -- the check is what would catch the day that stops being true.
 */
Choice decide(const Candidate& dnn,
              const Candidate& ort,
              const Candidate& openvino,
              float tol = kAgreeTolerance,
              double margin = kDisplaceMargin);

} // namespace dl_backend

#endif // VIZBOT_VISION_DL_BACKEND_RACE_H
