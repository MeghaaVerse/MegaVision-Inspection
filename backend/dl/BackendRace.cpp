#include "BackendRace.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <limits>

namespace dl_backend {

const char* name(Backend backend)
{
    switch (backend) {
    case Backend::Dnn: return "OpenCV dnn";
    case Backend::Ort: return "ONNX Runtime";
    case Backend::OpenVino: return "OpenVINO";
    case Backend::None: break;
    }
    return "none";
}

Backend requested(const std::string& name)
{
    if (name == "dnn") return Backend::Dnn;
    if (name == "ort") return Backend::Ort;
    if (name == "openvino") return Backend::OpenVino;
    return Backend::None;
}

const char* slug(Backend backend)
{
    switch (backend) {
    case Backend::Dnn: return "dnn";
    case Backend::Ort: return "ort";
    case Backend::OpenVino: return "openvino";
    case Backend::None: break;
    }
    return "";
}

double medianMs(const std::function<void()>& run,
                int maxReps,
                int warmup,
                double budgetMs,
                std::string* error)
{
    if (error) error->clear();
    if (!run) {
        if (error) *error = "no inference to run";
        return -1.0;
    }

    const auto once = [&run](std::string* err) -> double {
        const auto start = std::chrono::steady_clock::now();
        try {
            run();
        } catch (const std::exception& e) {
            if (err) *err = e.what();
            return -1.0;
        } catch (...) {
            if (err) *err = "unknown error";
            return -1.0;
        }
        const auto end = std::chrono::steady_clock::now();
        return std::chrono::duration<double, std::milli>(end - start).count();
    };

    // Warmup. A failure here is the engine refusing the graph, which is the
    // common case for OpenCV dnn on a quantised model and is not an error.
    for (int i = 0; i < warmup; ++i)
        if (once(error) < 0.0)
            return -1.0;

    std::vector<double> samples;
    double spent = 0.0;
    const int reps = std::max(1, maxReps);
    for (int i = 0; i < reps; ++i) {
        const double ms = once(error);
        if (ms < 0.0)
            return -1.0;
        samples.push_back(ms);
        spent += ms;
        // Three samples is enough for a median; past the budget, stop paying
        // for more of them.
        if (samples.size() >= 3 && spent >= budgetMs)
            break;
    }

    if (samples.empty()) {
        if (error && error->empty()) *error = "no timed pass completed";
        return -1.0;
    }

    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

cv::Mat probeImage(int size, int channels)
{
    const int s = std::max(1, size);
    const int c = (channels == 1) ? 1 : 3;
    cv::Mat img(s, s, c == 1 ? CV_8UC1 : CV_8UC3);

    /*
     * Filled by hand rather than cv::randu with a seeded RNG: OpenCV's
     * theRNG() is per thread and shared with whatever else drew from it, so
     * the "same" probe would differ between the two engines' turns and the
     * agreement check would compare different inputs.
     */
    uint32_t state = 0x9E3779B9u;
    uint8_t* p = img.data;
    const size_t n = img.total() * img.elemSize();
    for (size_t i = 0; i < n; ++i) {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        p[i] = static_cast<uint8_t>(state >> 24);
    }
    return img;
}

bool outputsAgree(const std::vector<float>& a,
                  const std::vector<float>& b,
                  float tol,
                  float* maxDiff)
{
    if (maxDiff) *maxDiff = 0.0f;
    if (a.empty() || b.empty())
        return false;                   // nothing to compare is not agreement
    if (a.size() != b.size())
        return false;                   // different shapes are different answers

    float worst = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        const float x = a[i], y = b[i];
        // A NaN from either engine is a broken graph, never a match.
        if (std::isnan(x) || std::isnan(y)) {
            if (maxDiff) *maxDiff = std::numeric_limits<float>::infinity();
            return false;
        }
        worst = std::max(worst, std::fabs(x - y));
    }
    if (maxDiff) *maxDiff = worst;
    return worst <= tol;
}

namespace {

bool ran(const Candidate& c) { return c.loaded && c.ms >= 0.0; }

std::string why(const Candidate& c)
{
    if (!c.loaded)
        return c.loadError.empty() ? std::string("would not load") : c.loadError;
    if (c.ms < 0.0)
        return c.runError.empty() ? std::string("would not run") : c.runError;
    return std::string();
}

char* fmt(char* buf, size_t n, const char* f, double a, double b)
{
    std::snprintf(buf, n, f, a, b);
    return buf;
}

} // namespace

Choice decide(const Candidate& dnn, const Candidate& ort, float tol, double margin)
{
    Choice out;
    out.dnnMs = ran(dnn) ? dnn.ms : -1.0;
    out.ortMs = ran(ort) ? ort.ms : -1.0;

    const bool haveDnn = ran(dnn);
    const bool haveOrt = ran(ort);

    if (!haveDnn && !haveOrt) {
        out.backend = Backend::None;
        out.reason = "neither engine can run this model - OpenCV dnn: " + why(dnn)
                   + "; ONNX Runtime: " + why(ort);
        return out;
    }

    if (haveOrt && !haveDnn) {
        out.backend = Backend::Ort;
        out.reason = "ONNX Runtime, the only engine that ran it (OpenCV dnn: "
                   + why(dnn) + ")";
        return out;
    }

    if (haveDnn && !haveOrt) {
        /*
         * OpenCV dnn alone. Nothing cross-checked its numbers, so this is the
         * one path where a mis-parsed graph could go unnoticed; it is still
         * better than refusing to inspect, and the log says so.
         */
        out.backend = Backend::Dnn;
        out.reason = "OpenCV dnn, the only engine that ran it, so its output "
                     "was not cross-checked (ONNX Runtime: " + why(ort) + ")";
        return out;
    }

    // Both ran. Agreement first, speed second.
    out.agreed = outputsAgree(dnn.probe, ort.probe, tol, &out.maxDiff);
    char buf[160];

    if (!out.agreed) {
        out.backend = Backend::Ort;
        const size_t na = dnn.probe.size(), nb = ort.probe.size();
        if (na != nb) {
            std::snprintf(buf, sizeof buf,
                          "the engines returned different shapes (%zu vs %zu values)", na, nb);
        } else {
            std::snprintf(buf, sizeof buf,
                          "the engines disagree by %.3f, over the %.3f allowed",
                          double(out.maxDiff), double(tol));
        }
        out.reason = std::string("ONNX Runtime: ") + buf
                   + " - OpenCV dnn is not trusted on this model whatever its speed";
        return out;
    }

    // dnn must be clearly faster to take the model off the incumbent.
    if (dnn.ms < ort.ms * (1.0 - margin)) {
        out.backend = Backend::Dnn;
        out.reason = std::string("OpenCV dnn, faster and in agreement - ")
                   + fmt(buf, sizeof buf, "%.2f ms against %.2f ms", dnn.ms, ort.ms);
    } else {
        out.backend = Backend::Ort;
        out.reason = std::string("ONNX Runtime, in agreement - ")
                   + fmt(buf, sizeof buf, "%.2f ms against OpenCV dnn's %.2f ms",
                         ort.ms, dnn.ms);
    }
    return out;
}

Choice decide(const Candidate& dnn, const Candidate& ort,
              const Candidate& openvino, float tol, double margin)
{
    /*
     * With no OpenVINO candidate at all this IS the two-engine race, so it
     * defers rather than reimplementing it - one set of reason strings for
     * the common case, and no second copy of the margin rule to drift.
     */
    if (openvino.backend == Backend::None && !openvino.loaded &&
        openvino.loadError.empty() && openvino.runError.empty()) {
        Choice out = decide(dnn, ort, tol, margin);
        return out;
    }

    Choice out;
    out.dnnMs = ran(dnn) ? dnn.ms : -1.0;
    out.ortMs = ran(ort) ? ort.ms : -1.0;
    out.ovMs = ran(openvino) ? openvino.ms : -1.0;

    char buf[160];

    if (!ran(dnn) && !ran(ort) && !ran(openvino)) {
        out.backend = Backend::None;
        out.reason = "no engine can run this model - OpenCV dnn: " + why(dnn)
                   + "; ONNX Runtime: " + why(ort)
                   + "; OpenVINO: " + why(openvino);
        return out;
    }

    /*
     * ONNX Runtime is the reference every other engine is checked against, so
     * without it nothing can be cross-checked. The survivors still inspect -
     * refusing to look at the part would be worse - but the log says the
     * numbers stand unverified, which is the one thing a reader must know.
     */
    if (!ran(ort)) {
        const bool haveOv = ran(openvino);
        const bool haveDnn = ran(dnn);
        if (haveOv && (!haveDnn || openvino.ms <= dnn.ms)) {
            out.backend = Backend::OpenVino;
            out.reason = "OpenVINO, with no ONNX Runtime to cross-check it, so "
                         "its output was not verified (ONNX Runtime: "
                       + why(ort) + ")";
        } else {
            out.backend = Backend::Dnn;
            out.reason = "OpenCV dnn, with no ONNX Runtime to cross-check it, so "
                         "its output was not verified (ONNX Runtime: "
                       + why(ort) + ")";
        }
        return out;
    }

    /*
     * Agreement against ONNX Runtime first, for each challenger separately: a
     * graph one engine mis-parses is not evidence against the other.
     */
    float dnnDiff = 0.0f, ovDiff = 0.0f;
    const bool dnnAgrees = ran(dnn) &&
                           outputsAgree(dnn.probe, ort.probe, tol, &dnnDiff);
    const bool ovAgrees = ran(openvino) &&
                          outputsAgree(openvino.probe, ort.probe, tol, &ovDiff);

    out.agreed = (!ran(dnn) || dnnAgrees) && (!ran(openvino) || ovAgrees);
    out.maxDiff = std::max(ran(dnn) ? dnnDiff : 0.0f,
                           ran(openvino) ? ovDiff : 0.0f);

    // The incumbent's time to beat, and by how much.
    const double bar = ort.ms * (1.0 - margin);
    const bool dnnEligible = dnnAgrees && dnn.ms < bar;
    const bool ovEligible = ovAgrees && openvino.ms < bar;

    if (ovEligible && (!dnnEligible || openvino.ms <= dnn.ms)) {
        out.backend = Backend::OpenVino;
        out.reason = std::string("OpenVINO, fastest of the engines that agreed - ")
                   + fmt(buf, sizeof buf, "%.2f ms against ONNX Runtime's %.2f ms",
                         openvino.ms, ort.ms);
    } else if (dnnEligible) {
        out.backend = Backend::Dnn;
        out.reason = std::string("OpenCV dnn, fastest of the engines that agreed - ")
                   + fmt(buf, sizeof buf, "%.2f ms against ONNX Runtime's %.2f ms",
                         dnn.ms, ort.ms);
    } else {
        out.backend = Backend::Ort;
        out.reason = std::string("ONNX Runtime - ")
                   + fmt(buf, sizeof buf, "%.2f ms, against OpenVINO's %.2f ms",
                         ort.ms, out.ovMs);
    }

    /*
     * A disagreement is named even when the winner was chosen on speed, so a
     * mis-parsing engine is visible in the journal rather than only implied by
     * its absence.
     */
    if (ran(dnn) && !dnnAgrees) {
        std::snprintf(buf, sizeof buf,
                      " [OpenCV dnn disagreed by %.3f, over the %.3f allowed, "
                      "and is not trusted on this model]",
                      double(dnnDiff), double(tol));
        out.reason += buf;
    }
    if (ran(openvino) && !ovAgrees) {
        std::snprintf(buf, sizeof buf,
                      " [OpenVINO disagreed by %.3f, over the %.3f allowed, "
                      "and is not trusted on this model]",
                      double(ovDiff), double(tol));
        out.reason += buf;
    }
    return out;
}

} // namespace dl_backend
