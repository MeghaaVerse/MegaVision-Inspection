#include <cstdint>
#include "OpenvinoEngine.h"

#ifdef VIZBOT_WITH_OPENVINO
#include <openvino/openvino.hpp>
#endif

#include <numeric>

namespace dl_openvino {

bool builtIn()
{
#ifdef VIZBOT_WITH_OPENVINO
    return true;
#else
    return false;
#endif
}

#ifdef VIZBOT_WITH_OPENVINO

/*
 * One Core per session rather than one shared static.
 *
 * A shared Core would be the smaller object, but it is also shared mutable
 * state reached from every feature's load path, and those run on their own
 * threads. The Core is constructed once per model load - not per frame - so
 * the cost lands where a model is already being parsed and compiled.
 */
struct Session {
    ov::Core core;
    ov::CompiledModel compiled;
    ov::InferRequest request;
    std::vector<std::string> outputs;
};

std::shared_ptr<Session> load(const std::string& bytes, int threads,
                              std::string& error)
{
    if (bytes.empty()) {
        error = "the model is empty";
        return nullptr;
    }
    /*
     * A plain ModelProto starts 0x08. Checked here only to turn "OpenVINO
     * could not parse this" into a reason a caller can print: an obfuscated
     * buffer means the caller forgot to de-obfuscate, which is a bug in the
     * caller rather than a broken model.
     */
    if (static_cast<unsigned char>(bytes[0]) != 0x08) {
        error = "the model bytes are not a plain ONNX graph - de-obfuscate "
                "before handing them to OpenVINO";
        return nullptr;
    }
    try {
        auto session = std::make_shared<Session>();
        std::shared_ptr<ov::Model> parsed =
            session->core.read_model(bytes, ov::Tensor());

        ov::AnyMap options{{ov::num_streams.name(), 1}};
        if (threads > 0)
            options[ov::inference_num_threads.name()] = threads;
        session->compiled = session->core.compile_model(parsed, "CPU", options);
        session->request = session->compiled.create_infer_request();

        for (const auto& out : session->compiled.outputs()) {
            std::string name;
            try {
                name = out.get_any_name();
            } catch (const std::exception&) {
                // An output with no name is still an output; index order is
                // what the callers key on.
                name = "output" + std::to_string(session->outputs.size());
            }
            session->outputs.push_back(name);
        }
        return session;
    } catch (const std::exception& e) {
        error = e.what();
        return nullptr;
    }
}

Result infer(Session& session, const float* blob,
             const std::vector<int64_t>& inputShape)
{
    Result out;
    if (!blob) {
        out.error = "no input";
        return out;
    }
    try {
        const ov::Shape shape(inputShape.begin(), inputShape.end());
        /*
         * const_cast: ov::Tensor's wrapping constructor wants a mutable
         * pointer because a tensor can be written through. This one is only
         * ever read - OpenVINO copies it into the graph's own input.
         */
        session.request.set_input_tensor(
            ov::Tensor(ov::element::f32, shape, const_cast<float*>(blob)));
        session.request.infer();

        /*
         * Every output tensor is taken out and held in one vector, which the
         * Result owns. Taking them one at a time and letting each go would
         * free the data the caller is about to read.
         */
        auto held = std::make_shared<std::vector<ov::Tensor>>();
        held->reserve(session.compiled.outputs().size());
        for (std::size_t i = 0; i < session.compiled.outputs().size(); ++i)
            held->push_back(session.request.get_output_tensor(i));

        for (std::size_t i = 0; i < held->size(); ++i) {
            /*
             * A non-float output is converted VALUE BY VALUE, never
             * reinterpreted. Anomaly models (anomalib) export a boolean label
             * and mask beside the float map and score; refusing the whole
             * result over those made OpenVINO fail every anomaly model, so a
             * feature set to OpenVINO always ran ONNX Runtime. The outputs
             * stay in the graph's order, because the callers pick the map by
             * the index ONNX Runtime found.
             */
            if ((*held)[i].get_element_type() != ov::element::f32) {
                const ov::Tensor& raw = (*held)[i];
                ov::Tensor converted(ov::element::f32, raw.get_shape());
                float* dst = converted.data<float>();
                const std::size_t n = raw.get_size();
                const ov::element::Type type = raw.get_element_type();
                const auto copy = [&](auto tag) {
                    using T = decltype(tag);
                    const T* src = raw.data<const T>();
                    for (std::size_t k = 0; k < n; ++k) dst[k] = static_cast<float>(src[k]);
                };
                if      (type == ov::element::boolean) copy(char());
                else if (type == ov::element::u8)      copy(std::uint8_t());
                else if (type == ov::element::i8)      copy(std::int8_t());
                else if (type == ov::element::i32)     copy(std::int32_t());
                else if (type == ov::element::i64)     copy(std::int64_t());
                else if (type == ov::element::f64)     copy(double());
                else if (type == ov::element::f16)     copy(ov::float16());
                else {
                    out.error = "model output " + std::to_string(i) + " is " +
                                type.get_type_name() + ", which is not read here";
                    return out;
                }
                (*held)[i] = converted;
            }
            const ov::Tensor& tensor = (*held)[i];
            Tensor t;
            t.name = i < session.outputs.size() ? session.outputs[i]
                                                : std::string();
            const ov::Shape got = tensor.get_shape();
            t.shape.assign(got.begin(), got.end());
            t.data = tensor.data<const float>();
            t.count = tensor.get_size();
            out.outputs.push_back(std::move(t));
        }
        out.hold = std::move(held);
        out.ok = !out.outputs.empty();
        if (!out.ok)
            out.error = "model returned no output";
        return out;
    } catch (const std::exception& e) {
        out.error = e.what();
        return out;
    }
}

std::vector<int64_t> inputShape(const Session& session)
{
    std::vector<int64_t> out;
    try {
        const ov::PartialShape shape =
            session.compiled.input(0).get_partial_shape();
        for (const auto& dim : shape)
            out.push_back(dim.is_static() ? int64_t(dim.get_length())
                                          : int64_t(-1));
    } catch (const std::exception&) {
    }
    return out;
}

std::vector<std::string> outputNames(const Session& session)
{
    return session.outputs;
}

std::string compiledPrecision(const Session& session)
{
    try {
        // get_type_name() ("f32", "f16", ...) exists in every OpenVINO 2022+;
        // element::Type::to_string() only from 2023.
        return session.compiled.get_property(ov::hint::inference_precision)
            .get_type_name();
    } catch (const std::exception&) {
        return std::string();
    }
}

#else  // !VIZBOT_WITH_OPENVINO

/*
 * Without the runtime the type still has to be complete enough for a
 * shared_ptr<Session> member to be destructible. Nothing constructs one.
 */
struct Session {};

std::shared_ptr<Session> load(const std::string&, int, std::string& error)
{
    error = "this build has no OpenVINO";
    return nullptr;
}

Result infer(Session&, const float*, const std::vector<int64_t>&)
{
    Result out;
    out.error = "this build has no OpenVINO";
    return out;
}

std::vector<int64_t> inputShape(const Session&) { return {}; }
std::vector<std::string> outputNames(const Session&) { return {}; }
std::string compiledPrecision(const Session&) { return std::string(); }

#endif // VIZBOT_WITH_OPENVINO

} // namespace dl_openvino
