#ifndef VIZBOT_VISION_DL_ENGINE_CATALOG_H
#define VIZBOT_VISION_DL_ENGINE_CATALOG_H

#pragma once

// ============================================================================
// EngineCatalog - the one line a DL plugin adds to offer an engine choice.
// ----------------------------------------------------------------------------
// A feature that names its model kind here gets the engine dropdown in the
// editor. One attribute, injected in one place, so segmentation,
// classification and anomaly detection cannot drift apart in how they declare
// it -- which is what happened to the model-upload help text.
//
// UNCONDITIONAL, unlike the quantize switch. That one is Pi-only because a
// CPU INT8 copy is pointless on a Jetson that has TensorRT. An engine choice
// is not: OpenCV dnn and ONNX Runtime are in every build, so the dropdown
// always has something to choose between. Whether OPENVINO is offered is a
// separate question the UI answers from the snapshot's `dl_openvino`, because
// that depends on how the binary was built, not on which board it runs.
// ============================================================================

#include <cstddef>
#include <string>

namespace dl_engine_catalog {

/*
 * `Engines="<kind>"` on the feature element. `kind` is the model kind, which
 * is what the log prints when it names the engine a feature settled on.
 *
 * Anchored on sParam1="" because every DL feature's snippet has exactly one,
 * and because inserting before the first sParam keeps the engine slot next to
 * the model path slot it belongs with. A snippet without the anchor is
 * returned unchanged rather than mangled: the feature then simply has no
 * engine control, which is visible in the editor and harmless at runtime.
 */
inline std::string with_engine_switch(std::string xml, const char* kind)
{
    const std::string anchor = "sParam1=\"\"";
    const std::size_t at = xml.find(anchor);
    if (at != std::string::npos)
        xml.insert(at, std::string("Engines=\"") + kind + "\"\n  ");
    return xml;
}

/*
 * `Quantize="<kind>"` on the feature element, where a quantized copy is the
 * right answer.
 *
 * PI ONLY, unlike the engine switch above. The Pi runs these models on four
 * CPU cores, so a smaller model is the only way to make one faster. A Jetson
 * already has TensorRT FP16 built from the FP32 model on the GPU, and an ONNX
 * Runtime CPU INT8 copy there would be slower than either while taking
 * minutes to produce -- so the control appears where it helps instead of
 * everywhere, disappointing on one of them.
 *
 * The attribute's VALUE is the model kind. The quantizer passes it as
 * --model_type (tools/quantize/quantize_model.py), which decides which
 * operators are left in FP32, and the editor shows the controls for any
 * feature that declares it (webui/src/features/quantize.ts gates on the
 * attribute alone, not on a list of feature names). So naming the kind here
 * is all a plugin has to do to join in.
 *
 * READING VIZBOT_RPI FROM A HEADER IS SAFE, which is not true of every
 * define: CMake sets this one on the whole target
 * (target_compile_definitions(vizbot PRIVATE VIZBOT_RPI)), so every
 * translation unit sees the same answer. VIZBOT_WITH_OPENVINO is set on a
 * LIST OF FILES instead, and a header function reading that one answered
 * differently per file -- dl_openvino::builtIn was exactly that bug, and it
 * silently cost classification its OpenVINO engine.
 */
inline std::string with_quantize_switch(std::string xml, const char* kind)
{
#ifdef VIZBOT_RPI
    const std::string anchor = "sParam1=\"\"";
    const std::size_t at = xml.find(anchor);
    if (at != std::string::npos)
        xml.insert(at, std::string("Quantize=\"") + kind + "\"\n  ");
#else
    (void)kind;
#endif
    return xml;
}

} // namespace dl_engine_catalog

#endif // VIZBOT_VISION_DL_ENGINE_CATALOG_H
