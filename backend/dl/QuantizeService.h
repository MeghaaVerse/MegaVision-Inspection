#pragma once
// ============================================================================
// VisionInspectionWizard: vizbot's quantized-copy service, reduced to the part
// the plugins ask about.
// ----------------------------------------------------------------------------
// vizbot builds FP16 / INT8 copies of a model on the Raspberry Pi through a
// Python environment of its own (/var/lib/vizbot/quantize-venv). That is not
// part of this program, so no copy is ever built here and every feature runs
// exactly the model file the operator picked: modelToRun() hands the path back
// unchanged, which is what vizbot itself does when no copy was asked for.
// ============================================================================

#include <string>

namespace dl_quantize {

enum class Precision { None, Fp16, Int8 };

inline const char* precisionName(Precision precision)
{
    switch (precision) {
    case Precision::Fp16: return "fp16";
    case Precision::Int8: return "int8";
    case Precision::None: break;
    }
    return "";
}

inline Precision precisionFromName(const std::string& name)
{
    if (name == "fp16") return Precision::Fp16;
    if (name == "int8") return Precision::Int8;
    return Precision::None;
}

inline std::string modelToRun(const std::string& modelPath, Precision,
                              std::string* note = nullptr)
{
    if (note) note->clear();
    return modelPath;
}

} // namespace dl_quantize
