#pragma once
/*
 * The input signature of an ONNX graph, read straight from the ModelProto
 * bytes.
 *
 * ONNX Runtime and OpenVINO can both be asked what shape and type a graph
 * wants. OpenCV dnn cannot: cv::dnn::Net exposes no input signature at all.
 * So for that engine the question is answered from the file instead, which is
 * cheaper and more honest than building a second session just to ask it.
 *
 * Only the fields needed to answer "is this a four-dimensional float input,
 * and how big" are decoded; everything else is skipped by wire type. Nothing
 * here throws, and a truncated, hostile or merely unexpected file comes back
 * with ok == false rather than reading past its buffer.
 */
#include <cstddef>
#include <string>
#include <vector>

namespace dl_onnx {

struct InputInfo {
    bool ok = false;               // a tensor input was found and decoded
    std::string name;
    int elem_type = 0;             // ONNX TensorProto::DataType; 1 is FLOAT
    std::vector<long long> dims;   // -1 for an axis the graph leaves free
};

// ONNX TensorProto::FLOAT.
constexpr int kFloat = 1;

/*
 * The first graph input that is not also an initializer - the one a caller
 * feeds. Expects PLAIN ModelProto bytes, which start 0x08: de-obfuscate a
 * stored model before handing it here.
 */
InputInfo firstInput(const unsigned char* bytes, std::size_t size);

}   // namespace dl_onnx
