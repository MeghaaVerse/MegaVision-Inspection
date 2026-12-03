#include "OnnxShape.h"

#include <algorithm>
#include <cstdint>

namespace dl_onnx {
namespace {

/*
 * Just enough of the protobuf wire format to walk a ModelProto: varints,
 * length-delimited payloads, and skipping everything else by wire type. Every
 * read is bounded by the buffer the Reader was handed, so a length that runs
 * off the end stops the walk instead of reading past it.
 */
class Reader
{
public:
    Reader() = default;
    Reader(const unsigned char* begin, const unsigned char* end)
        : p_(begin), end_(end) {}

    bool varint(std::uint64_t& out)
    {
        std::uint64_t value = 0;
        int shift = 0;
        while (p_ < end_) {
            const unsigned char byte = *p_++;
            if (shift > 63)
                return false;   // more than ten bytes: not a varint
            value |= static_cast<std::uint64_t>(byte & 0x7f) << shift;
            if ((byte & 0x80) == 0) {
                out = value;
                return true;
            }
            shift += 7;
        }
        return false;
    }

    /*
     * False at the end of the buffer, and on field number 0, which is not
     * legal protobuf and would otherwise let a malformed file loop forever.
     */
    bool tag(std::uint32_t& field, std::uint32_t& wire)
    {
        std::uint64_t key = 0;
        if (!varint(key))
            return false;
        field = static_cast<std::uint32_t>(key >> 3);
        wire = static_cast<std::uint32_t>(key & 7);
        return field != 0;
    }

    bool nested(Reader& out)
    {
        std::uint64_t length = 0;
        if (!varint(length))
            return false;
        if (static_cast<std::uint64_t>(end_ - p_) < length)
            return false;
        out = Reader(p_, p_ + static_cast<std::ptrdiff_t>(length));
        p_ += static_cast<std::ptrdiff_t>(length);
        return true;
    }

    bool skip(std::uint32_t wire)
    {
        std::uint64_t ignored = 0;
        switch (wire) {
        case 0: return varint(ignored);                 // varint
        case 1: return advance(8);                      // 64-bit
        case 2: { Reader sub; return nested(sub); }     // length-delimited
        case 5: return advance(4);                      // 32-bit
        default: return false;   // groups; ONNX uses none
        }
    }

    std::string rest() const
    {
        return std::string(reinterpret_cast<const char*>(p_),
                           static_cast<std::size_t>(end_ - p_));
    }

private:
    bool advance(std::ptrdiff_t n)
    {
        if (end_ - p_ < n)
            return false;
        p_ += n;
        return true;
    }

    const unsigned char* p_ = nullptr;
    const unsigned char* end_ = nullptr;
};

/*
 * TensorShapeProto { repeated Dimension dim = 1; }
 * Dimension        { int64 dim_value = 1; string dim_param = 2; }
 *
 * A dim_param axis - or a Dimension carrying neither - is a free axis, and
 * comes back as -1 so the caller can refuse it with a message rather than
 * silently resizing to something the model was not trained on.
 */
std::vector<long long> readShape(Reader shape)
{
    std::vector<long long> dims;
    std::uint32_t field = 0;
    std::uint32_t wire = 0;
    while (shape.tag(field, wire)) {
        if (field == 1 && wire == 2) {
            Reader dim;
            if (!shape.nested(dim))
                break;
            long long value = -1;
            std::uint32_t dim_field = 0;
            std::uint32_t dim_wire = 0;
            while (dim.tag(dim_field, dim_wire)) {
                if (dim_field == 1 && dim_wire == 0) {
                    std::uint64_t raw = 0;
                    if (!dim.varint(raw))
                        break;
                    value = static_cast<long long>(raw);
                } else if (!dim.skip(dim_wire)) {
                    break;
                }
            }
            dims.push_back(value);
        } else if (!shape.skip(wire)) {
            break;
        }
    }
    return dims;
}

/*
 * ValueInfoProto    { string name = 1; TypeProto type = 2; }
 * TypeProto         { Tensor tensor_type = 1; }
 * TypeProto.Tensor  { int32 elem_type = 1; TensorShapeProto shape = 2; }
 *
 * A sequence or map input leaves ok false: it has no tensor_type, and no
 * shape to report.
 */
InputInfo readValueInfo(Reader value)
{
    InputInfo info;
    std::uint32_t field = 0;
    std::uint32_t wire = 0;
    while (value.tag(field, wire)) {
        if (field == 1 && wire == 2) {
            Reader name;
            if (!value.nested(name))
                break;
            info.name = name.rest();
        } else if (field == 2 && wire == 2) {
            Reader type;
            if (!value.nested(type))
                break;
            std::uint32_t type_field = 0;
            std::uint32_t type_wire = 0;
            while (type.tag(type_field, type_wire)) {
                if (type_field == 1 && type_wire == 2) {
                    Reader tensor;
                    if (!type.nested(tensor))
                        break;
                    info.ok = true;
                    std::uint32_t tf = 0;
                    std::uint32_t tw = 0;
                    while (tensor.tag(tf, tw)) {
                        if (tf == 1 && tw == 0) {
                            std::uint64_t raw = 0;
                            if (!tensor.varint(raw))
                                break;
                            info.elem_type = static_cast<int>(raw);
                        } else if (tf == 2 && tw == 2) {
                            Reader shape;
                            if (!tensor.nested(shape))
                                break;
                            info.dims = readShape(shape);
                        } else if (!tensor.skip(tw)) {
                            break;
                        }
                    }
                } else if (!type.skip(type_wire)) {
                    break;
                }
            }
        } else if (!value.skip(wire)) {
            break;
        }
    }
    return info;
}

// GraphProto  { repeated TensorProto initializer = 5; repeated ValueInfoProto input = 11; }
// TensorProto { string name = 8; }
std::vector<std::string> initializerNames(Reader graph)
{
    std::vector<std::string> names;
    std::uint32_t field = 0;
    std::uint32_t wire = 0;
    while (graph.tag(field, wire)) {
        if (field == 5 && wire == 2) {
            Reader tensor;
            if (!graph.nested(tensor))
                break;
            std::uint32_t tf = 0;
            std::uint32_t tw = 0;
            while (tensor.tag(tf, tw)) {
                if (tf == 8 && tw == 2) {
                    Reader name;
                    if (!tensor.nested(name))
                        break;
                    names.push_back(name.rest());
                } else if (!tensor.skip(tw)) {
                    break;
                }
            }
        } else if (!graph.skip(wire)) {
            break;
        }
    }
    return names;
}

}   // namespace

InputInfo firstInput(const unsigned char* bytes, std::size_t size)
{
    const InputInfo none;
    if (bytes == nullptr || size == 0)
        return none;

    // ModelProto { GraphProto graph = 7; }
    Reader model(bytes, bytes + size);
    Reader graph;
    bool have_graph = false;
    std::uint32_t field = 0;
    std::uint32_t wire = 0;
    while (model.tag(field, wire)) {
        if (field == 7 && wire == 2) {
            if (!model.nested(graph))
                return none;
            have_graph = true;
            break;
        }
        if (!model.skip(wire))
            return none;
    }
    if (!have_graph)
        return none;

    /*
     * Before IR version 4 every initializer had to be listed as a graph input
     * too. Those are weights, not the image, so an exporter that still does it
     * must not make the first weight look like the input.
     */
    const std::vector<std::string> weights = initializerNames(graph);

    Reader inputs = graph;
    while (inputs.tag(field, wire)) {
        if (field == 11 && wire == 2) {
            Reader value;
            if (!inputs.nested(value))
                break;
            const InputInfo info = readValueInfo(value);
            if (!info.ok)
                continue;
            if (std::find(weights.begin(), weights.end(), info.name) != weights.end())
                continue;
            return info;
        }
        if (!inputs.skip(wire))
            break;
    }
    return none;
}

}   // namespace dl_onnx
