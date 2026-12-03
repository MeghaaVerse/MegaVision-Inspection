#include "line_length.h"
namespace vision_measure { double line_length(const LineGeometry& g) { return g.valid ? norm(g.b-g.a) : unavailable(); } }
