#include "line_end_x.h"
namespace vision_measure { double line_end_x(const LineGeometry& g) { return g.valid?g.b.x:unavailable(); } }
