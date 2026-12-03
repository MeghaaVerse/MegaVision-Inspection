#include "line_end_y.h"
namespace vision_measure { double line_end_y(const LineGeometry& g) { return g.valid?g.b.y:unavailable(); } }
