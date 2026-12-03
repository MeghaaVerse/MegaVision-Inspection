#include "line_start_y.h"
namespace vision_measure { double line_start_y(const LineGeometry& g) { return g.valid?g.a.y:unavailable(); } }
