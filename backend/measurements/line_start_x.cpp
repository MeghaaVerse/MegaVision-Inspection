#include "line_start_x.h"
namespace vision_measure { double line_start_x(const LineGeometry& g) { return g.valid?g.a.x:unavailable(); } }
