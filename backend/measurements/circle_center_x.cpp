#include "circle_center_x.h"
namespace vision_measure { double circle_center_x(const CircleGeometry& g) { return g.valid?g.center.x:unavailable(); } }
