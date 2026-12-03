#include "circle_center_y.h"
namespace vision_measure { double circle_center_y(const CircleGeometry& g) { return g.valid?g.center.y:unavailable(); } }
