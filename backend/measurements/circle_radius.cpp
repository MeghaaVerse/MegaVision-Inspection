#include "circle_radius.h"
namespace vision_measure { double circle_radius(const CircleGeometry& g) { return g.valid?g.radius:unavailable(); } }
