#include "circle_diameter.h"
namespace vision_measure { double circle_diameter(const CircleGeometry& g) { return g.valid?2*g.radius:unavailable(); } }
