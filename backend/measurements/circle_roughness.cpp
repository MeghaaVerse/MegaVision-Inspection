#include "circle_roughness.h"
namespace vision_measure { double circle_roughness(const CircleGeometry& g) { return roughness(circleResiduals(g)); } }
