#include "line_roughness.h"
namespace vision_measure { double line_roughness(const LineGeometry& g) { return roughness(lineResiduals(g)); } }
