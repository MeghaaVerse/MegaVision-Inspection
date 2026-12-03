#include "circle_roundness.h"
namespace vision_measure { double circle_roundness(const CircleGeometry& g) { return peakToValley(circleResiduals(g)); } }
