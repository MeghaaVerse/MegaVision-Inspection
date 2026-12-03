#include "circle_ovality.h"
namespace vision_measure { double circle_ovality(const CircleGeometry& g) { return peakToValley(opposingDiameters(g)); } }
