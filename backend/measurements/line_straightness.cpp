#include "line_straightness.h"
namespace vision_measure { double line_straightness(const LineGeometry& g) { return peakToValley(lineResiduals(g)); } }
