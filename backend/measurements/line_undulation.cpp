#include "line_undulation.h"
namespace vision_measure { double line_undulation(const LineGeometry& g) { return waviness(lineResiduals(g)); } }
