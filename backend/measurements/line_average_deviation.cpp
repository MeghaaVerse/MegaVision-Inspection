#include "line_average_deviation.h"
namespace vision_measure { double line_average_deviation(const LineGeometry& g) { return meanAbs(lineResiduals(g)); } }
