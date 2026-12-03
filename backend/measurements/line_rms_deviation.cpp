#include "line_rms_deviation.h"
namespace vision_measure { double line_rms_deviation(const LineGeometry& g) { return rms(lineResiduals(g)); } }
