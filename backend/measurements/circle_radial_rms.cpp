#include "circle_radial_rms.h"
namespace vision_measure { double circle_radial_rms(const CircleGeometry& g) { return rms(circleResiduals(g)); } }
