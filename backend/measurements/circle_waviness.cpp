#include "circle_waviness.h"
namespace vision_measure { double circle_waviness(const CircleGeometry& g) { return waviness(circleResiduals(g)); } }
