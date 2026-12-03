#include "circle_max_deviation.h"
namespace vision_measure { double circle_max_deviation(const CircleGeometry& g) { auto v=circleResiduals(g);if(v.empty())return unavailable();double best=0;for(double a:v)best=std::max(best,std::abs(a));return best; } }
