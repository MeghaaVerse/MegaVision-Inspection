#include "line_max_deviation.h"
namespace vision_measure { double line_max_deviation(const LineGeometry& g) { auto v=lineResiduals(g);if(v.empty())return unavailable();double best=0;for(double a:v)best=std::max(best,std::abs(a));return best; } }
