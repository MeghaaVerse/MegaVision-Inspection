#include "circle_min_diameter.h"
namespace vision_measure { double circle_min_diameter(const CircleGeometry& g) { auto v=opposingDiameters(g);if(v.empty())return unavailable();return *std::min_element(v.begin(),v.end()); } }
