#include "circle_max_diameter.h"
namespace vision_measure { double circle_max_diameter(const CircleGeometry& g) { auto v=opposingDiameters(g);if(v.empty())return unavailable();return *std::max_element(v.begin(),v.end()); } }
