#include "circle_circle_diameter_difference.h"
#include "relationship_extras.h"
namespace vision_rel { Value circle_circle_diameter_difference(const Geometry&a,const Geometry&b){if(!a.valid||!b.valid)return {};return make(2*std::abs(b.radius-a.radius));} }
