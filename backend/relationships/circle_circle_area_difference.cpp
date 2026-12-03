#include "circle_circle_area_difference.h"
#include "relationship_extras.h"
namespace vision_rel { Value circle_circle_area_difference(const Geometry&a,const Geometry&b){if(!a.valid||!b.valid)return {};return make(pi*std::abs(a.radius*a.radius-b.radius*b.radius));} }
