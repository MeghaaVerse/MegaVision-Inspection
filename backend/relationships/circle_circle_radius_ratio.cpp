#include "circle_circle_radius_ratio.h"
#include "relationship_extras.h"
namespace vision_rel { Value circle_circle_radius_ratio(const Geometry&a,const Geometry&b){if(!a.valid||!b.valid)return {};return b.radius>0?make(a.radius/b.radius):Value{};} }
