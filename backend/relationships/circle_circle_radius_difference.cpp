#include "circle_circle_radius_difference.h"
#include "relationship_extras.h"
namespace vision_rel { Value circle_circle_radius_difference(const Geometry&a,const Geometry&b){if(!a.valid||!b.valid)return {};return make(b.radius-a.radius);} }
