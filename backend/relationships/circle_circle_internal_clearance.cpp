#include "circle_circle_internal_clearance.h"
#include "relationship_extras.h"
namespace vision_rel { Value circle_circle_internal_clearance(const Geometry&a,const Geometry&b){if(!a.valid||!b.valid)return {};return nested(a,b);} }
