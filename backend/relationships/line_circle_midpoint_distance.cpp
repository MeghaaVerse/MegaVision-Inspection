#include "line_circle_midpoint_distance.h"
#include "relationship_extras.h"
namespace vision_rel { Value line_circle_midpoint_distance(const Geometry&a,const Geometry&b){if(!a.valid||!b.valid)return {};return circleMid(a,b);} }
