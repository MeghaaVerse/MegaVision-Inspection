#include "line_circle_intersections.h"
#include "relationship_extras.h"
namespace vision_rel { Value line_circle_intersections(const Geometry&a,const Geometry&b){if(!a.valid||!b.valid)return {};return lineCircleIntersectionCount(a,b);} }
