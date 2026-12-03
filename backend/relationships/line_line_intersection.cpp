#include "line_line_intersection.h"
#include "relationship_extras.h"
namespace vision_rel { Value line_line_intersection(const Geometry&a,const Geometry&b){if(!a.valid||!b.valid)return {};return intersect(a,b);} }
