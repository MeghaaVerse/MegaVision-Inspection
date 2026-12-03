#include "line_line_min_distance.h"
#include "relationship_extras.h"
namespace vision_rel { Value line_line_min_distance(const Geometry&a,const Geometry&b){if(!a.valid||!b.valid)return {};return segmentDistance(a.a,a.b,b.a,b.b);} }
