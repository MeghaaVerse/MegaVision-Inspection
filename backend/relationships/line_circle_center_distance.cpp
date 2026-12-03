#include "line_circle_center_distance.h"
#include "relationship_extras.h"
namespace vision_rel { Value line_circle_center_distance(const Geometry&a,const Geometry&b){if(!a.valid||!b.valid)return {};return lineCenterDistance(a,b);} }
