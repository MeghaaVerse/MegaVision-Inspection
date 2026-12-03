#include "circle_circle_min_distance.h"
#include "relationship_extras.h"
namespace vision_rel { Value circle_circle_min_distance(const Geometry&a,const Geometry&b){if(!a.valid||!b.valid)return {};return circleGap(a,b);} }
