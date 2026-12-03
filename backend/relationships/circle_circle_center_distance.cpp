#include "circle_circle_center_distance.h"
#include "relationship_extras.h"
namespace vision_rel { Value circle_circle_center_distance(const Geometry&a,const Geometry&b){if(!a.valid||!b.valid)return {};return make(length(b.center-a.center),a.center,b.center,true);} }
