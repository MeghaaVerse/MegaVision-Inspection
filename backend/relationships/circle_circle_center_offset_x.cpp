#include "circle_circle_center_offset_x.h"
#include "relationship_extras.h"
namespace vision_rel { Value circle_circle_center_offset_x(const Geometry&a,const Geometry&b){if(!a.valid||!b.valid)return {};return make(b.center.x-a.center.x,a.center,b.center,true);} }
