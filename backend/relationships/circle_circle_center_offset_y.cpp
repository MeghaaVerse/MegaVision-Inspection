#include "circle_circle_center_offset_y.h"
#include "relationship_extras.h"
namespace vision_rel { Value circle_circle_center_offset_y(const Geometry&a,const Geometry&b){if(!a.valid||!b.valid)return {};return make(b.center.y-a.center.y,a.center,b.center,true);} }
