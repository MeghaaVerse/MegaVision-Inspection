#include "line_line_angle.h"
#include "relationship_extras.h"
namespace vision_rel { Value line_line_angle(const Geometry&a,const Geometry&b){if(!a.valid||!b.valid)return {};return angle(a,b);} }
