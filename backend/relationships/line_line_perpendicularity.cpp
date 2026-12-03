#include "line_line_perpendicularity.h"
#include "relationship_extras.h"
namespace vision_rel { Value line_line_perpendicularity(const Geometry&a,const Geometry&b){if(!a.valid||!b.valid)return {};return perpendicular(a,b);} }
