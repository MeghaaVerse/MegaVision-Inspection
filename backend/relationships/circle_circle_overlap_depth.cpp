#include "circle_circle_overlap_depth.h"
#include "relationship_extras.h"
namespace vision_rel { Value circle_circle_overlap_depth(const Geometry&a,const Geometry&b){if(!a.valid||!b.valid)return {};return overlap(a,b);} }
