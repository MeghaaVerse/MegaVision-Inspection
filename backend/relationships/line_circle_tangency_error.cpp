#include "line_circle_tangency_error.h"
#include "relationship_extras.h"
namespace vision_rel { Value line_circle_tangency_error(const Geometry&a,const Geometry&b){if(!a.valid||!b.valid)return {};return tangency(a,b);} }
