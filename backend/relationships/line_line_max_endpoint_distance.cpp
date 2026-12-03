#include "line_line_max_endpoint_distance.h"
#include "relationship_extras.h"
namespace vision_rel { Value line_line_max_endpoint_distance(const Geometry&a,const Geometry&b){if(!a.valid||!b.valid)return {};return maxEndpoint(a,b);} }
