#include "circle_circle_signed_clearance.h"
#include "relationship_extras.h"
namespace vision_rel { Value circle_circle_signed_clearance(const Geometry&a,const Geometry&b){if(!a.valid||!b.valid)return {};return signedClearance(a,b);} }
