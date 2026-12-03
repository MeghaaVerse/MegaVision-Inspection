#include "circle_circle_concentricity_2d.h"
#include "relationship_extras.h"
namespace vision_rel { Value circle_circle_concentricity_2d(const Geometry&a,const Geometry&b){if(!a.valid||!b.valid)return {};return make(length(b.center-a.center),a.center,b.center,true);} }
