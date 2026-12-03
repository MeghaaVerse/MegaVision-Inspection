#include "circle_circle_annular_thickness.h"
#include "relationship_extras.h"
namespace vision_rel { Value circle_circle_annular_thickness(const Geometry&a,const Geometry&b){if(!a.valid||!b.valid)return {};return annular(a,b);} }
