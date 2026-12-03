#include "line_line_signed_offset.h"
#include "relationship_extras.h"
namespace vision_rel { Value line_line_signed_offset(const Geometry&a,const Geometry&b){if(!a.valid||!b.valid)return {};return lineSignedOffset(a,b);} }
