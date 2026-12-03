#pragma once
#include "relationship_common.h"
#include <vector>
namespace vision_rel {
struct Entry {std::string id,label,unit,group;Value (*fn)(const Geometry&,const Geometry&);};
const std::vector<Entry>& catalog();
}
