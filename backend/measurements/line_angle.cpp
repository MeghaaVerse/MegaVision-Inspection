#include "line_angle.h"
namespace vision_measure { double line_angle(const LineGeometry& g) { if(!g.valid)return unavailable();auto d=g.b-g.a;return std::atan2(double(d.y),double(d.x))*180.0/3.141592653589793; } }
