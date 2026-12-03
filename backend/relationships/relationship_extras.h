#pragma once
#include "relationship_common.h"
namespace vision_rel {
inline Value maxEndpoint(const Geometry&a,const Geometry&b){Value out;for(auto p:{a.a,a.b})for(auto q:{b.a,b.b})if(!out.valid()||length(q-p)>out.v)out=make(length(q-p),p,q,true);return out;}
inline Value perpendicular(const Geometry&a,const Geometry&b){auto v=angle(a,b);if(v.valid())v.v=std::abs(90-v.v);return v;}
inline Value intersect(const Geometry&a,const Geometry&b){auto x=segmentDistance(a.a,a.b,b.a,b.b);if(x.valid())x.v=x.v<1e-4?1:0;return x;}
inline Value midpointDistance(const Geometry&a,const Geometry&b){auto p=(a.a+a.b)*.5f,q=(b.a+b.b)*.5f;return make(length(q-p),p,q,true);}
inline Value tangency(const Geometry&a,const Geometry&b){auto q=nearestSegment(b.center,a.a,a.b);auto edge=b.center+unit(q-b.center)*(float)b.radius;return make(length(q-b.center)-b.radius,q,edge,true);}
inline Value circleMid(const Geometry&a,const Geometry&b){auto p=(a.a+a.b)*.5f;return make(length(p-b.center),p,b.center,true);}
inline Value annular(const Geometry&a,const Geometry&b){double d=length(b.center-a.center),large=std::max(a.radius,b.radius),small=std::min(a.radius,b.radius);if(d+small>large)return {};return make(large-small);}
inline Value nested(const Geometry&a,const Geometry&b){double d=length(b.center-a.center),large=std::max(a.radius,b.radius),small=std::min(a.radius,b.radius);if(d+small>large)return {};return make(large-small-d);}
inline Value overlap(const Geometry&a,const Geometry&b){double d=length(b.center-a.center);return make(std::max(0.,a.radius+b.radius-d));}
}
