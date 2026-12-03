#pragma once
#include <opencv2/core.hpp>
#include <vector>
#include <string>
#include <cmath>
#include <limits>
#include <algorithm>
namespace vision_rel {
constexpr double pi=3.14159265358979323846;
inline double nan(){return std::numeric_limits<double>::quiet_NaN();}
inline double dot(cv::Point2f a,cv::Point2f b){return double(a.x)*b.x+double(a.y)*b.y;}
inline double length(cv::Point2f a){return std::hypot(double(a.x),double(a.y));}
inline cv::Point2f unit(cv::Point2f a){double n=length(a);return n>1e-10?a*(float)(1.0/n):cv::Point2f(0,0);}
struct Geometry {enum Kind{Line,Circle,Contour} kind=Line;bool valid=false;cv::Point2f a{},b{},center{};double radius=0;std::vector<std::vector<cv::Point2f>> contours;std::vector<cv::Point2f> points;};
struct Value {double v=nan();cv::Point2f p{},q{};bool witness=false;bool valid()const{return std::isfinite(v);}};
inline Value make(double v,cv::Point2f p={},cv::Point2f q={},bool witness=false){Value x;x.v=v;x.p=p;x.q=q;x.witness=witness;return x;}
inline cv::Point2f nearestSegment(cv::Point2f p,cv::Point2f a,cv::Point2f b){auto d=b-a;double n=dot(d,d);float t=n>1e-10?float(std::max(0.,std::min(1.,dot(p-a,d)/n))):0;return a+t*d;}
inline Value segmentDistance(cv::Point2f a,cv::Point2f b,cv::Point2f c,cv::Point2f d){
 auto u=b-a,v=d-c,w=a-c;double A=dot(u,u), B=dot(u,v), C=dot(v,v), D=dot(u,w), E=dot(v,w);if(A<1e-12||C<1e-12)return {};
 double den=A*C-B*B,sN,sD=den,tN,tD=den;
 if(den<1e-12){sN=0;sD=1;tN=E;tD=C;}else{sN=B*E-C*D;tN=A*E-B*D;if(sN<0){sN=0;tN=E;tD=C;}else if(sN>sD){sN=sD;tN=E+B;tD=C;}}
 if(tN<0){tN=0;if(-D<0)sN=0;else if(-D>A)sN=sD;else{sN=-D;sD=A;}}
 else if(tN>tD){tN=tD;if(-D+B<0)sN=0;else if(-D+B>A)sN=sD;else{sN=-D+B;sD=A;}}
 double s=std::abs(sN)<1e-12?0:sN/sD,t=std::abs(tN)<1e-12?0:tN/tD;
 cv::Point2f p=a+(float)s*u,q=c+(float)t*v;return make(length(q-p),p,q,true);
}
inline Value angle(const Geometry&a,const Geometry&b){auto u=a.b-a.a,v=b.b-b.a;if(length(u)<1e-8||length(v)<1e-8)return {};double cosine=std::max(-1.,std::min(1.,std::abs(dot(unit(u),unit(v)))));return make(std::acos(cosine)*180./pi,(a.a+a.b)*.5f,(b.a+b.b)*.5f,true);}
inline Value lineCenterDistance(const Geometry&line,const Geometry&circle){auto u=line.b-line.a;double n=length(u);if(n<1e-8)return {};auto q=line.a+u*(float)(dot(circle.center-line.a,u)/dot(u,u));return make(length(circle.center-q),q,circle.center,true);}
inline Value lineCircleGap(const Geometry&line,const Geometry&circle){auto q=nearestSegment(circle.center,line.a,line.b);double centerDist=length(q-circle.center);auto dir=unit(q-circle.center);if(length(dir)<1e-8)dir={1,0};auto edge=circle.center+dir*(float)circle.radius;return make(std::max(0.,centerDist-circle.radius),q,edge,true);}
inline Value circleGap(const Geometry&a,const Geometry&b){auto dir=unit(b.center-a.center);double d=length(b.center-a.center);if(d<1e-8)dir={1,0};auto p=a.center+dir*(float)a.radius,q=b.center-dir*(float)b.radius;double gap=std::max(0.,d-a.radius-b.radius);if(d<std::abs(a.radius-b.radius)){ // nested non-touching boundaries
  double small=std::min(a.radius,b.radius),large=std::max(a.radius,b.radius);
  gap=std::max(0.,large-small-d);
  if(a.radius>b.radius){p=a.center+dir*(float)a.radius;q=b.center+dir*(float)b.radius;}
  else{p=a.center-dir*(float)a.radius;q=b.center-dir*(float)b.radius;}
}
 return make(gap,p,q,true);}
inline Value signedClearance(const Geometry&a,const Geometry&b){auto g=circleGap(a,b);g.v=length(b.center-a.center)-a.radius-b.radius;return g;}
inline Value lineSignedOffset(const Geometry&a,const Geometry&b){auto u=unit(a.b-a.a);if(length(u)<1e-8)return {};auto mid=(b.a+b.b)*.5f;double v=double(u.x)*(mid.y-a.a.y)-double(u.y)*(mid.x-a.a.x);auto q=a.a+u*(float)dot(mid-a.a,u);return make(v,q,mid,true);}
inline Value lineCircleIntersectionCount(const Geometry&l,const Geometry&c){auto d=l.b-l.a,f=l.a-c.center;double A=dot(d,d),B=2*dot(f,d),C=dot(f,f)-c.radius*c.radius;if(A<1e-12)return {};double delta=B*B-4*A*C;int count=0;if(delta>=-1e-9){double sq=std::sqrt(std::max(0.,delta));for(double t:{(-B-sq)/(2*A),(-B+sq)/(2*A)})if(t>=0&&t<=1)count++;if(sq<1e-9&&count==2)count=1;}return make(count);}
}
