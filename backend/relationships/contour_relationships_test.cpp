// Standalone regression: g++ -std=c++11 contour_relationships_test.cpp
//   $(pkg-config --cflags --libs opencv4) -o contour_test && ./contour_test
#include "contour_relationships.h"
#include <cassert>
using namespace vision_rel;
using namespace vision_rel::contour_rel;
static bool close(double a,double b){return std::abs(a-b)<1e-4;}
int main(){
 Geometry a,b,c,l;
 a.kind=Geometry::Contour;a.valid=true;a.contours={{{-10,-10},{10,-10},{10,10},{-10,10}}};
 b.kind=Geometry::Contour;b.valid=true;b.contours={{{-5,-5},{5,-5},{5,5},{-5,5}}};
 assert(select(a,1)&&select(b,1));
 c.kind=Geometry::Circle;c.valid=true;c.center={0,0};c.radius=5;
 assert(close(circleMetric(a,c,0).v,5));
 assert(close(circleMetric(a,c,6).v,1));
 c.radius=12;assert(close(circleMetric(a,c,0).v,0));assert(close(circleMetric(a,c,5).v,8));
 l.kind=Geometry::Line;l.valid=true;l.a={-20,0};l.b={20,0};
 assert(close(lineMetric(a,l,0).v,0));assert(close(lineMetric(a,l,4).v,2));
 assert(close(lineMetric(a,l,5).v,20));
 assert(close(pairMetric(a,b,0).v,5));assert(close(pairMetric(a,b,7).v,4));assert(close(pairMetric(a,b,10).v,1));
 assert(!select(a,2));
}
