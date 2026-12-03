#pragma once
#include "relationship_registry.h"
#include <opencv2/imgproc.hpp>
namespace vision_rel {
namespace contour_rel {
using P=cv::Point2f;
using Path=std::vector<P>;
inline P centroid(const Path&p){auto m=cv::moments(p);return P(float(m.m10/m.m00),float(m.m01/m.m00));}
inline double cross(P a,P b){return double(a.x)*b.y-double(a.y)*b.x;}
inline bool select(Geometry&g,int rank){
 if(!g.valid)return false;
 if(g.kind!=Geometry::Contour)return g.valid;
 if(rank<1||size_t(rank)>g.contours.size()){g.valid=false;return false;}
 g.points=g.contours[size_t(rank-1)];g.valid=g.points.size()>=3&&std::abs(cv::contourArea(g.points))>1e-8;
 if(g.valid)g.center=centroid(g.points);return g.valid;
}
inline void order(Geometry&a,Geometry&b){if((b.kind==Geometry::Contour&&a.kind!=Geometry::Contour)||(a.kind==Geometry::Circle&&b.kind==Geometry::Line))std::swap(a,b);}
inline Value nearest(P p,const Path&b){Value v;for(size_t i=0;i<b.size();++i){auto q=nearestSegment(p,b[i],b[(i+1)%b.size()]);double d=length(p-q);if(!v.valid()||d<v.v)v=make(d,p,q,true);}return v;}
inline void uniquePoint(Path&out,P p){for(auto q:out)if(length(p-q)<1e-3)return;out.push_back(p);}
inline void circleHits(P a,P b,P c,double r,Path&hits){auto d=b-a,f=a-c;double A=dot(d,d),B=2*dot(d,f),C=dot(f,f)-r*r;
 if(A<1e-12)return;double D=B*B-4*A*C;if(D<-1e-8)return;double s=std::sqrt(std::max(0.,D));for(double t:{(-B-s)/(2*A),(-B+s)/(2*A)})if(t>=-1e-7&&t<=1+1e-7)uniquePoint(hits,a+d*float(std::max(0.,std::min(1.,t))));}
inline void segmentHits(P a,P b,P c,P d,Path&hits){auto u=b-a,v=d-c;double den=cross(u,v);if(std::abs(den)<1e-9){
 if(std::abs(cross(c-a,u))<1e-5){for(auto p:{a,b})if(length(p-nearestSegment(p,c,d))<1e-4)uniquePoint(hits,p);for(auto p:{c,d})if(length(p-nearestSegment(p,a,b))<1e-4)uniquePoint(hits,p);}return;}
 double t=cross(c-a,v)/den,s=cross(c-a,u)/den;if(t>=-1e-7&&t<=1+1e-7&&s>=-1e-7&&s<=1+1e-7)uniquePoint(hits,a+u*float(t));}
inline Value center(const Geometry&a,const Geometry&b,int mode){P d=b.center-a.center;return make(mode==1?d.x:mode==2?d.y:length(d),a.center,b.center,true);}
inline Value circleMetric(const Geometry&a,const Geometry&b,int mode){
 const auto&p=a.points;double r=b.radius;if(p.empty()||r<=0)return {};
 Value lo,hi,abslo;double sum=0,sq=0,weight=0;Path hits;
 auto sample=[&](P x){double d=length(x-b.center);auto u=unit(x-b.center);if(length(u)<1e-8)u=P(1,0);P q=b.center+u*float(r);double g=d-r;
 if(!lo.valid()||g<lo.v)lo=make(g,x,q,true);if(!hi.valid()||g>hi.v)hi=make(g,x,q,true);
 if(!abslo.valid()||std::abs(g)<abslo.v)abslo=make(std::abs(g),x,q,true);};
 for(size_t i=0;i<p.size();++i){P x=p[i],y=p[(i+1)%p.size()];sample(x);sample(nearestSegment(b.center,x,y));circleHits(x,y,b.center,r,hits);
 double w=length(y-x),g=length((x+y)*.5f-b.center)-r;sum+=w*g;sq+=w*g*g;weight+=w;}
 if(mode==0)return hits.empty()?abslo:make(0,hits.front(),hits.front(),true);
 if(mode==1)return hi;if(mode==2)return weight>0?make(sum/weight):Value{};
 if(mode==3)return make(hi.v-lo.v);if(mode==4)return weight>0?make(std::sqrt(std::max(0.,sq/weight-(sum/weight)*(sum/weight)))):Value{};
 if(mode==5)return make(hits.size());if(mode==6)return make(cv::pointPolygonTest(p,b.center,false)>=0&&lo.v>=-1e-5?1:0);
 if(mode==7)return lo;if(mode==8)return make(std::max(std::abs(lo.v),std::abs(hi.v)));
 return {};
}
inline Value lineMetric(const Geometry&a,const Geometry&b,int mode){
 P u=unit(b.b-b.a);if(length(u)<1e-8)return {};P n(-u.y,u.x);Value lo,hi;double sum=0,signedSum=0,weight=0,tmin=1e100,tmax=-1e100,nmin=1e100,nmax=-1e100;Path hits;
 for(size_t i=0;i<a.points.size();++i){P p=a.points[i],q=a.points[(i+1)%a.points.size()];double t=dot(p-b.a,u),s=dot(p-b.a,n);tmin=std::min(tmin,t);tmax=std::max(tmax,t);nmin=std::min(nmin,s);nmax=std::max(nmax,s);
 P foot=b.a+u*float(t);if(!hi.valid()||std::abs(s)>hi.v)hi=make(std::abs(s),p,foot,true);
 if(!lo.valid()||std::abs(s)<lo.v)lo=make(std::abs(s),p,foot,true);
 double s2=dot(q-b.a,n);if(s*s2<0){P x=p+(q-p)*float(s/(s-s2));lo=make(0,x,x,true);}
 double w=length(q-p),m=(s+s2)*.5;sum+=w*((s*s2<0)?(s*s+s2*s2)/(2*(std::abs(s)+std::abs(s2))):std::abs(m));signedSum+=w*m;weight+=w;segmentHits(p,q,b.a,b.b,hits);}
 if(mode==0)return lo;if(mode==1)return hi;if(mode==2)return weight>0?make(sum/weight):Value{};if(mode==3)return weight>0?make(signedSum/weight):Value{};
 if(mode==4)return make(hits.size());if(mode==5)return make(tmax-tmin);if(mode==6)return make(nmax-nmin);
 P q=b.a+u*float(dot(a.center-b.a,u));return make(length(a.center-q),a.center,q,true);
}
inline Value pairMetric(const Geometry&a,const Geometry&b,int mode){
 const Path&p=a.points,&q=b.points;double ap=std::abs(cv::contourArea(p)),aq=std::abs(cv::contourArea(q));
 if(mode==4)return center(a,b,0);if(mode==5)return make(std::abs(ap-aq));if(mode==6)return make(std::abs(cv::arcLength(p,true)-cv::arcLength(q,true)));if(mode==7)return aq>0?make(ap/aq):Value{};
 if(mode==11)return make(cv::matchShapes(p,q,cv::CONTOURS_MATCH_I1,0));
 Value lo,hi,reverse;double sum=0,weight=0;Path hits;
 for(size_t i=0;i<p.size();++i){auto x=p[i],y=p[(i+1)%p.size()];
 if(mode==1||mode==3){auto v=nearest(x,q);if(!hi.valid()||v.v>hi.v)hi=v;}
 if(mode==2){double w=length(y-x);sum+=w*nearest((x+y)*.5f,q).v;weight+=w;}
 if(mode==0||mode==9||mode==10)for(size_t j=0;j<q.size();++j){auto z=q[j],t=q[(j+1)%q.size()];if(length(y-x)<1e-8||length(t-z)<1e-8)continue;
 if(mode==0){auto d=segmentDistance(x,y,z,t);if(d.valid()&&(!lo.valid()||d.v<lo.v))lo=d;if(lo.valid()&&lo.v<1e-7)return lo;}
 else segmentHits(x,y,z,t,hits);}}
 if(mode==0)return lo;if(mode==1)return hi;if(mode==2)return weight>0?make(sum/weight):Value{};
 if(mode==3){for(auto x:q){auto v=nearest(x,p);if(!reverse.valid()||v.v>reverse.v)reverse=v;}return reverse.v>hi.v?reverse:hi;}
 if(mode==9)return make(hits.size());
 if(mode==10){for(auto x:q)if(cv::pointPolygonTest(p,x,false)<0)return make(0);return make(hits.empty()?1:0);}
 return {};
}
// Raster overlap of enclosed boundaries (not the material mask); bounded memory.
inline Value overlap(const Geometry&a,const Geometry&b,bool percent){
 Path p=a.points,q=b.points;if(b.kind==Geometry::Circle){int n=std::max(64,std::min(2048,int(std::ceil(2*pi*b.radius))));for(int i=0;i<n;++i){double t=2*pi*i/n;q.push_back(b.center+P(float(std::cos(t)*b.radius),float(std::sin(t)*b.radius)));}}
 if(p.empty()||q.empty())return {};Path all=p;all.insert(all.end(),q.begin(),q.end());auto box=cv::boundingRect(all);double scale=std::min(1.,1500./std::max(1,std::max(box.width,box.height)));
 cv::Size size(std::max(1,int(std::ceil(box.width*scale))+2),std::max(1,int(std::ceil(box.height*scale))+2));cv::Mat m(size,CV_8U,cv::Scalar(0)),n=m.clone();
 auto fill=[&](const Path&src,cv::Mat&dst){std::vector<cv::Point> pts;for(auto x:src)pts.emplace_back(cvRound((x.x-box.x)*scale),cvRound((x.y-box.y)*scale));cv::fillPoly(dst,std::vector<std::vector<cv::Point>>{pts},cv::Scalar(255));};fill(p,m);fill(q,n);cv::Mat both,either;cv::bitwise_and(m,n,both);cv::bitwise_or(m,n,either);double i=cv::countNonZero(both),u=cv::countNonZero(either);return percent?(u>0?make(100*i/u):Value{}):make(i/(scale*scale));
}
}
}
