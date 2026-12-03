#pragma once
#include <opencv2/core.hpp>
#include <vector>
#include <cmath>
#include <limits>
#include <algorithm>
namespace vision_measure {
inline double unavailable(){return std::numeric_limits<double>::quiet_NaN();}
struct LineGeometry {cv::Point2f a,b;std::vector<cv::Point2f> points;bool valid=false;double rate=0;};
struct CircleGeometry {cv::Point2f center;double radius=0;std::vector<cv::Point2f> points;bool valid=false;double rate=0;};
inline double norm(const cv::Point2f &p){return std::hypot(double(p.x),double(p.y));}
inline std::vector<double> lineResiduals(const LineGeometry& g){std::vector<double> a;if(!g.valid||g.points.size()<2)return a;auto d=g.b-g.a;double len=norm(d);if(len<1e-9)return a;for(auto&p:g.points)a.push_back((double(d.x)*(p.y-g.a.y)-double(d.y)*(p.x-g.a.x))/len);return a;}
inline std::vector<double> circleResiduals(const CircleGeometry&g){std::vector<double> a;if(!g.valid||g.points.size()<3||g.radius<=0)return a;for(auto&p:g.points)a.push_back(norm(p-g.center)-g.radius);return a;}
inline double peakToValley(const std::vector<double>&v){if(v.size()<2)return unavailable();auto mm=std::minmax_element(v.begin(),v.end());return *mm.second-*mm.first;}
inline double rms(const std::vector<double>&v){if(v.empty())return unavailable();double sum=0;for(double a:v)sum+=a*a;return std::sqrt(sum/v.size());}
inline double meanAbs(const std::vector<double>&v){if(v.empty())return unavailable();double sum=0;for(double a:v)sum+=std::abs(a);return sum/v.size();}
inline double waviness(const std::vector<double>&v,int window=11){if(v.size()<size_t(window))return unavailable();std::vector<double> smooth;int half=window/2;for(size_t i=half;i+half<v.size();++i){double sum=0;for(int j=-half;j<=half;++j)sum+=v[i+j];smooth.push_back(sum/window);}return peakToValley(smooth);}
inline double roughness(const std::vector<double>&v,int window=11){if(v.size()<size_t(window))return unavailable();int half=window/2;std::vector<double> high;for(size_t i=half;i+half<v.size();++i){double mean=0;for(int j=-half;j<=half;++j)mean+=v[i+j];mean/=window;high.push_back(v[i]-mean);}return rms(high);}
inline std::vector<double> opposingDiameters(const CircleGeometry&g){std::vector<double> d; if(!g.valid||g.points.size()<12)return d;const int bins=360;std::vector<double> sum(bins),n(bins);for(auto&p:g.points){auto v=p-g.center;double a=std::atan2(double(v.y),double(v.x));int i=int(std::floor((a+3.141592653589793)*bins/(2*3.141592653589793)))%bins;if(i<0)i+=bins;sum[i]+=norm(v);n[i]++;}for(int i=0;i<bins/2;i++){int j=i+bins/2;if(n[i]>0&&n[j]>0)d.push_back(sum[i]/n[i]+sum[j]/n[j]);}return d;}
}
