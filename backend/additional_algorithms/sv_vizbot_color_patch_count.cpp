#include "sv_vizbot_color_patch_count.h"
#include <algorithm>
#include <cmath>
#include <sstream>
namespace sv_color_patch_count {
static int pct(std::vector<int> v,double p){auto i=size_t(std::round(p*(v.size()-1)));std::nth_element(v.begin(),v.begin()+i,v.end());return v[i];}
bool teach(const cv::Mat& img,cv::Rect rect,Color& d){
    if(img.empty()||img.type()!=CV_8UC3)return false;
    rect&=cv::Rect(0,0,img.cols,img.rows);if(rect.empty())return false;
    cv::Mat hsv;cv::cvtColor(img(rect),hsv,cv::COLOR_BGR2HSV);
    std::vector<int> h,s,v;double x=0,y=0;
    for(int r=0;r<hsv.rows;r++)for(int c=0;c<hsv.cols;c++){
        auto p=hsv.at<cv::Vec3b>(r,c);if(p[1]<20||p[2]<20)continue;
        double a=p[0]*2.*CV_PI/180.;x+=std::cos(a);y+=std::sin(a);h.push_back(p[0]);s.push_back(p[1]);v.push_back(p[2]);
    }
    if(h.size()<10)return false;
    double a=std::atan2(y,x);if(a<0)a+=2.*CV_PI;double center=a*180./(2.*CV_PI);
    for(auto& z:h){double diff=std::abs(z-center);z=int(std::round(std::min(diff,180.-diff)));}
    int spread=std::max(3,pct(h,.95)),mid=int(std::round(center));
    auto wrap=[](int n){return (n%180+180)%180;};
    d.hLow=spread>=90?0:wrap(mid-spread);d.hHigh=spread>=90?179:wrap(mid+spread);
    d.sLow=std::max(0,pct(s,.05)-10);d.sHigh=std::min(255,pct(s,.95)+10);
    d.vLow=std::max(0,pct(v,.05)-10);d.vHigh=std::min(255,pct(v,.95)+10);d.valid=true;return true;
}
static cv::Mat match(const cv::Mat& hsv,const Color& d){
    cv::Mat m;
    if(d.hLow<=d.hHigh)cv::inRange(hsv,cv::Scalar(d.hLow,d.sLow,d.vLow),cv::Scalar(d.hHigh,d.sHigh,d.vHigh),m);
    else {cv::Mat n;cv::inRange(hsv,cv::Scalar(0,d.sLow,d.vLow),cv::Scalar(d.hHigh,d.sHigh,d.vHigh),m);cv::inRange(hsv,cv::Scalar(d.hLow,d.sLow,d.vLow),cv::Scalar(179,d.sHigh,d.vHigh),n);cv::bitwise_or(m,n,m);}
    return m;
}
static int count(cv::Mat mask,const cv::Mat& search,int hole,int area,cv::Mat& overlay,const std::string& name,cv::Scalar color,bool draw){
    if(hole>0){std::vector<std::vector<cv::Point>> cs;std::vector<cv::Vec4i> hierarchy;cv::findContours(mask.clone(),cs,hierarchy,cv::RETR_CCOMP,cv::CHAIN_APPROX_SIMPLE);for(size_t i=0;i<cs.size();++i)if(hierarchy[i][3]>=0&&std::abs(cv::contourArea(cs[i]))<=hole)cv::drawContours(mask,cs,int(i),cv::Scalar(255),cv::FILLED);}
    cv::bitwise_and(mask,search,mask);
    cv::Mat labels,stats,centers;int n=cv::connectedComponentsWithStats(mask,labels,stats,centers,8,CV_32S),total=0;
    for(int k=1;k<n;++k){
        int a=stats.at<int>(k,cv::CC_STAT_AREA);if(a<area)continue;++total;if(!draw)continue;
        cv::Rect b(stats.at<int>(k,cv::CC_STAT_LEFT),stats.at<int>(k,cv::CC_STAT_TOP),stats.at<int>(k,cv::CC_STAT_WIDTH),stats.at<int>(k,cv::CC_STAT_HEIGHT));
        cv::rectangle(overlay,b,color,2);cv::drawMarker(overlay,cv::Point(int(centers.at<double>(k,0)),int(centers.at<double>(k,1))),color,cv::MARKER_CROSS,10,1);
        cv::Mat one=(labels(b)==k);std::vector<std::vector<cv::Point>> cs;cv::findContours(one,cs,cv::RETR_EXTERNAL,cv::CHAIN_APPROX_SIMPLE,b.tl());
        double perimeter=0;if(!cs.empty()){auto rr=cv::minAreaRect(cs[0]);cv::Point2f pts[4];rr.points(pts);for(int j=0;j<4;++j)cv::line(overlay,pts[j],pts[(j+1)%4],color,1);perimeter=cv::arcLength(cs[0],true);}
        cv::putText(overlay,name+" a"+std::to_string(a)+" p"+std::to_string(int(std::round(perimeter))),cv::Point(b.x,std::max(12,b.y-4)),cv::FONT_HERSHEY_SIMPLEX,.4,color,1);
    }return total;
}
Result run(const cv::Mat& image,cv::Rect roi,const Master& master,bool global,int hole,int area,int identify,bool revert,int judge,int category,int low,int high,bool draw){
    Result r;if(image.empty()||image.type()!=CV_8UC3){r.message="Color Patch Count requires BGR input";return r;}
    r.overlay=image.clone();roi&=cv::Rect(0,0,image.cols,image.rows);
    if(roi.empty()||master.colors.empty()){r.message="Invalid detection area or no colours";return r;}
    cv::Mat search(image.size(),CV_8UC1,cv::Scalar(0));search(roi).setTo(255);
    for(auto& p:master.shields)if(p.size()>=3)cv::fillPoly(search,std::vector<std::vector<cv::Point>>{p},cv::Scalar(0));
    cv::Mat hsv,combined=cv::Mat::zeros(image.size(),CV_8UC1);cv::cvtColor(image,hsv,cv::COLOR_BGR2HSV);
    int total=0,best=-1,bestCount=0;bool all=true,expected=true;std::ostringstream msg;
    for(size_t i=0;i<master.colors.size();++i){const auto& d=master.colors[i];std::string name=d.name.empty()?"Colour "+std::to_string(i+1):d.name;
        if(!d.valid||d.sLow>d.sHigh||d.vLow>d.vHigh){all=false;msg<<name<<": not configured | ";continue;}
        auto m=match(hsv,d);cv::bitwise_and(m,search,m);cv::bitwise_or(combined,m,combined);
        int n=count(m,search,global?hole:d.hole,global?area:d.area,r.overlay,name,cv::Scalar(0,255,255),draw&&!revert);
        total+=n;if(n>bestCount){bestCount=n;best=int(i);}
        int want=global?identify:d.identify;if(want>0&&n!=want)expected=false;
        r.measurements.push_back({"patch_count_"+std::to_string(i),name+" count",double(n)});msg<<name<<": "<<n<<" | ";
    }
    if(revert){cv::bitwise_not(combined,combined);cv::bitwise_and(combined,search,combined);total=count(combined,search,hole,area,r.overlay,"Outside",cv::Scalar(255,255,255),draw);}
    r.value=total;r.valid=all;r.pass=all&&expected&&((judge==1&&!revert)?best>=0&&best==category:low<=total&&total<=high);
    r.message="Total: "+std::to_string(total)+" | "+msg.str()+(revert?"Outside ranges | ":"")+(r.pass?"OK":"NG");
    r.measurements.push_back({"patch_count_total","Total patch count",double(total)});
    return r;
}
}
