#include "sv_line_detection.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
namespace ns_sv_line_detection {
static cv::Point2f localToGlobal(const cv::Point2f& p,const cv::RotatedRect& r){
    double a=r.angle*CV_PI/180.;return r.center+cv::Point2f(float(p.x*std::cos(a)-p.y*std::sin(a)),float(p.x*std::sin(a)+p.y*std::cos(a)));
}
Result run(const cv::Mat& src,const Args& cfg){
    Result result;
    if(src.empty()){result.message="Image empty";return result;}
    cv::Mat gray;
    if(src.channels()==3)cv::cvtColor(src,gray,cv::COLOR_BGR2GRAY);
    else if(src.channels()==4)cv::cvtColor(src,gray,cv::COLOR_BGRA2GRAY);
    else if(src.channels()==1)gray=src;
    else {result.message="Unsupported image channels";return result;}
    if(gray.depth()!=CV_8U){cv::Mat b;gray.convertTo(b,CV_8U);gray=b;}
    cv::cvtColor(gray,result.overlay,cv::COLOR_GRAY2BGR);
    auto r=cfg.search;
    float hw=r.size.width/2.f,hh=r.size.height/2.f;
    if(hw<4||hh<4){result.message="Search rectangle too small";return result;}
    cv::Point2f corners[4];r.points(corners);for(int i=0;i<4;i++)cv::line(result.overlay,corners[i],corners[(i+1)%4],cv::Scalar(255,0,0),2,cv::LINE_AA);
    const int n=std::max(2,std::min(cfg.scan_count,200));result.scans=n;
    const bool acrossX=(cfg.direction==0||cfg.direction==1);
    const bool reverse=(cfg.direction==1||cfg.direction==3);
    const int samples=std::max(8,int(std::round(2*(acrossX?hw:hh))));
    const int strength=std::max(4,int(std::round(85.-0.75*std::max(1,std::min(100,cfg.sensitivity)))));
    std::vector<cv::Point2f> found;found.reserve(n);
    for(int i=0;i<n;++i){
        float t=float(i+0.5)/float(n);
        float secondary=(2*t-1)*(acrossX?hh:hw);
        bool hasPrevious=false;int previous=0;cv::Point2f previousPt;
        float bestStrength=-1;cv::Point2f bestPoint;
        for(int j=0;j<=samples;++j){
            float progress=float(j)/float(samples);
            if(reverse)progress=1-progress;
            float primary=(2*progress-1)*(acrossX?hw:hh);
            cv::Point2f loc=acrossX?cv::Point2f(primary,secondary):cv::Point2f(secondary,primary);
            cv::Point2f pt=localToGlobal(loc,r);
            int x=cvRound(pt.x),y=cvRound(pt.y);
            if(x<0||y<0||x>=gray.cols||y>=gray.rows){hasPrevious=false;continue;}
            int val=gray.at<uchar>(y,x);
            if(hasPrevious){int diff=val-previous;
                bool polarityOk=(cfg.polarity==0?diff>0:cfg.polarity==1?diff<0:diff!=0);
                if(polarityOk && std::abs(diff)>=strength && std::abs(diff)>bestStrength){bestStrength=float(std::abs(diff));bestPoint=(pt+previousPt)*0.5f;}
            }
            previous=val;previousPt=pt;hasPrevious=true;
        }
        if(bestStrength>=0){found.push_back(bestPoint);cv::circle(result.overlay,bestPoint,2,cv::Scalar(0,255,255),-1,cv::LINE_AA);}
    }
    result.hits=int(found.size());
    if(found.size()<2){result.message="No sufficient transitions found";return result;}
    cv::Vec4f fit;cv::fitLine(found,fit,cv::DIST_WELSCH,0,0.01,0.01);
    std::vector<cv::Point2f> inliers;
    for(const auto&p:found)if(std::abs(fit[1]*(p.x-fit[2])-fit[0]*(p.y-fit[3]))<=std::max(0.5,cfg.max_fit_error))inliers.push_back(p);
    result.rate=100.0*inliers.size()/n;
    result.edge_points=inliers;
    if(inliers.size()>=2){
        cv::fitLine(inliers,fit,cv::DIST_WELSCH,0,0.01,0.01);
        float mn=1e9f,mx=-1e9f;
        for(const auto&p:inliers){float u=(p.x-fit[2])*fit[0]+(p.y-fit[3])*fit[1];mn=std::min(mn,u);mx=std::max(mx,u);}
        result.a=cv::Point2f(fit[2]+mn*fit[0],fit[3]+mn*fit[1]);result.b=cv::Point2f(fit[2]+mx*fit[0],fit[3]+mx*fit[1]);
        cv::line(result.overlay,result.a,result.b,cv::Scalar(0,255,0),3,cv::LINE_AA);
    }
    result.decision=(inliers.size()>=2 && result.rate>=std::max(0.0,std::min(100.0,cfg.line_rate)))?1:-1;
    char txt[160];std::snprintf(txt,sizeof(txt),"LINE %s  rate %.1f%% (%d/%d)",result.decision==1?"OK":"NG",result.rate,int(inliers.size()),n);
    result.message=txt;
    cv::putText(result.overlay,txt,cv::Point(10,std::max(22,gray.rows/30)),cv::FONT_HERSHEY_SIMPLEX,0.65,result.decision==1?cv::Scalar(0,200,0):cv::Scalar(0,0,255),2);
    return result;
}
}
