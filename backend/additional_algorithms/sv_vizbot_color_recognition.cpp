#include "sv_vizbot_color_recognition.h"
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <sstream>
namespace sv_color_recognition {
static float percentile(std::vector<float> v,double p){
    std::sort(v.begin(),v.end());return v[size_t(std::round(p*(v.size()-1)))];
}
static float hueDiff(float a,float b){float d=std::abs(a-b);return std::min(d,180.f-d);}
static bool train(const cv::Mat& bgr,Model& m){
    cv::Mat hsv;cv::cvtColor(bgr,hsv,cv::COLOR_BGR2HSV);
    std::vector<float> h,s,v;double x=0,y=0;
    for(int r=0;r<hsv.rows;++r)for(int c=0;c<hsv.cols;++c){
        const auto p=hsv.at<cv::Vec3b>(r,c);
        if(p[1]<20||p[2]<20)continue;
        double a=p[0]*2.*CV_PI/180.;x+=std::cos(a);y+=std::sin(a);
        h.push_back(p[0]);s.push_back(p[1]);v.push_back(p[2]);
    }
    if(h.size()<10)return false;
    double a=std::atan2(y,x);if(a<0)a+=2.*CV_PI;
    m.center=cv::Vec3f(float(a*180./(2.*CV_PI)),percentile(s,.5),percentile(v,.5));
    for(size_t i=0;i<h.size();++i){h[i]=hueDiff(h[i],m.center[0]);s[i]=std::abs(s[i]-m.center[1]);v[i]=std::abs(v[i]-m.center[2]);}
    m.spread=cv::Vec3f(std::max(2.f,percentile(h,.9)),std::max(10.f,percentile(s,.9)),std::max(10.f,percentile(v,.9)));
    m.valid=true;return true;
}
static cv::Mat maskFor(const cv::Mat& hsv,const Model& m,int sensitivity){
    float f=sensitivity<=0?.75f:sensitivity==1?1.f:1.25f;
    float ht=std::min(12.f,std::max(3.f,m.spread[0]*f+1)),st=std::min(40.f,std::max(12.f,m.spread[1]*f+4)),vt=std::min(55.f,std::max(15.f,m.spread[2]*f+5));
    cv::Mat mask(hsv.size(),CV_8UC1,cv::Scalar(0));
    for(int r=0;r<hsv.rows;++r)for(int c=0;c<hsv.cols;++c){
        const auto p=hsv.at<cv::Vec3b>(r,c);
        if(p[1]>=45&&p[2]>=25&&hueDiff(p[0],m.center[0])<=ht&&std::abs(p[1]-m.center[1])<=st&&std::abs(p[2]-m.center[2])<=vt)mask.at<uchar>(r,c)=255;
    }
    // Cleanup of learned-colour mask, not preprocessing of the input image.
    auto kernel=cv::getStructuringElement(cv::MORPH_ELLIPSE,cv::Size(3,3));
    cv::morphologyEx(mask,mask,cv::MORPH_OPEN,kernel);
    cv::morphologyEx(mask,mask,cv::MORPH_CLOSE,kernel);
    return mask;
}
vizalg::Result run(const cv::Mat& image,cv::Rect detection,const std::vector<cv::Rect>& samples,
                   const std::vector<std::string>& names,Master& master,int teachIndex,
                   double minimum,int sensitivity,int judge,int category,int thickness,bool drawBoxes){
    vizalg::Result r;
    if(image.type()!=CV_8UC3||image.empty()){r.message="Color Recognition requires 8-bit BGR input";return r;}
    r.overlay=image.clone();cv::Rect bounds(0,0,image.cols,image.rows);detection&=bounds;
    if(detection.empty()||samples.empty()||samples.size()>4){r.message="Invalid detection or sample ROI";return r;}
    auto name=[&](size_t i){return i<names.size()&&!names[i].empty()?names[i]:"Label "+std::to_string(i+1);};
    if(teachIndex>=0){
        if(size_t(teachIndex)>=samples.size()){r.message="Select a colour sample ROI first";return r;}
        cv::Rect sample=samples[teachIndex]&bounds;Model m;
        if(sample.empty()||!train(image(sample),m)){r.message=name(teachIndex)+": insufficient colour pixels";return r;}
        master.labels.resize(samples.size());master.labels[teachIndex]=m;
    }
    cv::Mat hsv;cv::cvtColor(image(detection),hsv,cv::COLOR_BGR2HSV);
    std::ostringstream details;details<<std::fixed<<std::setprecision(2);
    int best=-1;double score=0;cv::Mat bestMask;bool all=true;
    for(size_t i=0;i<samples.size();++i){
        if(i)details<<" | ";
        details<<name(i)<<": ";
        if(i>=master.labels.size()||!master.labels[i].valid){all=false;details<<"Not taught";continue;}
        cv::Mat mask=maskFor(hsv,master.labels[i],sensitivity);
        double s=100.*cv::countNonZero(mask)/double(hsv.total());details<<s<<"%";
        if(s>score){score=s;best=int(i);bestMask=mask;}
    }
    r.value=score;r.valid=all;
    r.pass=all&&best>=0&&score>=minimum&&(judge==0||best==category);
    std::ostringstream msg;msg<<std::fixed<<std::setprecision(2);
    if(teachIndex>=0)msg<<"Taught "<<name(teachIndex)<<" | ";
    msg<<"Recognized: "<<(best<0?"Unknown":name(size_t(best)))<<" ("<<score<<"%) | "<<(all?(r.pass?"OK":"NG"):"Teach remaining labels")<<" | "<<details.str();
    r.message=msg.str();
    if(!bestMask.empty()){
        cv::Mat region=r.overlay(detection),tint(region.size(),region.type(),cv::Scalar(0,255,0)),blend;
        cv::addWeighted(region,.65,tint,.35,0,blend);blend.copyTo(region,bestMask);
    }
    if(drawBoxes)cv::rectangle(r.overlay,detection,r.pass?cv::Scalar(0,220,0):cv::Scalar(0,0,255),std::max(1,thickness));
    return r;
}
}
