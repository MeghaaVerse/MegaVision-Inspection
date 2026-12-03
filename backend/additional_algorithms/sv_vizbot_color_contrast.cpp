#include "sv_vizbot_color_contrast.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
namespace sv_color_contrast {
static cv::Mat histogram(const cv::Mat& bgr,int type,int brightness){
    cv::Mat hsv,hist;
    cv::cvtColor(bgr,hsv,cv::COLOR_BGR2HSV);
    const float hr[]={0,180},sr[]={0,256},vr[]={0,256};
    int channels[]={0,1,2},bins[]={50,60,60};
    const float* ranges[]={hr,sr,vr};
    int dims=brightness?3:2;
    if(type==1){
        dims=brightness?2:1;
        channels[1]=2; ranges[1]=vr;
        if(!brightness)bins[0]=180;
    }
    cv::calcHist(&hsv,1,channels,cv::Mat(),hist,dims,bins,ranges);
    cv::normalize(hist,hist,0,1,cv::NORM_MINMAX);
    return hist;
}
vizalg::Result run(const cv::Mat& image,cv::Rect detection,cv::Rect reference,
                   Master& master,bool teach,double minimumScore,double maximumScore,
                   int featureType,int brightness,bool drawBoxes){
    vizalg::Result r;
    if(image.empty() || (image.type()!=CV_8UC3 && image.type()!=CV_8UC1 && image.type()!=CV_8UC4)){
        r.message="Color Contrast requires an 8-bit image";return r;
    }
    if(image.channels()==1 && !brightness){
        r.message="Enable brightness for monochrome images";return r;
    }
    cv::Mat bgr=vizalg::bgr(image);
    r.overlay=bgr.clone();
    const cv::Rect bounds(0,0,bgr.cols,bgr.rows);
    detection &= bounds; reference &= bounds;
    if(detection.empty()){r.message="Invalid detection ROI";return r;}
    if(teach && reference.empty()){r.message="Invalid reference ROI";return r;}
    if(!teach && (master.patch.empty() || master.score<0)){r.message="Teach Reference Colour first";return r;}
    const cv::Mat patch=teach?bgr(reference):master.patch;
    const cv::Mat a=histogram(patch,featureType,brightness);
    const cv::Mat b=histogram(bgr(detection),featureType,brightness);
    const double corr=cv::compareHist(a,b,cv::HISTCMP_CORREL);
    if(!std::isfinite(corr)){r.message="Invalid histogram correlation";return r;}
    r.value=std::round(std::max(0.,std::min(100.,(corr+1.)*50.))*100.)/100.;
    if(teach){master.patch=patch.clone();master.score=r.value;}
    r.valid=true;
    const bool limitsValid=std::isfinite(minimumScore)&&std::isfinite(maximumScore)&&minimumScore>=0&&maximumScore<=100&&minimumScore<=maximumScore;
    r.pass=limitsValid&&r.value>=minimumScore&&r.value<=maximumScore;
    char msg[256];
    std::snprintf(msg,sizeof(msg),"%sMaster: %.2f%% | Current: %.2f%% | %s",teach?"Reference taught | ":"",master.score,r.value,!limitsValid?"Invalid score range (NG)":r.pass?"OK":"NG");
    r.message=msg;
    if(drawBoxes)cv::rectangle(r.overlay,detection,r.pass?cv::Scalar(0,220,0):cv::Scalar(0,0,255),2);
    return r;
}
}
