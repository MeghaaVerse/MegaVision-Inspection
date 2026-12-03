#include "sv_vizbot_color_measurement.h"
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <sstream>
namespace sv_color_measurement {
static cv::Mat toHSI(const cv::Mat& bgr){
    cv::Mat hsi(bgr.size(),CV_32FC3);
    for(int y=0;y<bgr.rows;++y)for(int x=0;x<bgr.cols;++x){
        auto p=bgr.at<cv::Vec3b>(y,x);float b=p[0]/255.f,g=p[1]/255.f,r=p[2]/255.f;
        float i=(r+g+b)/3.f,s=i>1e-8f?1.f-std::min(r,std::min(g,b))/i:0.f;
        float den=(r-g)*(r-g)+(r-b)*(g-b),h=0;
        if(den>1e-12f){float c=.5f*((r-g)+(r-b))/std::sqrt(den);h=std::acos(std::max(-1.f,std::min(1.f,c)));if(b>g)h=float(2*CV_PI)-h;h*=float(180/CV_PI);}
        hsi.at<cv::Vec3f>(y,x)=cv::Vec3f(h,s,i);
    }
    return hsi;
}
Result run(const cv::Mat& image,cv::Rect roi,int space,int statistic,int channel,int judge,double lo,double hi,int thickness,bool drawBox){
    Result r;
    if(image.empty()||image.depth()!=CV_8U||(image.channels()!=1&&image.channels()!=3&&image.channels()!=4)){r.message="Color Measurement requires an 8-bit image";return r;}
    r.overlay=vizalg::bgr(image);roi&=cv::Rect(0,0,image.cols,image.rows);
    if(roi.empty()){r.message="Invalid detection ROI";return r;}
    space=std::max(0,std::min(2,space));statistic=std::max(0,std::min(3,statistic));channel=std::max(0,std::min(2,channel));
    cv::Mat converted;
    if(space==2)converted=toHSI(r.overlay(roi));
    else cv::cvtColor(r.overlay(roi),converted,space==0?cv::COLOR_BGR2RGB:cv::COLOR_BGR2HSV);
    std::vector<cv::Mat> channels;cv::split(converted,channels);
    const char* spaces[]={"RGB","HSV","HSI"};
    const char* names[][3]={{"Red","Green","Blue"},{"Hue","Saturation","Value"},{"Hue","Saturation","Intensity"}};
    const char* stats[]={"Mean","Standard deviation","Minimum","Maximum"};
    for(int c=0;c<3;++c){
        cv::Scalar mean,sd;double min,max;cv::meanStdDev(channels[c],mean,sd);cv::minMaxLoc(channels[c],&min,&max);
        double values[]={mean[0],sd[0],min,max};
        for(int k=0;k<4;++k){
            std::string label=std::string(spaces[space])+" "+names[space][c]+" "+stats[k];
            r.measurements.push_back({"color_measure_"+std::to_string(space)+"_"+std::to_string(c)+"_"+std::to_string(k),label,values[k]});
            if(c==channel&&k==statistic)r.value=values[k];
        }
    }
    if(lo>hi)std::swap(lo,hi);
    r.valid=true;const bool inside=r.value>=lo&&r.value<=hi;
    r.pass=std::isfinite(lo)&&std::isfinite(hi)&&(judge==0?inside:!inside);
    std::ostringstream msg;msg<<spaces[space]<<" "<<names[space][channel]<<" "<<stats[statistic]<<": "<<std::fixed<<std::setprecision(4)<<r.value<<" | "<<(r.pass?"OK":"NG");r.message=msg.str();
    if(drawBox)cv::rectangle(r.overlay,roi,r.pass?cv::Scalar(0,220,0):cv::Scalar(0,0,255),std::max(1,thickness));
    return r;
}
}
