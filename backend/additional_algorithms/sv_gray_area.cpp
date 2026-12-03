#include "sv_gray_area.h"
#include <algorithm>
#include <cmath>
namespace sv_gray_area {
vizalg::Result run(const cv::Mat& image, const vizalg::Config& config,
                   cv::Rect roi, int& masterArea, bool teach,
                   double minValue, double maxValue) {
    vizalg::Result r;
    if(image.empty()) { r.message="Empty image"; return r; }
    roi &= cv::Rect(0,0,image.cols,image.rows);
    if(roi.empty()){r.message="Invalid rectangular ROI";return r;}
    if(image.type()!=CV_8UC1){
        r.message="Requires 8-bit single-channel binary input; add Threshold in Preprocessing";
        return r;
    }
    r.overlay=vizalg::bgr(image);
    const cv::Mat bin=image(roi);
    // Validate only; do not modify or threshold the supplied mask.
    cv::Mat nonzero,non255;
    cv::compare(bin,0,nonzero,cv::CMP_NE);
    cv::compare(bin,255,non255,cv::CMP_NE);
    if(cv::countNonZero(nonzero & non255)>0){
        r.message="Requires binary input (0/255); add Threshold in Preprocessing";
        return r;
    }
    auto p=[&](size_t n,double fallback){return vizalg::param(config,n,fallback);};
    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(bin.clone(),contours,cv::RETR_EXTERNAL,cv::CHAIN_APPROX_NONE);
    std::vector<std::pair<double,int>> candidates;
    double lo=std::max(0.,p(1,0)),hi=std::max(lo,p(2,99999999));
    for(int i=0;i<int(contours.size());++i){
        double a=std::abs(cv::contourArea(contours[i]));
        if(a>=lo&&a<=hi)candidates.emplace_back(a,i);
    }
    std::stable_sort(candidates.begin(),candidates.end(),[](const std::pair<double,int>&a,const std::pair<double,int>&b){return a.first>b.first;});
    const bool areaMode=p(5,0)!=0;
    cv::Mat mask=cv::Mat::zeros(bin.size(),CV_8UC1);
    int area=0;
    if(!candidates.empty()){
        int rank=std::max(1,std::min(int(candidates.size()),int(p(4,1))));
        cv::drawContours(mask,contours,candidates[rank-1].second,cv::Scalar(255),cv::FILLED);
        area=cv::countNonZero(mask);
    }
    if(teach)masterArea=area;
    double similarity=masterArea>0?std::max(0.,100.*(1.-std::abs(double(area)-masterArea)/masterArea)):0.;
    similarity=p(3,0)==1?std::round(similarity):std::round(similarity*10.)/10.;
    // Preserve donor's area output convention (above 100000, divide by ten).
    double areaOutput=area>100000?std::round(area/10.):area;
    r.valid=areaMode||masterArea>0;
    r.value=areaMode?areaOutput:similarity;
    r.pass=teach?area>0:(areaMode?(areaOutput>=minValue&&areaOutput<=maxValue):(area>0&&masterArea>0&&similarity>=p(0,95)));
    r.message=teach?(area>0?"Master area stored: "+std::to_string(area):"No valid blob to teach"):
        (!r.valid?"Teach reference first":("Area="+std::to_string(area)+" px | "+(areaMode?"Output="+std::to_string(int(areaOutput)):"Similarity="+std::to_string(similarity)+"%")));
    if(area>0){
        cv::Mat target=r.overlay(roi),color=target.clone();
        color.setTo(r.pass?cv::Scalar(0,255,0):cv::Scalar(0,0,255),mask);
        cv::addWeighted(color,.65,target,.35,0,target);
        std::vector<std::vector<cv::Point>> selected;
        cv::findContours(mask.clone(),selected,cv::RETR_EXTERNAL,cv::CHAIN_APPROX_SIMPLE);
        cv::drawContours(target,selected,-1,cv::Scalar(0,255,255),2);
    }
    cv::rectangle(r.overlay,roi,r.pass?cv::Scalar(0,255,0):cv::Scalar(0,0,255),2);
    return r;
}
}
