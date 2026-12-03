#include "spot_existence.h"
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <climits>
namespace sv_spot {
Result run(const cv::Mat& src,const Args& args){
    Result res;
    if(src.empty()){res.message="Empty image";return res;}
    cv::Mat grey;
    if(src.channels()==1)grey=src;
    else if(src.channels()==3)cv::cvtColor(src,grey,cv::COLOR_BGR2GRAY);
    else if(src.channels()==4)cv::cvtColor(src,grey,cv::COLOR_BGRA2GRAY);
    else {res.message="Unsupported image channels";return res;}
    if(grey.depth()!=CV_8U){res.message="Requires 8-bit preprocessed image";return res;}
    cv::Mat binaryMask=(grey!=0);
    // Do NOT threshold, invert, blur or morphologically filter here.
    cv::Mat diff; cv::compare(grey,0,diff,cv::CMP_NE);
    cv::Mat non255;cv::compare(grey,255,non255,cv::CMP_NE);
    if(cv::countNonZero(diff & non255)>0){res.message="Requires binary input (0/255); add Threshold in Preprocessing";return res;}
    cv::Rect bounds(0,0,src.cols,src.rows);
    cv::Rect r=args.roi.area()>0?args.roi & bounds:bounds;
    if(r.area()<=0){res.message="Invalid spot ROI";return res;}
    if(src.channels()==1)cv::cvtColor(src,res.overlay,cv::COLOR_GRAY2BGR);
    else if(src.channels()==4)cv::cvtColor(src,res.overlay,cv::COLOR_BGRA2BGR);
    else res.overlay=src.clone();
    cv::Mat labels,stats,centers;
    const int n=cv::connectedComponentsWithStats(binaryMask(r),labels,stats,centers,8,CV_32S);
    const int low=std::max(0,args.minArea), high=args.maxArea>0?args.maxArea:INT_MAX;
    for(int k=1;k<n;++k){int area=stats.at<int>(k,cv::CC_STAT_AREA);if(area<low||area>high)continue;
        ++res.count;
        cv::Rect rect(stats.at<int>(k,cv::CC_STAT_LEFT)+r.x,stats.at<int>(k,cv::CC_STAT_TOP)+r.y,stats.at<int>(k,cv::CC_STAT_WIDTH),stats.at<int>(k,cv::CC_STAT_HEIGHT));
        cv::rectangle(res.overlay,rect,cv::Scalar(0,230,60),2);
        cv::putText(res.overlay,std::to_string(area),cv::Point(rect.x,std::max(15,rect.y-4)),cv::FONT_HERSHEY_SIMPLEX,0.5,cv::Scalar(0,220,255),1);
    }
    res.valid=true;res.pass=args.existOK?res.count>=args.countThreshold:res.count<args.countThreshold;
    res.message="Spot count: "+std::to_string(res.count)+" | Threshold: "+std::to_string(args.countThreshold)+(res.pass?" | OK":" | NG");
    cv::rectangle(res.overlay,r,cv::Scalar(255,190,0),2);
    cv::putText(res.overlay,res.message,cv::Point(10,24),cv::FONT_HERSHEY_SIMPLEX,0.6,res.pass?cv::Scalar(0,210,0):cv::Scalar(0,0,220),2);
    return res;
}
}
