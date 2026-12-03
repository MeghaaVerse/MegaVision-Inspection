#include "sv_vizbot_color_count.h"
#include <algorithm>
#include <cmath>
#include <array>
namespace sv_color_count {
namespace {
int bounded(int x,int lo,int hi){return std::max(lo,std::min(hi,x));}
int percentile(const std::array<int,256>& hist,int n,double f){
    const int index=int(std::round(f*(n-1)));int total=0;
    for(int i=0;i<256;++i){total+=hist[i];if(total>index)return i;}
    return 255;
}
bool train(const cv::Mat& image,cv::Rect roi,Model& m){
    roi &= cv::Rect(0,0,image.cols,image.rows);
    if(roi.empty())return false;
    cv::Mat hsv;cv::cvtColor(image(roi),hsv,cv::COLOR_BGR2HSV);
    std::array<std::array<int,256>,3> hist{};int n=0;
    for(int y=0;y<hsv.rows;++y){
        const auto* row=hsv.ptr<cv::Vec3b>(y);
        for(int x=0;x<hsv.cols;++x){const auto& p=row[x];
            if(p[1]<20||p[2]<20)continue;
            for(int c=0;c<3;++c)++hist[c][p[c]];
            ++n;
        }
    }
    if(n<10)return false;
    for(int c=0;c<3;++c){
        m.lower[c]=uchar(percentile(hist[c],n,.05));
        m.upper[c]=uchar(percentile(hist[c],n,.95));
    }
    m.valid=true;return true;
}
}
vizalg::Result run(const cv::Mat& image,cv::Rect detection,const std::vector<cv::Rect>& samples,
                  Master& master,bool teach,int minArea,int sensitivity,int category,
                  int minCount,int maxCount,int cleanup,bool drawDetection){
    vizalg::Result r;
    if(image.empty()||image.type()!=CV_8UC3){r.message="Color Count requires 8-bit BGR input; preserve color in Preprocessing";return r;}
    r.overlay=image.clone();
    detection &= cv::Rect(0,0,image.cols,image.rows);
    if(detection.empty()){r.message="Invalid detection ROI";return r;}
    if(drawDetection)cv::rectangle(r.overlay,detection,cv::Scalar(0,165,255),2);
    if(teach){
        if(samples.empty()||samples.size()>16){r.message="Select 1 to 16 color samples";return r;}
        Master next;next.colors.resize(samples.size());
        for(size_t i=0;i<samples.size();++i){
            if(!train(image,samples[i],next.colors[i])){
                r.message="Color"+std::to_string(i+1)+": insufficient valid color pixels";return r;
            }
        }
        master=std::move(next);
    }
    if(category<0||category>=int(master.colors.size())||!master.colors[category].valid){
        r.message="Selected color is not taught";return r;
    }
    cv::Mat hsv,mask;cv::cvtColor(image(detection),hsv,cv::COLOR_BGR2HSV);
    int tol=5*(bounded(sensitivity,0,2)+1);
    const auto& m=master.colors[category];
    cv::Scalar lo,hi;
    for(int c=0;c<3;++c){int max=c==0?179:255;lo[c]=bounded(int(m.lower[c])-tol,0,max);hi[c]=bounded(int(m.upper[c])+tol,0,max);}
    cv::inRange(hsv,lo,hi,mask);
    // This mask does not exist during the shared preprocessing phase.
    if(cleanup!=0){
        auto kernel=cv::getStructuringElement(cv::MORPH_RECT,cv::Size(3,3));
        if(cleanup==1||cleanup==3)cv::morphologyEx(mask,mask,cv::MORPH_OPEN,kernel);
        if(cleanup==2||cleanup==3)cv::morphologyEx(mask,mask,cv::MORPH_CLOSE,kernel);
    }
    cv::Mat labels,stats,centroids;
    int n=cv::connectedComponentsWithStats(mask,labels,stats,centroids,8,CV_32S);
    int count=0;minArea=std::max(1,minArea);
    for(int i=1;i<n;++i){
        if(stats.at<int>(i,cv::CC_STAT_AREA)<minArea)continue;
        ++count;
        cv::Rect box(stats.at<int>(i,cv::CC_STAT_LEFT)+detection.x,stats.at<int>(i,cv::CC_STAT_TOP)+detection.y,
                     stats.at<int>(i,cv::CC_STAT_WIDTH),stats.at<int>(i,cv::CC_STAT_HEIGHT));
        cv::rectangle(r.overlay,box,cv::Scalar(0,255,0),2);
    }
    r.valid=true;r.value=count;
    minCount=std::max(0,minCount);maxCount=std::max(minCount,maxCount);
    r.pass=count>=minCount&&count<=maxCount;
    r.message=(teach?"Colors taught | ":"")+std::string("Color")+std::to_string(category+1)+" count: "+std::to_string(count)+(r.pass?" | OK":" | NG");
    cv::putText(r.overlay,r.message,cv::Point(10,24),cv::FONT_HERSHEY_SIMPLEX,.55,r.pass?cv::Scalar(0,255,0):cv::Scalar(0,0,255),2);
    return r;
}
}
