#include "sv_template_match.h"
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <sstream>
namespace sv_template_match {
namespace {
bool inside(const cv::RotatedRect& box, cv::Size size) {
    cv::Point2f p[4];box.points(p);
    for(auto& q:p)if(q.x<0||q.y<0||q.x>size.width||q.y>size.height)return false;
    return true;
}
void draw(cv::Mat& overlay,const cv::RotatedRect& box,const cv::Scalar& color){
    cv::Point2f p[4];box.points(p);
    for(int i=0;i<4;++i)cv::line(overlay,p[i],p[(i+1)%4],color,2);
}
cv::Mat upright(const cv::Mat& image,const cv::RotatedRect& roi,int w,int h){
    const double a=roi.angle*CV_PI/180.,c=std::cos(a),s=std::sin(a);
    const double x=(w-1)*.5,y=(h-1)*.5;
    cv::Matx23d inverse(c,-s,roi.center.x-c*x+s*y,s,c,roi.center.y-s*x-c*y);
    cv::Mat out;
    cv::warpAffine(image,out,inverse,cv::Size(w,h),cv::INTER_LINEAR|cv::WARP_INVERSE_MAP,cv::BORDER_CONSTANT);
    return out;
}
}
vizalg::Result run(const cv::Mat& image,const cv::RotatedRect& roi,
                  Master& master,bool teach,int margin,double minScore,double maxScore){
    vizalg::Result r;
    if(image.empty()){r.message="Empty image";return r;}
    if(image.type()!=CV_8UC1){r.message="Use BGR to Gray / Gray to 8-bit in Preprocessing";return r;}
    r.overlay=vizalg::bgr(image);
    if(!std::isfinite(roi.center.x)||!std::isfinite(roi.center.y)||
       !std::isfinite(roi.size.width)||!std::isfinite(roi.size.height)||!std::isfinite(roi.angle)||
       roi.size.width<8||roi.size.height<8||roi.size.width>image.cols+image.rows||
       roi.size.height>image.cols+image.rows||!inside(roi,image.size())){
        r.message="Template area must be at least 8 x 8 and inside image";return r;
    }
    const int w=cvRound(roi.size.width),h=cvRound(roi.size.height);
    if(teach){
        cv::Mat patch=upright(image,roi,w,h);
        cv::Scalar mean,sd;cv::meanStdDev(patch,mean,sd);
        if(sd[0]<1e-6){r.message="Teach failed: select a template with visible detail";return r;}
        master.patch=patch;master.frameSize=image.size();
    }
    if(master.patch.empty()){r.message="Template not taught";return r;}
    if(master.frameSize!=image.size()||master.patch.size()!=cv::Size(w,h)||master.patch.type()!=image.type()){
        r.message="Template geometry/resolution changed; teach again";return r;
    }
    margin=std::max(0,std::min(64,margin));
    cv::Mat search=upright(image,roi,w+2*margin,h+2*margin),scores;
    cv::matchTemplate(search,master.patch,scores,cv::TM_CCOEFF_NORMED);
    const double a=roi.angle*CV_PI/180.,c=std::cos(a),s=std::sin(a);
    double best=-2.;cv::RotatedRect found=roi;
    for(int y=0;y<scores.rows;++y)for(int x=0;x<scores.cols;++x){
        const double dx=x-margin,dy=y-margin;
        cv::RotatedRect candidate=roi;
        candidate.center+=cv::Point2f(float(c*dx-s*dy),float(s*dx+c*dy));
        if(!inside(candidate,image.size()))continue;
        double value=scores.at<float>(y,x);
        if(!std::isfinite(value))continue;
        if(value>best){best=value;found=candidate;}
    }
    if(best<-1.){r.message="No valid template location";return r;}
    r.valid=true;r.value=100.*std::max(0.,std::min(1.,best));
    r.pass=r.value>=minScore&&r.value<=maxScore;
    std::ostringstream msg;msg<<(teach?"Master taught | Self score: ":"Template score: ")<<std::fixed<<std::setprecision(2)<<r.value<<"% | "<<(r.pass?"OK":"NG");
    r.message=msg.str();
    draw(r.overlay,found,r.pass?cv::Scalar(0,255,0):cv::Scalar(0,0,255));
    cv::putText(r.overlay,r.message,cv::Point(std::max(0,found.boundingRect().x),std::max(16,found.boundingRect().y-5)),
        cv::FONT_HERSHEY_SIMPLEX,.55,r.pass?cv::Scalar(0,255,0):cv::Scalar(0,0,255),1);
    return r;
}
}
