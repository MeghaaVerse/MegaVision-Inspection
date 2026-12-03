#include "sv_preprocessing.h"
#include <algorithm>
#include <cmath>
#include <exception>

namespace ns_sv_preprocessing {
namespace {
int odd(int v) { v = std::max(1, std::min(v, 99)); return v % 2 ? v : v + 1; }
int bounded(int v, int low, int high) { return std::max(low, std::min(high, v)); }
cv::Mat gray8(const cv::Mat& src) {
    cv::Mat a, b;
    if (src.channels() == 1) a = src;
    else if (src.channels() == 3) cv::cvtColor(src, a, cv::COLOR_BGR2GRAY);
    else if (src.channels() == 4) cv::cvtColor(src, a, cv::COLOR_BGRA2GRAY);
    else CV_Error(cv::Error::StsBadArg, "Unsupported channel count");
    if (a.depth() == CV_8U) return a;
    a.convertTo(b, CV_8U); return b;
}
cv::Mat byteImage(const cv::Mat& src) {
    if (src.depth() == CV_8U) return src;
    cv::Mat out; src.convertTo(out, CV_MAKETYPE(CV_8U,src.channels())); return out;
}
cv::Mat kernelOf(const sv_preprocessing_step& p) {
    const int shape = p.kernel_shape == 1 ? cv::MORPH_ELLIPSE : p.kernel_shape == 2 ? cv::MORPH_CROSS : cv::MORPH_RECT;
    return cv::getStructuringElement(shape, cv::Size(odd(p.kernel_size), odd(p.kernel_size)));
}
cv::Mat thresholdManual(const cv::Mat& src, const sv_preprocessing_step& p) {
    cv::Mat out, gray = gray8(src);
    int lo = bounded(p.min_thresh,0,255), hi = bounded(p.max_thresh,0,255);
    if (lo > hi) std::swap(lo,hi);
    cv::inRange(gray, cv::Scalar(lo), cv::Scalar(hi), out);
    if(p.part_dark) cv::bitwise_not(out,out);
    return out;
}
cv::Mat percentileStretch(const cv::Mat& src, const sv_preprocessing_step& p) {
    cv::Mat gray = gray8(src), hist;
    int bins=256; float range[]={0,256}; const float* ranges[]={range};
    cv::calcHist(&gray,1,nullptr,cv::Mat(),hist,1,&bins,ranges,true,false);
    const double n = static_cast<double>(gray.total());
    double lowT=std::max(0.0,std::min(100.0,p.stretch_low_percent))*n/100.0;
    double highT=std::max(0.0,std::min(100.0,p.stretch_high_percent))*n/100.0;
    if(lowT >= highT) CV_Error(cv::Error::StsBadArg,"Invalid histogram stretch percentiles");
    double sum=0; int lo=0,hi=255; bool foundLow=false;
    for(int i=0;i<256;i++) { sum+=hist.at<float>(i);
        if(!foundLow && sum>=lowT){lo=i;foundLow=true;}
        if(sum>=highT){hi=i;break;}
    }
    if(hi<=lo) return gray.clone();
    cv::Mat lut(1,256,CV_8U);
    for(int i=0;i<256;i++) lut.at<uchar>(i)=cv::saturate_cast<uchar>((i-lo)*255.0/(hi-lo));
    cv::Mat dst; cv::LUT(gray,lut,dst); return dst;
}
cv::Mat apply(const cv::Mat& src, const sv_preprocessing_step& p) {
    cv::Mat out, a;
    const int it = bounded(p.iterations,1,30);
    switch(p.op) {
    case Op::Manual: return thresholdManual(src,p);
    case Op::Otsu: {
        cv::threshold(gray8(src),out,0,255,(p.part_dark?cv::THRESH_BINARY_INV:cv::THRESH_BINARY)|cv::THRESH_OTSU);
        return out;
    }
    case Op::ColorThreshold: {
        if(src.channels() != 3 && src.channels()!=4) CV_Error(cv::Error::StsBadArg,"Color threshold needs BGR/BGRA input");
        if(src.channels()==4) cv::cvtColor(src,a,cv::COLOR_BGRA2BGR); else a=byteImage(src);
        if(p.color_space == 1) cv::cvtColor(a,a,cv::COLOR_BGR2HSV);
        else if(p.color_space != 0) CV_Error(cv::Error::StsBadArg,"Unknown color space");
        cv::inRange(a,p.color_min,p.color_max,out);
        if(p.part_dark) cv::bitwise_not(out,out);
        return out;
    }
    case Op::ComponentSize: {
        // Accept a pre-thresholded 8-bit single-channel mask. No extra threshold is applied.
        if(src.channels()!=1 || src.depth()!=CV_8U)
            CV_Error(cv::Error::StsBadArg,"Component Size Filter requires an 8-bit grayscale/binary image; add Threshold or Otsu first");
        cv::Mat binary;
        cv::compare(src,cv::Scalar(0),binary,cv::CMP_NE);
        if(p.component_invert) cv::bitwise_not(binary,binary);
        cv::Mat labels,stats,centroids;
        int count=cv::connectedComponentsWithStats(binary,labels,stats,centroids,
              p.component_connectivity==4?4:8,CV_32S);
        cv::Mat kept=cv::Mat::zeros(binary.size(),CV_8UC1);
        const int minArea=std::max(0,p.component_min_area);
        const int maxArea=p.component_max_area;
        for(int id=1;id<count;++id){
            const int area=stats.at<int>(id,cv::CC_STAT_AREA);
            if(area<minArea || (maxArea>0 && area>maxArea)) continue;
            cv::Mat componentMask;
            cv::compare(labels,cv::Scalar(id),componentMask,cv::CMP_EQ);
            kept.setTo(255,componentMask);
        }
        if(p.component_invert) cv::bitwise_not(kept,kept);
        return kept;
    }
    case Op::Erode: cv::erode(src,out,kernelOf(p),cv::Point(-1,-1),it);return out;
    case Op::Dilate: cv::dilate(src,out,kernelOf(p),cv::Point(-1,-1),it);return out;
    case Op::Open: case Op::Close: case Op::Gradient: case Op::TopHat: case Op::BlackHat: {
        int mode = p.op==Op::Open?cv::MORPH_OPEN:p.op==Op::Close?cv::MORPH_CLOSE:p.op==Op::Gradient?cv::MORPH_GRADIENT:p.op==Op::TopHat?cv::MORPH_TOPHAT:cv::MORPH_BLACKHAT;
        cv::morphologyEx(src,out,mode,kernelOf(p),cv::Point(-1,-1),it); return out;
    }
    case Op::ExtractBorder: {
        cv::erode(src,a,kernelOf(p),cv::Point(-1,-1),it);
        cv::subtract(src,a,out);return out; // inner border
    }
    case Op::Gaussian: cv::GaussianBlur(src,out,cv::Size(odd(p.kernel_size),odd(p.kernel_size)),std::max(0.0,p.sigma));return out;
    case Op::Median: cv::medianBlur(src,out,std::max(3,odd(p.kernel_size)));return out;
    case Op::Sharpen: {
        cv::GaussianBlur(src,a,cv::Size(3,3),0);
        cv::addWeighted(src,1.0+p.strength,a,-p.strength,0,out);return out;
    }
    case Op::EdgeEnhance: {
        cv::Laplacian(gray8(src),a,CV_16S,3);
        cv::Mat b; a.convertTo(b,CV_32F);
        cv::Mat f; gray8(src).convertTo(f,CV_32F);
        f -= static_cast<float>(p.strength)*b;
        f.convertTo(out,CV_8U);return out;
    }
    case Op::SobelX: cv::Sobel(gray8(src),a,CV_16S,1,0,odd(std::max(3,p.kernel_size)));cv::convertScaleAbs(a,out);return out;
    case Op::SobelY: cv::Sobel(gray8(src),a,CV_16S,0,1,odd(std::max(3,p.kernel_size)));cv::convertScaleAbs(a,out);return out;
    case Op::Laplacian: cv::Laplacian(gray8(src),a,CV_16S,odd(std::max(3,p.kernel_size)));cv::convertScaleAbs(a,out);return out;
    case Op::Canny: cv::Canny(gray8(src),out,p.threshold1,p.threshold2,3);return out;
    case Op::AutoCanny: {
        cv::Mat gray=gray8(src);double m=cv::mean(gray)[0];
        int low=std::max(20,int(.66*m)),high=std::max(low+10,int(1.5*m));
        cv::Canny(gray,out,low,high,3);return out;
    }
    case Op::Normalize: {
        double lo=std::max(0.0,std::min(255.0,p.norm_low)), hi=std::max(0.0,std::min(255.0,p.norm_high));
        if(lo>=hi) CV_Error(cv::Error::StsBadArg,"Invalid normalization range");
        cv::normalize(src,out,lo,hi,cv::NORM_MINMAX);return out;
    }
    case Op::CLAHE: {
        cv::Ptr<cv::CLAHE> c=cv::createCLAHE(std::max(0.1,p.clip_limit),cv::Size(bounded(p.tile_size,1,64),bounded(p.tile_size,1,64)));
        c->apply(gray8(src),out);return out;
    }
    case Op::HistStretch: return percentileStretch(src,p);
    case Op::HistEqualize: cv::equalizeHist(gray8(src),out);return out;
    case Op::GrayNormalize8: {
        cv::Mat gray;
        if(src.channels()==1)gray=src;
        else if(src.channels()==3)cv::cvtColor(src,gray,cv::COLOR_BGR2GRAY);
        else if(src.channels()==4)cv::cvtColor(src,gray,cv::COLOR_BGRA2GRAY);
        else CV_Error(cv::Error::StsBadArg,"Unsupported channel count");
        if(gray.depth()==CV_8U)return gray.clone();
        double lo,hi;cv::minMaxLoc(gray,&lo,&hi);
        if(hi>lo)gray.convertTo(out,CV_8U,255./(hi-lo),-lo*255./(hi-lo));
        else gray.convertTo(out,CV_8U);
        return out;
    }
    case Op::ExtractColorPlane: {
        if(src.channels()!=3 && src.channels()!=4) CV_Error(cv::Error::StsBadArg,"Color plane requires color input");
        cv::extractChannel(src,out,bounded(p.color_channel,0,2));return out;
    }
    case Op::BGR2Gray: return gray8(src).clone();
    case Op::Mirror: cv::flip(src,out,p.flip_code);return out;
    case Op::Rotate: {
        cv::Mat m=cv::getRotationMatrix2D(cv::Point2f((src.cols-1)/2.f,(src.rows-1)/2.f),p.angle_deg,p.scale);
        cv::warpAffine(src,out,m,src.size(),cv::INTER_LINEAR,cv::BORDER_CONSTANT,cv::Scalar());return out;
    }
    case Op::CropROI: {
        cv::Rect bounds(0,0,src.cols,src.rows), r=p.crop & bounds;
        if(r.empty()) CV_Error(cv::Error::StsBadArg,"Crop ROI empty/outside image");
        return src(r).clone();
    }
    case Op::Affine: cv::warpAffine(src,out,cv::Mat(p.affine),src.size(),cv::INTER_LINEAR,cv::BORDER_CONSTANT);return out;
    case Op::Perspective: cv::warpPerspective(src,out,cv::Mat(p.perspective),src.size(),cv::INTER_LINEAR,cv::BORDER_CONSTANT);return out;
    }
    CV_Error(cv::Error::StsBadArg,"Unknown operation identifier");
}
}

bool run_pipeline(const cv::Mat& input, const std::vector<sv_preprocessing_step>& steps,
                  cv::Mat& output, std::string& error, std::vector<cv::Mat>* previews) {
    output.release(); error.clear();
    if(previews) previews->clear();
    if(input.empty()) {error="Input image is empty";return false;}
    cv::Mat current=input.clone();
    for(size_t i=0;i<steps.size();++i) {
        if(!steps[i].enabled) continue;
        try {current=apply(current,steps[i]);}
        catch(const cv::Exception& e){error="Stage "+std::to_string(i)+": "+e.what();return false;}
        catch(const std::exception& e){error="Stage "+std::to_string(i)+": "+e.what();return false;}
        if(current.empty()){error="Stage "+std::to_string(i)+" returned empty image";return false;}
        if(previews) previews->push_back(current.clone());
    }
    output=current;
    return true;
}

double sv_preprocessing(cv::Mat _img, cv::Rect rt, sv_preprocessing_args& info1,
                        cv::Mat& OverlayImage, std::string filename) {
    (void)filename;
    info1.processed_image.release(); info1.stage_previews.clear(); info1.last_error.clear();
    if(_img.empty()) {info1.last_error="Input empty";return -1;}
    cv::Rect bounds(0,0,_img.cols,_img.rows);
    if(rt.width<=0 || rt.height<=0) rt=bounds;
    const cv::Rect r=rt & bounds;
    if(r.empty()){info1.last_error="ROI outside image";return -1;}
    info1.processed_roi=r;
    std::vector<sv_preprocessing_step> steps=info1.steps;
    if(steps.empty()) {
        if(info1.threshold_mode != 0 && info1.threshold_mode != 1){info1.last_error="Invalid threshold_mode";return -1;}
        sv_preprocessing_step s;
        s.op=info1.threshold_mode==0?Op::Manual:Op::Otsu;
        s.min_thresh=info1.min_thresh;s.max_thresh=info1.max_thresh;s.part_dark=info1.part_dark;
        steps.push_back(s);
    }
    if(!run_pipeline(_img(r),steps,info1.processed_image,info1.last_error,
                     info1.collect_previews?&info1.stage_previews:nullptr)) return -1;
    if(OverlayImage.empty()) {
        if(_img.channels()==1) cv::cvtColor(byteImage(_img),OverlayImage,cv::COLOR_GRAY2BGR);
        else if(_img.channels()==4) cv::cvtColor(byteImage(_img),OverlayImage,cv::COLOR_BGRA2BGR);
        else OverlayImage=byteImage(_img).clone();
    } else if(OverlayImage.channels()==1) cv::cvtColor(OverlayImage,OverlayImage,cv::COLOR_GRAY2BGR);
    if(info1.display){
        cv::rectangle(OverlayImage,r,cv::Scalar(255,0,0),2);
        cv::Mat preview=info1.processed_image;
        if(preview.depth()!=CV_8U) preview=byteImage(preview);
        cv::Mat disp;
        cv::resize(preview,disp,cv::Size(800,600),0,0,cv::INTER_NEAREST);
#ifdef SV_PREPROCESSING_SHOW_WINDOW
        // Opt-in debug window. Off by default: cv::imshow pulls in OpenCV's
        // highgui, which on some systems is built against a different Qt
        // major version than the app and crashes it at start-up when both
        // Qts load into one process. The wizard never calls this function.
        cv::imshow("SV_PREPROCESSING_THRESHOLD",disp);
#endif
    }
    return 1;
}

double sv_preprocessing_caller(cv::Mat _img, cv::Rect rt,
                               cv::Mat& OverlayImage, std::string img_name) {
    sv_preprocessing_args info1;
    // Legacy caller uses default Manual Threshold. Replace with UI-loaded args to run saved steps.
    return sv_preprocessing(_img,rt,info1,OverlayImage,img_name);
}
} // namespace ns_sv_preprocessing
