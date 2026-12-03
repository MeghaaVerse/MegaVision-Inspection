#include "roi_geometry.h"
#include <vector>

// Same statements as the former Wizard::roiImage(), split in two so the
// aligned crop (backend/fixture/roi_alignment.cpp) can reuse box and mask.

cv::Rect roiCropBox(const ROI& r, const cv::Size& image)
{
    cv::Rect bounds(0,0,image.width,image.height);
    return cv::boundingRect(std::vector<cv::Point>{{int(r.center.x()-r.width),int(r.center.y()-r.height)},{int(r.center.x()+r.width),int(r.center.y()+r.height)}})&bounds;
}

cv::Mat roiMask(const cv::Size& image, const ROI& r)
{
    cv::Mat mask(image.height,image.width,CV_8U,cv::Scalar(0));
    if(r.type==0){cv::Rect box(int(r.center.x()-r.width/2),int(r.center.y()-r.height/2),int(r.width),int(r.height));cv::rectangle(mask,box,cv::Scalar(255),cv::FILLED);}
    else if(r.type==1){cv::RotatedRect box(cv::Point2f(r.center.x(),r.center.y()),cv::Size2f(r.width,r.height),float(r.angle));cv::Point2f pts[4];box.points(pts);std::vector<cv::Point> ps;for(auto&p:pts)ps.emplace_back(cvRound(p.x),cvRound(p.y));cv::fillConvexPoly(mask,ps,cv::Scalar(255));}
    else{cv::ellipse(mask,cv::Point(cvRound(r.center.x()),cvRound(r.center.y())),cv::Size(cvRound(r.width/2),cvRound(r.height/2)),r.angle,0,360,cv::Scalar(255),-1);if(r.type==3)cv::circle(mask,cv::Point(cvRound(r.center.x()),cvRound(r.center.y())),cvRound(r.inner),cv::Scalar(0),-1);}
    return mask;
}

cv::Mat roiImage(const cv::Mat& image, const ROI& r)
{
    if(image.empty())return {};
    // Retain bounding box, masking non-ROI pixels to zero; preserves ellipse/ring/rotation.
    cv::Mat mask=roiMask(image.size(),r);
    cv::Rect box=roiCropBox(r,image.size());
    if(box.empty())return {};cv::Mat output(image.rows,image.cols,image.type(),cv::Scalar::all(0));image.copyTo(output,mask);return output(box).clone();
}
