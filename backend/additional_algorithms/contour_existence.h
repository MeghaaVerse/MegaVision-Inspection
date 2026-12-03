#pragma once
#include "algorithm_api.h"
#include "sv_contour_match.h"
#include "../measurements/measurement_registry.h"
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <sstream>
#include <utility>

namespace sv_contour_existence {
// Points are in the coordinates of the processed source image, not the ROI.
struct Contour {
    std::vector<cv::Point> points;
    double area=0, perimeter=0;
    int depth=0;
};
struct Result : vizalg::Result {
    std::vector<Contour> contours;
    std::vector<vision_measure::Entry> measurements{
        {"contour_shape_match_score", "Shape Match Score (1–100)", vision_measure::unavailable()}
    };
};
inline Result run(const cv::Mat& image, cv::Rect roi, const vizalg::Config& cfg,
                  const sv_contour_match::Master& master = {},
                  sv_contour_match::Master* teachMaster = nullptr) {
    Result r;
    if(image.empty()) {r.message="Empty image";return r;}
    roi &= cv::Rect(0,0,image.cols,image.rows);
    if(roi.empty()) {r.message="Invalid rectangular ROI";return r;}
    if(image.depth()!=CV_8U || (image.channels()!=1 && image.channels()!=3 && image.channels()!=4)){
        r.message="Requires 8-bit gray, BGR or BGRA image";return r;
    }
    auto p=[&](int i,double d){return vizalg::param(cfg,i,d);};
    auto integer=[&](int i,int d,int lo,int hi){return int(std::round(std::max(double(lo),std::min(double(hi),p(i,d)))));};
    const bool shapeMatch = integer(22,0,0,1) != 0;
    cv::Mat gray,mask; 
    if(image.channels()==1) gray=image(roi).clone();
    else cv::cvtColor(image(roi),gray,image.channels()==4?cv::COLOR_BGRA2GRAY:cv::COLOR_BGR2GRAY);
    if(image.channels()==4)cv::cvtColor(image,r.overlay,cv::COLOR_BGRA2BGR);
    else r.overlay=vizalg::bgr(image);
    int mode=integer(0,1,0,4), polarity=integer(1,0,0,2);
    if(mode==0){
        cv::Mat a,b;cv::compare(gray,0,a,cv::CMP_NE);cv::compare(gray,255,b,cv::CMP_NE);
        if(cv::countNonZero(a&b)){r.message="Binary mode requires 0/255 input; choose Otsu or Fixed threshold";return r;}
        mask=gray.clone();
    }else if(mode==1 || mode==2){
        cv::threshold(gray,mask,integer(2,128,0,255),255,cv::THRESH_BINARY|(mode==1?cv::THRESH_OTSU:0));
    }else if(mode==3){
        int block=2*integer(4,7,1,50)+1;
        cv::adaptiveThreshold(gray,mask,255,cv::ADAPTIVE_THRESH_GAUSSIAN_C,cv::THRESH_BINARY,block,p(5,5));
    }else{
        int low=integer(6,50,0,255),high=integer(7,150,0,255);
        cv::Canny(gray,mask,std::min(low,high),std::max(low,high));
    }
    if(mode!=4){
        // Auto chooses background from the majority of perimeter pixels.
        int borderWhite=0,borderTotal=0;
        for(int y=0;y<mask.rows;++y)for(int x=0;x<mask.cols;++x)
            if(x==0||y==0||x==mask.cols-1||y==mask.rows-1){++borderTotal;borderWhite+=mask.at<uchar>(y,x)!=0;}
        if(polarity==2||(polarity==0&&2*borderWhite>borderTotal))cv::bitwise_not(mask,mask);
    }
    std::vector<std::vector<cv::Point>> raw;
    std::vector<cv::Vec4i> hierarchy;
    cv::findContours(mask, raw, hierarchy, cv::RETR_TREE, cv::CHAIN_APPROX_NONE);

    struct Candidate {
        size_t index;
        double area;
        int depth;
    };
    std::vector<Candidate> candidates;
    std::vector<Candidate> ranked;
    const int type = integer(10, 0, 0, 3);
    const bool ignoreBorder = integer(15, 1, 0, 1) != 0;
    const double minArea = p(11, 20);
    for (size_t i = 0; i < raw.size(); ++i) {
        const double area = cv::contourArea(raw[i]);
        if (area < minArea || area <= 0) continue;

        const auto box = cv::boundingRect(raw[i]);
        if (ignoreBorder && (box.x == 0 || box.y == 0 ||
                             box.br().x >= mask.cols || box.br().y >= mask.rows)) continue;

        int depth = 0;
        for (int parent = hierarchy[i][3]; parent >= 0; parent = hierarchy[parent][3]) ++depth;
        candidates.push_back({i, area, depth});
        if ((type == 1 && depth != 0) || (type == 2 && depth % 2 == 0) ||
            (type == 3 && depth % 2 != 0)) continue;
        ranked.push_back(candidates.back());
    }
    const auto byArea = [](const Candidate& a, const Candidate& b) { return a.area > b.area; };
    std::stable_sort(ranked.begin(), ranked.end(), byArea);

    const auto appendContour = [&](const Candidate& candidate) {
        Contour contour;
        contour.points = std::move(raw[candidate.index]);
        contour.area = candidate.area;
        contour.perimeter = cv::arcLength(contour.points, true);
        contour.depth = candidate.depth;
        for (auto& point : contour.points) point += roi.tl();
        r.contours.push_back(std::move(contour));
    };

    const int rank = integer(17, 1, 0, 10000);
    const size_t selected = static_cast<size_t>(std::max(1, rank) - 1);
    if (rank == 0 && !shapeMatch) {
        for (const auto& candidate : ranked) appendContour(candidate);
    } else if (selected < ranked.size()) {
        const auto primary = ranked[selected];
        appendContour(primary);
        if (integer(28, 0, 0, 1)) {
            std::stable_sort(candidates.begin(), candidates.end(), byArea);
            for (const auto& candidate : candidates) {
                for (int parent = hierarchy[candidate.index][3]; parent >= 0;
                     parent = hierarchy[parent][3]) {
                    if (static_cast<size_t>(parent) != primary.index) continue;
                    appendContour(candidate);
                    break;
                }
            }
        }
    }

    // Draw mode supplies geometry without an inspection tolerance.
    r.valid = true;
    r.pass = !shapeMatch;
    r.value = shapeMatch ? vision_measure::unavailable() : double(r.contours.size());
    std::string status;
    if (r.contours.empty()) {
        status = rank == 0 && !shapeMatch ? "No eligible contours" : "Selected contour rank not found";
    } else if (!shapeMatch) {
        status = "OK";
    } else if (teachMaster) {
        teachMaster->points = r.contours.front().points;
        r.pass = true;
        r.value = 100.0;
        status = "Master contour taught";
    } else if (master.points.empty()) {
        status = "Teach Master Contour to get a score";
    } else {
        double score = 0;
        if (sv_contour_match::scoreBoundary(master, r.contours.front().points, score)) {
            r.value = std::max(1.0, std::min(100.0, score));
            const double minScore = p(23, 85);
            const double maxScore = p(29, 100);
            r.pass = r.value >= minScore && r.value <= maxScore;
            std::ostringstream message;
            message << (r.pass ? "OK" : "NG") << " | Score "
                    << std::fixed << std::setprecision(2) << r.value << '%';
            if (minScore > maxScore) message << " | Minimum score exceeds maximum";
            status = message.str();
        } else {
            status = "Shape score unavailable; reteach the master contour";
        }
    }
    if (shapeMatch) r.measurements.front().value = r.value;

    int outer=0,inner=0,idx=0;
    for(const auto&c:r.contours){
        bool hole=c.depth%2!=0; if(hole)++inner;else ++outer;
        std::vector<std::vector<cv::Point>> paths{c.points};
        cv::polylines(r.overlay,paths,true,(shapeMatch && std::isfinite(r.value) && !r.pass)?cv::Scalar(0,0,255):(hole?cv::Scalar(255,180,0):cv::Scalar(0,255,0)),integer(20,2,1,10),cv::LINE_AA);
        if(!c.points.empty()&&integer(21,0,0,1))cv::putText(r.overlay,std::to_string(++idx),c.points.front(),cv::FONT_HERSHEY_SIMPLEX,.5,cv::Scalar(0,255,255),1,cv::LINE_AA);
    }
    r.message=status+" | Count="+std::to_string(r.contours.size())+" | External/solid="+std::to_string(outer)+" | Holes="+std::to_string(inner);
    if(!r.contours.empty())r.message+=" | Selected area="+std::to_string(int(r.contours.front().area))+" px2 | Perimeter="+std::to_string(int(r.contours.front().perimeter))+" px";
    return r;
}
}
