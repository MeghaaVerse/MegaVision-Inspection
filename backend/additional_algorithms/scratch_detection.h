#pragma once
#include "algorithm_api.h"
#include "../measurements/measurement_registry.h"
#include "../circle_pa.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <random>

namespace sv_scratch_detection {
struct Result : vizalg::Result {
    std::vector<vision_measure::Entry> measurements;
    std::vector<std::vector<cv::Point>> maskPaths, defects;
    cv::Mat binary;
};
inline cv::Mat gray8(const cv::Mat& im) {
    cv::Mat g;
    if(im.depth()!=CV_8U)return g;
    if(im.channels()==1)g=im;
    else if(im.channels()==3)cv::cvtColor(im,g,cv::COLOR_BGR2GRAY);
    else if(im.channels()==4)cv::cvtColor(im,g,cv::COLOR_BGRA2GRAY);
    return g;
}
// Select a complete foreground component, ignoring the image/ROI frame.
inline bool silhouette(const cv::Mat& gray,int polarity,int threshold,cv::Mat& actual,
                       std::vector<cv::Point>& outer,std::vector<cv::Point>& inner){
    cv::Mat bw;cv::threshold(gray,bw,threshold,255,cv::THRESH_BINARY|(threshold==0?cv::THRESH_OTSU:0));
    double best=0;
    if(polarity==0){
        int white=0,total=0;
        for(int y=0;y<bw.rows;++y)for(int x=0;x<bw.cols;++x)
            if(y==0||x==0||y==bw.rows-1||x==bw.cols-1){++total;white+=bw.at<uchar>(y,x)!=0;}
        polarity=white*2>total?2:1;
    }
    for(int pol=1;pol<=2;++pol){
        if(polarity!=0&&polarity!=pol)continue;
        cv::Mat candidate=bw.clone();if(pol==2)cv::bitwise_not(candidate,candidate);
        std::vector<std::vector<cv::Point>> cs;std::vector<cv::Vec4i> h;
        cv::findContours(candidate.clone(),cs,h,cv::RETR_CCOMP,cv::CHAIN_APPROX_NONE);
        for(int i=0;i<int(cs.size());++i){
            if(h[i][3]>=0)continue;
            const auto b=cv::boundingRect(cs[i]);
            if(b.x<=0||b.y<=0||b.br().x>=gray.cols||b.br().y>=gray.rows)continue;
            double area=cv::contourArea(cs[i]);if(area<=best||area<30)continue;
            best=area;outer=cs[i];inner.clear();double hole=0;
            for(int j=h[i][2];j>=0;j=h[j][0]){
                double a=cv::contourArea(cs[j]);if(a>hole){hole=a;inner=cs[j];}
            }
            // Keep foreground pixels of the selected component only; preserve holes.
            cv::Mat region=cv::Mat::zeros(gray.size(),CV_8U);
            cv::drawContours(region,cs,i,255,cv::FILLED);
            cv::bitwise_and(region,candidate,actual);
        }
    }
    return best>0;
}
inline ns_circle_pa::Result robustCircle(const std::vector<cv::Point>& pts,cv::Size size,
                                         double tolerance,int minRate){
    ns_circle_pa::Result f;
    if(pts.size()<12){f.message="Too few boundary points";return f;}
    // Tight consensus prevents a 25px user tolerance from absorbing a burr.
    const double gate=std::max(0.75,std::min(2.0,tolerance));
    std::mt19937 rng(27183);std::uniform_int_distribution<int> pick(0,int(pts.size())-1);
    cv::Point2d center;double radius=0;int best=0;double bestError=1e100;
    for(int it=0;it<1200;++it){
        cv::Point2d a=pts[pick(rng)],b=pts[pick(rng)],c=pts[pick(rng)];
        b-=a;c-=a;double d=2*(b.x*c.y-b.y*c.x);if(std::abs(d)<1e-6)continue;
        double bb=b.dot(b),cc=c.dot(c);
        cv::Point2d o=a+cv::Point2d((bb*c.y-cc*b.y)/d,(b.x*cc-c.x*bb)/d);
        double rad=cv::norm(o-a);
        if(rad<3||rad>std::hypot(double(size.width),double(size.height))||o.x<0||o.y<0||o.x>=size.width||o.y>=size.height)continue;
        int count=0;double err=0;
        for(const auto& q:pts){double e=std::abs(cv::norm(cv::Point2d(q)-o)-rad);if(e<=gate){++count;err+=e*e;}}
        if(count>best||(count==best&&err<bestError)){best=count;bestError=err;center=o;radius=rad;}
    }
    if(best<12){f.message="No robust circle consensus";return f;}
    for(int it=0;it<4;++it){
        std::vector<cv::Point2d> in;
        for(const auto& q:pts)if(std::abs(cv::norm(cv::Point2d(q)-center)-radius)<=gate)in.emplace_back(q);
        if(in.size()<12)break;
        cv::Mat A(int(in.size()),3,CV_64F),B(int(in.size()),1,CV_64F),X;
        for(int i=0;i<int(in.size());++i){auto q=in[i]-center;A.at<double>(i,0)=2*q.x;A.at<double>(i,1)=2*q.y;A.at<double>(i,2)=1;B.at<double>(i)=q.dot(q);}
        if(!cv::solve(A,B,X,cv::DECOMP_SVD))break;
        cv::Point2d delta(X.at<double>(0),X.at<double>(1));double rr=X.at<double>(2)+delta.dot(delta);
        if(rr<=0||!std::isfinite(rr))break;center+=delta;radius=std::sqrt(rr);
    }
    bool sectors[72]={};
    for(const auto& q:pts){auto v=cv::Point2d(q)-center;if(std::abs(cv::norm(v)-radius)>gate)continue;
        int bin=int((std::atan2(v.y,v.x)+CV_PI)*72/(2*CV_PI));sectors[std::min(71,std::max(0,bin))]=true;f.edge_points.emplace_back(q);}
    int occupied=0;for(bool b:sectors)occupied+=b;
    f.rate=100.0*occupied/72;f.used_points=int(f.edge_points.size());f.valid_scans=f.used_points;
    if(f.rate<std::max(50,minRate)||f.used_points<12){f.message="Insufficient circular boundary coverage";return f;}
    f.fitted_center=cv::Point2f(center);f.fitted_radius=float(radius);f.diameter=2*radius;f.decision=1;f.message="Robust circle OK";
    return f;
}
inline Result run(const cv::Mat& processed,const cv::Mat& geometry,cv::Rect roi,const vizalg::Config& cfg){
    Result r;
    auto p=[&](int i,double fallback){return vizalg::param(cfg,i,fallback);};
    auto n=[&](int i,int fallback,int lo,int hi){return cvRound(std::max(double(lo),std::min(double(hi),p(i,fallback))));};
    auto g=gray8(processed);
    if(g.empty()){r.message="Requires 8-bit grayscale or colour";return r;}
    roi &= cv::Rect(0,0,g.cols,g.rows);
    if(roi.empty()){r.message="Invalid search ROI";return r;}
    cv::Mat gray=g(roi),mask(roi.size(),CV_8U,cv::Scalar(255));
    int shape=n(0,1,0,3),margin=n(3,5,0,500);
    const int defectMode=n(25,0,0,4); // scratch, cut, extra, cut+extra, all
    const bool surface=defectMode==0||defectMode==4;
    const bool cut=defectMode==1||defectMode==3||defectMode==4;
    const bool extra=defectMode==2||defectMode==3||defectMode==4;
    if((cut||extra)&&shape!=1&&shape!=2){r.message="Shape defects require Fitted circle or Fitted annulus";return r;}
    ns_circle_pa::Result outer,inner;
    cv::Mat fitActual;
    if(shape==1||shape==2){
        const cv::Mat source=gray8(geometry);
        if(source.empty()||source.size()!=g.size()){r.message="Circle scan source unavailable";return r;}
        std::vector<cv::Point> od,id;
        if(!silhouette(source(roi),n(1,0,0,2),n(2,0,0,255),fitActual,od,id)){
            r.message="No complete silhouette: enlarge ROI or adjust threshold/polarity";return r;}
        outer=robustCircle(od,roi.size(),2.0,50);
        if(outer.decision!=1){r.message="Outer "+outer.message;return r;}
        mask.setTo(0);cv::circle(mask,outer.fitted_center,cvRound(outer.fitted_radius),255,cv::FILLED);
        r.overlay=vizalg::bgr(processed);
        cv::circle(r.overlay,outer.fitted_center+cv::Point2f(roi.tl()),cvRound(outer.fitted_radius),cv::Scalar(0,255,255),2,cv::LINE_AA);
        if(shape==2){
            inner=robustCircle(id,roi.size(),2.0,50);
            if(inner.decision!=1||cv::norm(inner.fitted_center-outer.fitted_center)+inner.fitted_radius>=outer.fitted_radius){
                r.message="Inner circle unavailable or invalid: "+inner.message;return r;}
            cv::circle(mask,inner.fitted_center,cvRound(inner.fitted_radius),0,cv::FILLED);
        }
    }else if(shape==3){
        auto geom=gray8(geometry);
        if(geom.empty()||geom.size()!=g.size()){r.message="Part geometry image unavailable or transformed";return r;}
        cv::Mat bw;
        int polarity=n(1,0,0,2),threshold=n(2,0,0,255);
        cv::threshold(geom(roi),bw,threshold,255,cv::THRESH_BINARY|(threshold==0?cv::THRESH_OTSU:0));
        int white=0,total=0;
        for(int y=0;y<bw.rows;++y)for(int x=0;x<bw.cols;++x)if(x==0||y==0||x==bw.cols-1||y==bw.rows-1){++total;white+=bw.at<uchar>(y,x)!=0;}
        if(polarity==2||(polarity==0&&white*2>total))cv::bitwise_not(bw,bw);
        std::vector<std::vector<cv::Point>> cs;std::vector<cv::Vec4i> h;
        cv::findContours(bw,cs,h,cv::RETR_TREE,cv::CHAIN_APPROX_NONE);
        int best=-1;double area=0;
        for(int i=0;i<int(cs.size());++i)if(h[i][3]<0){
            auto box=cv::boundingRect(cs[i]);double a=cv::contourArea(cs[i]);
            if(box.x<=0||box.y<=0||box.br().x>=bw.cols||box.br().y>=bw.rows)continue;
            if(a>area){best=i;area=a;}}
        if(best<0||area<20){r.message="Part not found: enlarge ROI or adjust part polarity/threshold";return r;}
        mask.setTo(0);
        cv::drawContours(mask,cs,best,255,cv::FILLED,cv::LINE_8,h,0);
        for(int j=h[best][2];j>=0;j=h[j][0])cv::drawContours(mask,cs,j,0,cv::FILLED,cv::LINE_8,h,0);
    }
    cv::Mat ideal=mask.clone(), missing=cv::Mat::zeros(mask.size(),CV_8U), excess=missing.clone();
    if(cut||extra){
        auto geom=gray8(geometry);
        if(geom.empty()||geom.size()!=g.size()){r.message="Original silhouette unavailable";return r;}
        cv::Mat actual;std::vector<cv::Point> od,id;
        if(!silhouette(geom(roi),n(1,0,0,2),n(2,0,0,255),actual,od,id)){
            r.message="Original silhouette unavailable or clipped";return r;}
        cv::Mat allowed=ideal.clone(),required=ideal.clone();int tol=n(26,3,0,500);
        if(tol){auto kernel=cv::getStructuringElement(cv::MORPH_ELLIPSE,cv::Size(2*tol+1,2*tol+1));
            cv::dilate(ideal,allowed,kernel);cv::erode(ideal,required,kernel);}
        if(!cv::countNonZero(required)){r.message="Shape tolerance removes entire expected material";return r;}
        if(extra){cv::Mat outside;cv::bitwise_not(allowed,outside);cv::bitwise_and(actual,outside,excess);}
        if(cut){
            // Boundary-connected missing material only; enclosed dark marks remain surface defects.
            cv::Mat absent;cv::bitwise_not(actual,absent);
            cv::Mat candidates;cv::bitwise_and(required,absent,candidates);
            cv::Mat raw;cv::bitwise_and(ideal,absent,raw);
            cv::Mat labels;int count=cv::connectedComponents(raw,labels,8,CV_32S);
            cv::Mat edge;cv::erode(ideal,edge,cv::getStructuringElement(cv::MORPH_RECT,cv::Size(3,3)));
            cv::Mat rim;cv::subtract(ideal,edge,rim);
            for(int i=1;i<count;++i){cv::Mat component=labels==i; if(cv::countNonZero(component&rim))missing.setTo(255,component&candidates);}
        }
    }
    if(surface&&margin>0)cv::erode(mask,mask,cv::getStructuringElement(cv::MORPH_ELLIPSE,cv::Size(2*margin+1,2*margin+1)),cv::Point(-1,-1),1,cv::BORDER_CONSTANT,cv::Scalar(0));
    int inspected=cv::countNonZero(mask);
    if(!inspected){r.message="Inspection mask empty; reduce boundary offset";return r;}
    cv::Mat response,binary;
    int mode=n(5,0,0,3),k=n(7,7,1,100);
    if(!surface){binary=cv::Mat::zeros(gray.size(),CV_8U);response=binary.clone();}
    else if(mode==3){
        cv::Mat a,b;cv::compare(gray,0,a,cv::CMP_NE);cv::compare(gray,255,b,cv::CMP_NE);
        if(cv::countNonZero((a&b)&mask)){r.message="Binary mode requires 0/255 pixels inside inspection mask";return r;}
        binary=gray.clone();response=gray;
    }else{
        auto kernel=cv::getStructuringElement(cv::MORPH_ELLIPSE,cv::Size(2*k+1,2*k+1));
        if(mode==0||mode==2)cv::morphologyEx(gray,response,cv::MORPH_BLACKHAT,kernel);
        if(mode==1||mode==2){cv::Mat bright;cv::morphologyEx(gray,bright,cv::MORPH_TOPHAT,kernel);if(mode==2)cv::max(response,bright,response);else response=bright;}
        cv::threshold(response,binary,p(6,15),255,cv::THRESH_BINARY);
    }
    cv::bitwise_and(binary,mask,binary);
    int gap=0;
    if(gap){cv::morphologyEx(binary,binary,cv::MORPH_CLOSE,cv::getStructuringElement(cv::MORPH_ELLIPSE,cv::Size(2*gap+1,2*gap+1)));cv::bitwise_and(binary,mask,binary);}
    // Avoid counting boundary defects twice in All mode.
    if(cut){cv::Mat expanded;cv::dilate(missing,expanded,cv::getStructuringElement(cv::MORPH_ELLIPSE,cv::Size(3,3)));binary.setTo(0,expanded);}
    cv::Mat labels,stats,centroids;
    r.binary=cv::Mat::zeros(roi.size(),CV_8U);
    r.value=0;
    double totalArea=0,maxLength=0,maxWidth=0,maxContrast=0;
    double typeCount[3]={0,0,0},typeArea[3]={0,0,0},maxDepth=0;
    // side 0 = OD, side 1 = ID; kind 0 = cut, kind 1 = excess.
    double sideCount[2][2]={{0,0},{0,0}},sideArea[2][2]={{0,0},{0,0}};
    cv::Mat innerSide=cv::Mat::zeros(roi.size(),CV_8U);
    if(shape==2&&(cut||extra)){
        // Assign each silhouette deviation to its nearest fitted boundary.
        for(int y=0;y<innerSide.rows;++y)for(int x=0;x<innerSide.cols;++x){
            const double di=std::abs(std::hypot(x-inner.fitted_center.x,y-inner.fitted_center.y)-inner.fitted_radius);
            const double dout=std::abs(std::hypot(x-outer.fitted_center.x,y-outer.fitted_center.y)-outer.fitted_radius);
            if(di<dout)innerSide.at<uchar>(y,x)=255;
        }
    }
    cv::Mat distanceIn,distanceOut;
    if(cut||extra){cv::distanceTransform(ideal,distanceIn,cv::DIST_L2,cv::DIST_MASK_PRECISE);cv::Mat outside;cv::bitwise_not(ideal,outside);cv::distanceTransform(outside,distanceOut,cv::DIST_L2,cv::DIST_MASK_PRECISE);}
    for(int kind=0;kind<3;++kind){
    const cv::Mat& rawCandidate=kind==0?binary:(kind==1?missing:excess);
    for(int side=0;side<((kind!=0&&shape==2)?2:1);++side){
    cv::Mat candidate=rawCandidate;
    if(kind!=0&&shape==2){
        cv::Mat region;
        cv::Mat hole;
        if(kind==2){hole=cv::Mat::zeros(roi.size(),CV_8U);cv::circle(hole,inner.fitted_center,cvRound(inner.fitted_radius),255,cv::FILLED);}
        const cv::Mat& split=kind==2?hole:innerSide;
        if(side==1)region=split;else cv::bitwise_not(split,region);
        candidate.release();
        cv::bitwise_and(rawCandidate,region,candidate);
    }
    int count=cv::connectedComponentsWithStats(candidate,labels,stats,centroids,8,CV_32S);
    for(int i=1;i<count;++i){
        int a=stats.at<int>(i,cv::CC_STAT_AREA);
        const double minArea=kind==0?std::max(1.0,p(9,5)):std::max(std::max(1.0,p(9,5)),p(side==0?28:29,20));
        if(a<minArea)continue;
        if(kind!=0){++sideCount[side][kind-1];sideArea[side][kind-1]+=a;}
        cv::Rect box(stats.at<int>(i,cv::CC_STAT_LEFT),stats.at<int>(i,cv::CC_STAT_TOP),stats.at<int>(i,cv::CC_STAT_WIDTH),stats.at<int>(i,cv::CC_STAT_HEIGHT));
        cv::Mat component=labels(box)==i;std::vector<cv::Point> points;cv::findNonZero(component,points);
        auto rect=cv::minAreaRect(points);
        double length=std::max(rect.size.width,rect.size.height)+1,width=std::min(rect.size.width,rect.size.height)+1;
        if(kind!=0){double depth=0;cv::minMaxLoc((kind==1?distanceIn:distanceOut)(box),nullptr,&depth,nullptr,nullptr,component);maxDepth=std::max(maxDepth,depth);}
        ++typeCount[kind];typeArea[kind]+=a;
        totalArea+=a;maxLength=std::max(maxLength,length);maxWidth=std::max(maxWidth,width);
        double contrast=0;if(kind==0)cv::minMaxLoc(response(box),nullptr,&contrast,nullptr,nullptr,component);maxContrast=std::max(maxContrast,contrast);
        r.binary(box).setTo(255,component);
        std::vector<std::vector<cv::Point>> paths;cv::findContours(component,paths,cv::RETR_EXTERNAL,cv::CHAIN_APPROX_SIMPLE,box.tl()+roi.tl());
        for(auto& path:paths)r.defects.push_back(std::move(path));
        ++r.value;
    }
    }
    }
    if(cut||extra){mask=ideal;inspected=cv::countNonZero(ideal);}
    cv::findContours(mask,r.maskPaths,cv::RETR_LIST,cv::CHAIN_APPROX_SIMPLE,roi.tl());
    r.valid=true;double percent=100*totalArea/inspected;
    r.pass=(r.value==0);
    r.measurements={{"scratch_count","Defect count",r.value},{"scratch_area","Total defect area (px²)",totalArea},{"scratch_length","Maximum span (px)",maxLength},{"scratch_width","Maximum box width (px)",maxWidth},{"scratch_contrast","Peak response",maxContrast},{"scratch_percentage","Defect area (%)",percent},{"scratch_inspected","Inspected area (px²)",double(inspected)}};
    r.measurements.push_back({"surface_count","Scratch count",typeCount[0]});
    r.measurements.push_back({"cut_count","Cut count",typeCount[1]});
    r.measurements.push_back({"extra_count","Extra material count",typeCount[2]});
    r.measurements.push_back({"cut_area","Missing material area (px²)",typeArea[1]});
    r.measurements.push_back({"extra_area","Extra material area (px²)",typeArea[2]});
    r.measurements.push_back({"outer_extra_count","Outer extra count",sideCount[0][1]});
    r.measurements.push_back({"outer_extra_area","Outer extra area (px²)",sideArea[0][1]});
    r.measurements.push_back({"inner_extra_count","Inner extra count",sideCount[1][1]});
    r.measurements.push_back({"inner_extra_area","Inner extra area (px²)",sideArea[1][1]});
    r.measurements.push_back({"outer_cut_area","Outer cut area (px²)",sideArea[0][0]});
    r.measurements.push_back({"inner_cut_area","Inner cut area (px²)",sideArea[1][0]});
    r.measurements.push_back({"shape_depth","Maximum boundary deviation (px)",maxDepth});
    if(shape==1||shape==2){
        r.measurements.push_back({"scratch_od","Fitted OD (px)",outer.diameter});
        r.measurements.push_back({"scratch_od_rate","Outer scan rate (%)",outer.rate});
        if(shape==2){r.measurements.push_back({"scratch_id","Fitted ID (px)",inner.diameter});r.measurements.push_back({"scratch_id_rate","Inner scan rate (%)",inner.rate});}
    }
    if(n(16,0,0,2)==1){
        cv::Mat display=cv::Mat::zeros(g.size(),CV_8U);
        r.binary.copyTo(display(roi));r.overlay=vizalg::bgr(display);
    }else r.overlay=vizalg::bgr(processed);
    if(n(16,0,0,2)==2&&(shape==1||shape==2)){
        for(auto q:outer.edge_points)cv::circle(r.overlay,q+cv::Point2f(roi.tl()),1,cv::Scalar(255,180,0),-1);
        if(shape==2){
            for(auto q:inner.edge_points)cv::circle(r.overlay,q+cv::Point2f(roi.tl()),2,cv::Scalar(255,180,0),-1);
            cv::circle(r.overlay,inner.fitted_center+cv::Point2f(roi.tl()),cvRound(inner.fitted_radius),cv::Scalar(0,255,0),2);
        }
    }
    cv::polylines(r.overlay,r.maskPaths,true,cv::Scalar(0,255,255),1,cv::LINE_AA);
    if(shape==1||shape==2){
        cv::circle(r.overlay,outer.fitted_center+cv::Point2f(roi.tl()),cvRound(outer.fitted_radius),cv::Scalar(0,255,255),2,cv::LINE_AA);
        if(shape==2)cv::circle(r.overlay,inner.fitted_center+cv::Point2f(roi.tl()),cvRound(inner.fitted_radius),cv::Scalar(0,255,255),2,cv::LINE_AA);
    }
    for(auto& path:r.defects){cv::drawContours(r.overlay,std::vector<std::vector<cv::Point>>{path},-1,cv::Scalar(0,0,255),2,cv::LINE_AA);}
    r.message=std::string(r.pass?"OK":"NG")+" | Defects="+std::to_string(int(r.value))+" | Area="+std::to_string(int(totalArea))+" px2 | Max span="+std::to_string(int(maxLength))+" px | Scratch="+std::to_string(int(typeCount[0]))+" Cut="+std::to_string(int(typeCount[1]))+" Extra="+std::to_string(int(typeCount[2]))+" | OD extra="+std::to_string(int(sideCount[0][1]))+" ID extra="+std::to_string(int(sideCount[1][1]));
    return r;
}
}
