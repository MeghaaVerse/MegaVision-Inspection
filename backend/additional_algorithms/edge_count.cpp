#include "edge_count.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <string>
#include <vector>

namespace vizalg {
namespace {
struct Segment { cv::Point2f a, b; double length, angle; };

static double len(const cv::Point2f& a, const cv::Point2f& b) { return cv::norm(a - b); }
static cv::Point2f crossPoint(const cv::Point2f& p, const cv::Point2f& d,
                              const cv::Point2f& q, const cv::Point2f& e,
                              const cv::Point2f& fallback) {
    const double den = double(d.x)*e.y-double(d.y)*e.x;
    if (std::abs(den)<0.075) return fallback; // nearly parallel fitted lines
    const cv::Point2f w=q-p;
    const double t=(double(w.x)*e.y-double(w.y)*e.x)/den;
    cv::Point2f v=p+d*float(t);
    if (!std::isfinite(v.x)||!std::isfinite(v.y)||len(v,fallback)>60.0) return fallback;
    return v;
}
static double pointSegmentDistance(cv::Point2f p, cv::Point2f a, cv::Point2f b) {
    cv::Point2f d=b-a;double n=d.dot(d);
    if(n<1.e-6)return len(p,a);
    double t=std::max(0.,std::min(1.,double((p-a).dot(d))/n));
    return len(p,a+d*float(t));
}
static double directionAngle(cv::Point2f a,cv::Point2f b){
    double angle=std::atan2(double(b.y-a.y),double(b.x-a.x))*180.0/CV_PI;
    while(angle<0)angle+=180.;while(angle>=180.)angle-=180.;return angle;
}
static std::vector<Segment> hough(const cv::Mat& edges,double minLen) {
    std::vector<cv::Vec4i> raw;
    cv::HoughLinesP(edges,raw,1,CV_PI/180,35,std::max(5.,minLen*.35),12);
    std::vector<Segment> lines;
    for(const auto& x:raw){
        cv::Point2f a{static_cast<float>(x[0]), static_cast<float>(x[1])};
        cv::Point2f b{static_cast<float>(x[2]), static_cast<float>(x[3])};
        double l=len(a,b);if(l<minLen)continue;
        lines.push_back({a,b,l,directionAngle(a,b)});
    }
    std::sort(lines.begin(),lines.end(),[](const Segment&a,const Segment&b){return a.length>b.length;});
    return lines;
}
static std::vector<Segment> parallelLines(const cv::Mat& edges,double minLen) {
    auto all=hough(edges,minLen);if(all.empty())return all;
    double hist[180]={};
    for(auto &s:all)hist[std::min(179,int(std::round(s.angle)))]+=s.length;
    int dominant=0;for(int i=1;i<180;++i)if(hist[i]>hist[dominant])dominant=i;
    const double theta=dominant*CV_PI/180.;cv::Point2f normal(float(-std::sin(theta)),float(std::cos(theta)));
    std::vector<Segment> unique;std::vector<double> offsets;
    for(auto &s:all){
        double d=std::abs(s.angle-dominant);d=std::min(d,180.-d);if(d>8.)continue;
        double pos=((s.a+s.b)*.5f).dot(normal);
        bool repeated=false;for(double x:offsets)if(std::abs(x-pos)<8.){repeated=true;break;}
        if(!repeated){offsets.push_back(pos);unique.push_back(s);}
    }
    return unique;
}
// The scan uses the operator's *preprocessed* binary image and selected polarity.
// All returned points belong to the first qualifying transition inside the ring.
static std::vector<cv::Point2f> radialHits(const cv::Mat& mask,int direction,int polarity,
                                            cv::Point2f center,double inner,double outer){
    if(center.x<0||center.y<0)center=cv::Point2f(mask.cols*.5f,mask.rows*.5f);
    if(outer<=inner+2){outer=std::min(mask.cols,mask.rows)*.46;inner=outer*.5;}
    std::vector<cv::Point2f> hits;hits.reserve(720);
    for(int i=0;i<720;++i){
        const double angle=2.*CV_PI*i/720.,dx=std::cos(angle),dy=std::sin(angle);
        int previous=-1,lastX=-1,lastY=-1;
        int count=std::max(1,int(std::ceil(outer-inner)));
        for(int j=0;j<=count;++j){
            double rad=direction==0?outer-double(j):inner+double(j);
            int x=cvRound(center.x+dx*rad),y=cvRound(center.y+dy*rad);
            if(x<0||y<0||x>=mask.cols||y>=mask.rows){previous=-1;continue;}
            if(x==lastX&&y==lastY)continue;
            lastX=x;lastY=y;
            const int current=mask.at<uchar>(y,x)>127?1:0;
            if(previous>=0 && ((polarity==0&&previous==0&&current==1)||
                               (polarity==1&&previous==1&&current==0))){
                hits.emplace_back(float(x),float(y));break;
            }
            previous=current;
        }
    }
    return hits;
}
// Only convex outer boundaries are intended here. Convex hull of radial hits
// avoids embossed lettering and gaps; approxPolyDP proposes polygon corners.
static std::vector<cv::Point2f> proposeCorners(const std::vector<cv::Point2f>& hits,double minLength){
    if(hits.size()<24)return {};
    std::vector<cv::Point2f> hull;
    cv::convexHull(hits,hull,true);
    if(hull.size()<3)return {};
    const double perimeter=cv::arcLength(hull,true);
    if(perimeter<minLength*3.)return {};
    std::vector<cv::Point2f> corners;
    cv::approxPolyDP(hull,corners,std::max(1.5,perimeter*.012),true);
    // A short apparent side is usually a split or corner noise. Remove one
    // of its endpoints, choosing the removal with smaller contour deviation.
    for(int iteration=0;iteration<32 && corners.size()>3;++iteration){
        int idx=-1;double shortest=minLength;
        for(int i=0;i<int(corners.size());++i){
            double side=len(corners[i],corners[(i+1)%corners.size()]);
            if(side<shortest){shortest=side;idx=i;}
        }
        if(idx<0)break;
        int n=int(corners.size());
        const int removeA=idx,removeB=(idx+1)%n;
        auto removalError=[&](int k)->double{
            return pointSegmentDistance(corners[k],corners[(k+n-1)%n],corners[(k+1)%n]);
        };
        int remove=removalError(removeA)<removalError(removeB)?removeA:removeB;
        corners.erase(corners.begin()+remove);
    }
    return corners;
}
// Fit a straight line to each *side* of the sampled boundary, rather than
// connecting the endpoints of individual Hough segments. Corners are created
// later, by intersecting adjacent infinite fitted lines.
static std::vector<Segment> fittedPolygon(const std::vector<cv::Point2f>& hits,
                                          double minLength) {
    const std::vector<cv::Point2f> corners = proposeCorners(hits, minLength);
    const int n = static_cast<int>(corners.size());
    if (n < 3) return {};

    struct Fit { cv::Point2f point, direction; bool supported; };
    std::vector<Fit> fitted;
    fitted.reserve(n);
    for (int i = 0; i < n; ++i) {
        const cv::Point2f p0 = corners[i];
        const cv::Point2f p1 = corners[(i + 1) % n];
        const float side = static_cast<float>(len(p0, p1));
        if (side < 3.0f) return {};
        const cv::Point2f axis = (p1 - p0) * (1.0f / side);

        // Only use pixels from the middle of the candidate side. In particular,
        // points near a corner must NOT pull the fitted line toward its neighbor.
        // The search corridor is deliberately narrower than the polygon side.
        const double corridor = std::max(2.0, std::min(5.0, double(side) * 0.025));
        std::vector<cv::Point2f> support;
        support.reserve(hits.size() / n + 16);
        double minAlong = side, maxAlong = 0.0;
        for (const cv::Point2f& p : hits) {
            const cv::Point2f v = p - p0;
            const double along = v.dot(axis);
            const double offset = std::abs(double(v.x) * axis.y - double(v.y) * axis.x);
            if (along < 0.14 * side || along > 0.86 * side || offset > corridor)
                continue;
            support.push_back(p);
            minAlong = std::min(minAlong, along);
            maxAlong = std::max(maxAlong, along);
        }

        // Fitting five points from a small local cluster is unreliable: require
        // support across the side so text/noise cannot create a spurious edge.
        if (support.size() < 8 || (maxAlong - minAlong) < side * 0.36) {
            fitted.push_back({(p0 + p1) * 0.5f, axis, false});
            continue;
        }
        cv::Vec4f fit;
        cv::fitLine(support, fit, cv::DIST_HUBER, 0, 0.01, 0.01);
        cv::Point2f d(fit[0], fit[1]);
        if (d.dot(axis) < 0) d = -d;
        const double cosine = std::max(-1.0, std::min(1.0, double(d.dot(axis))));
        // Prevent diagonal fragments from redirecting an otherwise good side.
        if (cosine < std::cos(15.0 * CV_PI / 180.0)) {
            fitted.push_back({(p0 + p1) * 0.5f, axis, false});
            continue;
        }
        fitted.push_back({cv::Point2f(fit[2], fit[3]), d, true});
    }

    // Intersect the adjacent infinite lines: vertices are NOT the endpoints of
    // scan fragments. Reject unreasonably distant intersections instead of
    // drawing crossed or extended-to-infinity lines.
    std::vector<cv::Point2f> vertices(n);
    for (int i = 0; i < n; ++i) {
        const int prev = (i + n - 1) % n;
        const cv::Point2f& target = corners[i];
        const cv::Point2f& d0 = fitted[prev].direction;
        const cv::Point2f& d1 = fitted[i].direction;
        const double denominator = double(d0.x) * d1.y - double(d0.y) * d1.x;
        if (std::abs(denominator) < 0.11) {
            // Nearly parallel neighboring sides indicate a redundant vertex.
            return {};
        }
        const cv::Point2f delta = fitted[i].point - fitted[prev].point;
        const double t = (double(delta.x) * d1.y - double(delta.y) * d1.x) / denominator;
        const cv::Point2f intersection = fitted[prev].point + d0 * static_cast<float>(t);
        const double adjacent = std::min(len(corners[prev], target),
                                         len(target, corners[(i + 1) % n]));
        const double maxMove = std::max(5.0, std::min(28.0, adjacent * 0.35));
        if (!std::isfinite(intersection.x) || !std::isfinite(intersection.y) ||
            len(intersection, target) > maxMove) {
            // This side is not supported by the measured edge. The original
            // approximation is safer than an incorrect crossing intersection.
            vertices[i] = target;
        } else {
            vertices[i] = intersection;
        }
    }

    // Ensure the intersections retained the polygon winding / convexity.
    // An invalid polygon must not be counted as a successful detected shape.
    double winding = 0.0;
    for (int i = 0; i < n; ++i) {
        const cv::Point2f a = vertices[(i + 1) % n] - vertices[i];
        const cv::Point2f b = vertices[(i + 2) % n] - vertices[(i + 1) % n];
        const double z = double(a.x) * b.y - double(a.y) * b.x;
        if (std::abs(z) < 1.0) return {};
        if (winding == 0.0) winding = z;
        else if (winding * z <= 0.0) return {};
    }
    std::vector<Segment> result;
    result.reserve(n);
    for (int i = 0; i < n; ++i) {
        const cv::Point2f start = vertices[i];
        const cv::Point2f end = vertices[(i + 1) % n];
        const double length = len(start, end);
        if (length < 3.0) return {};
        result.push_back({start, end, length, directionAngle(start, end)});
    }
    return result;
}
}
Result edge_count(const cv::Mat& img,const Config& c,Model&,bool){
    Result result;result.overlay=bgr(img);
    if(img.empty()){result.message="Empty input";return result;}
    cv::Mat source=gray(img);
    if(source.empty()){result.message="Unsupported image";return result;}
    cv::Mat mask;cv::threshold(source,mask,0,255,cv::THRESH_BINARY);
    const int direction=std::clamp(int(param(c,3,0)),0,1);
    const int polarity=std::clamp(int(param(c,4,0)),0,1);
    const int mode=std::clamp(int(param(c,5,0)),0,2);
    const double minLength=std::max(1.,param(c,2,35));
    const int quantity=std::max(1,int(param(c,0,10)));
    const int expected=std::max(1,int(param(c,1,6)));
    const cv::Point2f center=(c.center.x>=0&&c.center.y>=0)?c.center:
                                cv::Point2f(mask.cols*.5f,mask.rows*.5f);
    auto hits=radialHits(mask,direction,polarity,center,c.innerRadius,c.outerRadius);
    std::vector<Segment> sides;
    if(mode!=2)sides=fittedPolygon(hits,minLength);
    if(mode==2||(mode==0&&sides.empty())){
        cv::Mat boundary=cv::Mat::zeros(mask.size(),CV_8U);
        for(auto &p:hits)cv::circle(boundary,p,1,cv::Scalar(255),-1);
        cv::dilate(boundary,boundary,cv::getStructuringElement(cv::MORPH_ELLIPSE,cv::Size(5,5)));
        sides=parallelLines(boundary,minLength);
    }
    const int detected=int(sides.size());
    for(int i=0;i<std::min(detected,quantity);++i){
        cv::Point a(cvRound(sides[i].a.x),cvRound(sides[i].a.y));
        cv::Point b(cvRound(sides[i].b.x),cvRound(sides[i].b.y));
        cv::line(result.overlay,a,b,cv::Scalar(255,255,0),2,cv::LINE_AA);
        cv::circle(result.overlay,a,3,cv::Scalar(0,255,255),-1,cv::LINE_AA);
    }
    if(c.outerRadius>c.innerRadius+2){
        cv::circle(result.overlay,center,cvRound(c.innerRadius),cv::Scalar(255,0,255),1,cv::LINE_AA);
        cv::circle(result.overlay,center,cvRound(c.outerRadius),cv::Scalar(0,220,255),1,cv::LINE_AA);
    }
    result.value=detected;
    result.valid=detected>0;
    result.pass=result.valid && detected==expected && detected<=quantity;
    result.message="Edge count: "+std::to_string(detected)+" | Expected: "+
                   std::to_string(expected)+(result.pass?" | OK":" | NG");
    cv::putText(result.overlay,result.message,cv::Point(10,25),cv::FONT_HERSHEY_SIMPLEX,
                .6,result.pass?cv::Scalar(0,210,0):cv::Scalar(0,0,240),2,cv::LINE_AA);
    return result;
}
}
