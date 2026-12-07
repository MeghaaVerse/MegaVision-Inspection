#include <QtWidgets>
#include <QDoubleValidator>
#include <limits>
#include "flow_graph.h"
#include <QJsonDocument>
#include <QJsonObject>
#include <QJsonArray>
#include <QElapsedTimer>
#include <opencv2/opencv.hpp>
#include "backend/sv_preprocessing.h"
#include "backend/sv_line_detection.h"
#include "backend/circle_pa.h"
#include "backend/measurements/measurement_registry.h"
#include "backend/relationships/relationship_registry.h"
#include "backend/relationships/contour_relationships.h"
#include "backend/additional_algorithms/algorithm_api.h"
#include "backend/additional_algorithms/contour_existence.h"
#include "backend/additional_algorithms/scratch_detection.h"
#include "backend/additional_algorithms/feature_catalog.h"
#include "backend/additional_algorithms/thread.h"
#include "backend/additional_algorithms/spot_existence.h"
#include "backend/additional_algorithms/sv_gray_area.h"
#include "backend/additional_algorithms/sv_template_match.h"
#include "backend/additional_algorithms/sv_contour_match.h"
#include "backend/additional_algorithms/sv_vizbot_color_count.h"
#include "backend/additional_algorithms/sv_vizbot_color_contrast.h"
#include "backend/additional_algorithms/sv_vizbot_color_recognition.h"
#include "backend/additional_algorithms/sv_vizbot_color_measurement.h"
#include "backend/additional_algorithms/sv_vizbot_color_patch_count.h"
#include "backend/roi_geometry.h"
#include "backend/fixture/sv_fixture.h"
#include "backend/fixture/roi_alignment.h"
#include "backend/ocr/sv_ocr_tool.h"
#include "backend/code/sv_code_detection_tool.h"
#include "backend/dl/sv_deep_learning_tool.h"
#ifdef VIW_HAVE_DL
#include "backend/dl/DnnGuard.h"   // main(): the OpenCV dnn model checker mode
#endif
#include <QDir>
#include <QSignalBlocker>
#include <QSet>
#include <QPainterPath>
#include <algorithm>
#include <functional>
#include <numeric>
#include <cmath>
using namespace ns_sv_preprocessing;

static QImage qimage(const cv::Mat &src) {
    if(src.empty()) return QImage();
    cv::Mat b, rgb;
    if(src.depth()!=CV_8U) src.convertTo(b,CV_MAKETYPE(CV_8U,src.channels())); else b=src;
    if(b.channels()==1) return QImage(b.data,b.cols,b.rows,int(b.step),QImage::Format_Grayscale8).copy();
    if(b.channels()==3){cv::cvtColor(b,rgb,cv::COLOR_BGR2RGB);return QImage(rgb.data,rgb.cols,rgb.rows,int(rgb.step),QImage::Format_RGB888).copy();}
    if(b.channels()==4){cv::cvtColor(b,rgb,cv::COLOR_BGRA2RGBA);return QImage(rgb.data,rgb.cols,rgb.rows,int(rgb.step),QImage::Format_RGBA8888).copy();}
    return QImage();
}
static void setPic(QLabel *lab,const cv::Mat &mat) {
    auto img=qimage(mat);
    if(img.isNull()){lab->setText("No image available");lab->setPixmap(QPixmap());return;}
    lab->setText("");lab->setPixmap(QPixmap::fromImage(img).scaled(lab->size(),Qt::KeepAspectRatio,Qt::SmoothTransformation));
}
// UI scale for the display in use. Every pixel size in the UI is written for a
// 1920x1080 screen (scale 1.0) and passed through S(); smaller screens shrink
// the layout, larger ones grow it. VIW_UI_SCALE=<factor> overrides it.
static double g_ui=1.0;
static int S(int px){return int(std::lround(px*g_ui));}
static void initUiScale(){
    bool ok=false;double env=qEnvironmentVariable("VIW_UI_SCALE").toDouble(&ok);
    if(ok&&env>0){g_ui=std::clamp(env,0.5,3.0);return;}
    const QScreen*scr=QGuiApplication::primaryScreen();if(!scr)return;
    const QRect a=scr->availableGeometry();
    g_ui=std::clamp(std::min(a.width()/1920.0,a.height()/1080.0),0.6,2.5);
}
// Scales every "<n>px" in a style sheet; font sizes keep at least 85% so text
// stays readable on small screens.
static QString scaledStyle(QString css){
    QRegularExpression re("(font-size:)?(\\d+)px");QString out;int last=0;
    for(auto it=re.globalMatch(css);it.hasNext();){
        auto m=it.next();int n=m.captured(2).toInt();
        int v=m.captured(1).isEmpty()?S(n):std::max(S(n),int(std::lround(n*0.85)));
        out+=css.mid(last,m.capturedStart()-last)+m.captured(1)+QString::number(v)+"px";last=m.capturedEnd();
    }
    return out+css.mid(last);
}
static QPushButton* btn(const QString &s,bool primary=false){auto *b=new QPushButton(s);b->setMinimumHeight(S(37));if(primary)b->setProperty("primary",true);return b;}
// Empties a parameter form before it is rebuilt. The widgets are hidden and
// deleted LATER, not at once: a rebuild is often triggered from one of these
// very widgets' signals (a combo box changing, a button clicked), and deleting
// the sender while its signal is still running is a use-after-free. Stops at
// count()==0, so Qt 5.12 no longer prints "QFormLayout::takeAt: Invalid index 0".
static void clearForm(QFormLayout*form){
    while(form->count()>0){QLayoutItem*item=form->takeAt(0);if(!item)break;
        if(QWidget*w=item->widget()){
            // Drop object names so findChild("contrastMasterScore", ...) finds
            // the NEW widgets, not these ones waiting to be deleted.
            w->setObjectName(QString());for(QObject*c:w->findChildren<QObject*>())c->setObjectName(QString());
            w->hide();w->deleteLater();}
        delete item;}
}
static QWidget* panel(QLayout *layout){auto *w=new QFrame; w->setObjectName("Panel");w->setLayout(layout);return w;}

// ROI lives in backend/roi_geometry.h (shared with the fixture alignment).
struct DetectionFeature { int instanceId=0; QString name; QString category; int roiId=0; bool enabled=true; bool roiAlignment=false; bool roiLocked=false; double mmPerPixel=-1.0; double minValue=0, maxValue=255; ns_sv_line_detection::Args line; ns_circle_pa::Args circle; QSet<QString> visibleMeasurements; QVector<double> extraParams; cv::Point2f edgeCenter{-1.f,-1.f}; double edgeInner=0.0, edgeOuter=0.0; cv::Rect spotRect; cv::Rect grayRect; int grayMasterArea=0; cv::RotatedRect templateRect; sv_template_match::Master templateMaster; cv::Rect threadRect; QJsonObject threadLimits; cv::Rect contourRect; sv_contour_match::Master contourMaster; cv::RotatedRect ocrRect; cv::RotatedRect codeRect; QStringList textParams; cv::Rect colorRect; std::vector<cv::Rect> colorSamples{cv::Rect()}; sv_color_count::Master colorMaster; sv_color_contrast::Master contrastMaster; sv_color_recognition::Master recognitionMaster; sv_color_patch_count::Master patchMaster; QStringList recognitionNames{"Label 1"}; int recognitionCategory=0; int colorEdit=0; };

static sv_thread_points::Result runThreadPoints(const cv::Mat& image, const DetectionFeature& feature)
{
    vizalg::Config cfg;
    for (double value : feature.extraParams) cfg.p.push_back(value);
    const auto roi = feature.threadRect.empty()
        ? cv::Rect(0, 0, image.cols, image.rows) : feature.threadRect;
    return sv_thread_points::run(image, roi, cfg);
}

static bool threadGuideVisible(const DetectionFeature& feature, sv_thread_points::GuideKind kind)
{
    using sv_thread_points::GuideKind;
    switch (kind) {
    case GuideKind::Angle: return feature.visibleMeasurements.contains("thread_angle");
    case GuideKind::OD: return feature.visibleMeasurements.contains("thread_od");
    case GuideKind::ID: return feature.visibleMeasurements.contains("thread_id");
    }
    return false;
}

static bool threadMeasurementPass(const DetectionFeature& feature,
                                  const vision_measure::Entry& measurement)
{
    const QString id = QString::fromStdString(measurement.id);
    const auto min = feature.threadLimits.value(id + "_min");
    const auto max = feature.threadLimits.value(id + "_max");
    if (!min.isDouble() && !max.isDouble()) return true;
    return std::isfinite(measurement.value) &&
        (!min.isDouble() || measurement.value >= min.toDouble()) &&
        (!max.isDouble() || measurement.value <= max.toDouble());
}

static bool contourExistenceUsesShape(const DetectionFeature& feature)
{
    return feature.extraParams.value(22, 0) == 1;
}

static void setDetectionParameter(DetectionFeature& feature, int index, double value)
{
    if (feature.name == "Contour Existence" &&
        (index <= 2 || (index >= 4 && index <= 7) ||
         index == 10 || index == 11 || index == 15 || index == 17) && feature.extraParams[index] != value) {
        feature.contourMaster.points.clear();
    }
    feature.extraParams[index] = value;
}

static sv_contour_match::Limits contourMatchLimits(const DetectionFeature& feature)
{
    const auto& p = feature.extraParams;
    return {p.value(0, 85), p.value(2, 2), p.value(3, 4),
            p.value(4, 12), p.value(5, 20)};
}

static QString patchName(const DetectionFeature& f,int i){const auto& n=f.patchMaster.colors[i].name;return n.empty()?QString("Colour %1").arg(i+1):QString::fromStdString(n);}
static sv_color_patch_count::Result runPatchCount(const cv::Mat& image,const DetectionFeature& f){
    auto p=[&](int i,int fallback){return i<f.extraParams.size()?int(f.extraParams[i]):fallback;};
    return sv_color_patch_count::run(image,f.colorRect,f.patchMaster,p(3,1)!=0,p(0,0),p(1,200),p(2,0),p(4,0)!=0,p(5,0),f.recognitionCategory,p(6,0),p(7,999));
}
static sv_color_measurement::Result runColorMeasurement(const cv::Mat& image,const DetectionFeature& f,bool drawBox=true){
    auto p=[&](int i,double fallback){return i<f.extraParams.size()?f.extraParams[i]:fallback;};
    return sv_color_measurement::run(image,f.colorRect,int(p(1,1)),int(p(2,0)),int(p(3,0)),int(p(4,0)),p(5,0),p(6,255),int(p(0,3)),drawBox);
}
static vizalg::Result runColorRecognition(const cv::Mat& image,DetectionFeature& f,bool teach,bool drawBoxes=true){
    if(teach&&f.colorEdit==0){vizalg::Result r;r.message="Select a pink colour sample before teaching";return r;}
    auto p=[&](int i,double fallback){return i<f.extraParams.size()?f.extraParams[i]:fallback;};
    std::vector<std::string> names;for(const auto& n:f.recognitionNames)names.push_back(n.toStdString());
    return sv_color_recognition::run(image,f.colorRect,f.colorSamples,names,f.recognitionMaster,teach?f.colorEdit-1:-1,p(0,50),int(p(2,2)),int(p(3,0)),f.recognitionCategory,int(p(1,3)),drawBoxes);
}
static vizalg::Result runColorContrast(const cv::Mat& image,DetectionFeature& f,bool teach,bool drawBoxes=true){
    auto p=[&](int i,double fallback){return i<f.extraParams.size()?f.extraParams[i]:fallback;};
    return sv_color_contrast::run(image,f.colorRect,f.colorSamples.empty()?cv::Rect():f.colorSamples[0],
                                 f.contrastMaster,teach,p(0,80),p(1,100),int(p(2,1)),int(p(3,1)),drawBoxes);
}
static vizalg::Result runColorCount(const cv::Mat& image,DetectionFeature& f,bool teach,bool drawDetection=true){
    auto p=[&](int i,int fallback){return i<f.extraParams.size()?int(f.extraParams[i]):fallback;};
    return sv_color_count::run(image,f.colorRect,f.colorSamples,f.colorMaster,teach,
                               p(0,500),p(1,1),p(2,0),int(f.minValue),int(f.maxValue),p(3,3),drawDetection);
}
struct RelationshipPair {int id=0; QString name,operation,sourceA,sourceB; bool active=true; int aId=0,bId=0; int rankA=1,rankB=1; QSet<QString> enabled; QHash<QString,double> minimum,maximum;};
// One fixture per inspection window: a box round the WHOLE part on the working
// image. Features opt in with DetectionFeature::roiAlignment.
struct WindowFixture {
    bool defined=false;          // a fixture ROI has been drawn
    bool enabled=true;           // runs in Run Mode
    cv::Rect roi;                // working-image coordinates
    sv_fixture::Settings settings;
    sv_fixture::Model model;     // reference image + learned locator
    QString lastMessage;         // last teach verdict, for the ROI page
    QSet<QString> visibleInfo;   // fixture info rows ticked in Available Info / Measurements
    // Detection-page info cache: the locate result on the working image,
    // reused until the image, ROI, settings or taught model change.
    const uchar* infoImage=nullptr; cv::Rect infoRoi; const uchar* infoRef=nullptr;
    sv_fixture::Settings infoSettings; sv_fixture::LocateResult infoResult; bool infoValid=false;
    bool taught()const{return defined&&model.taught();}
};
struct InspectWindow {
    QString name,description;
    bool enabled=true;
    QVector<ROI> rois;
    std::vector<sv_preprocessing_step> steps;
    QVector<DetectionFeature> detections;
    QVector<RelationshipPair> relationships;
    double pixelToMm=0.01;
    WindowFixture fixture;
    int imageSourceId=0; // stable index; sources are never renumbered
};

// Optional, isotropic calibration belongs to one inspection window.
static bool isCalibration(const DetectionFeature& f){return f.name=="Calibration"||f.name=="Pixel to mm Conversion";}
static double calibrationScale(const InspectWindow& w){
    for(const auto& f:w.detections)if(f.enabled&&isCalibration(f)){
        if(f.name=="Pixel to mm Conversion")return std::isfinite(w.pixelToMm)&&w.pixelToMm>0?w.pixelToMm:0.;
        const double px=f.extraParams.value(0,0),mm=f.extraParams.value(1,0);
        const double k=px>0?mm/px:0.;return std::isfinite(k)&&k>0?k:0.;
    }return 0.;
}
static double featureScale(const DetectionFeature& feature,double legacyScale){
    // Older recipes have no feature override. Zero explicitly displays pixels only.
    return feature.mmPerPixel<0?legacyScale:feature.mmPerPixel;
}
static double sharedPositiveScale(double a,double b){
    return a>0&&b>0&&std::abs(a-b)<=1e-9*std::max(a,b)?a:0.0;
}

static double relationshipScale(const DetectionFeature& a,const DetectionFeature& b,double legacyScale){
    if(a.mmPerPixel>0&&b.mmPerPixel>0)return sharedPositiveScale(a.mmPerPixel,b.mmPerPixel);
    if(a.mmPerPixel>0)return a.mmPerPixel;
    if(b.mmPerPixel>0)return b.mmPerPixel;
    return a.mmPerPixel<0&&b.mmPerPixel<0?legacyScale:0.0;
}

static int pixelPower(QString unit){
    unit=unit.trimmed().toLower();
    if(unit=="px2"||unit=="px²"||unit=="px^2"||unit.contains("(px²)")||unit.contains("(px2)")||unit.contains("(px^2)")||unit.contains("(pixels²)"))return 2;
    if(unit=="px"||unit=="pixels"||unit.contains("(px)")||unit.contains("(pixels)"))return 1;
    return 0;
}
static QString physicalMeasurementText(double value,int power,double scale){
    if(power==0||scale<=0)return {};
    const double converted=value*(power==2?scale*scale:scale);
    return std::isfinite(converted)?QString::number(converted,'f',6)+(power==2?" mm²":" mm"):QString();
}
static QString measurementText(double v,const QString& unit,double scale,int decimals=3){
    if(!std::isfinite(v))return "N/A";
    QString out=QString::number(v,'f',decimals);int power=pixelPower(unit);
    if(!power)return out;
    out+=power==2?" px²":" px";
    const QString converted=physicalMeasurementText(v,power,scale);
    if(!converted.isEmpty())out+=" | "+converted;
    return out;
}

class ROIItem:public QGraphicsItem {
public:
    ROI roi; std::function<void()> changed; bool notifyOnReleaseOnly=false;
    std::function<void()> moving;   // every drag step, even when `changed` waits for release (live previews)
    // Opt-in appearance and hit testing for the multiple Color Count ROIs.
    bool preciseRectHit=false; QColor outlineColor; QString roiLabel;
    std::function<void()> pressed;
    QColor tint; QString label; // optional: the fixture ROI is drawn in its own colour with a caption
    // Locked (the feature's "Fix ROI" icon): drawn dashed with a caption, cannot be
    // moved or resized; a press calls lockedPoke so the page can say why.
    bool locked=false; std::function<void()> lockedPoke;
    explicit ROIItem(const ROI&r):roi(r){setFlags(ItemIsSelectable|ItemIsMovable|ItemSendsGeometryChanges);setPos(r.center);setZValue(4);setAcceptHoverEvents(true);}
    QRectF boundingRect() const override { double extent=std::hypot(roi.width/2,roi.height/2)+42;return QRectF(-extent,-extent,2*extent,2*extent); }
    QPainterPath shape() const override {
        if(!preciseRectHit)return QGraphicsItem::shape();
        QPainterPath path;
        path.addRect(QRectF(-roi.width/2,-roi.height/2,roi.width,roi.height).adjusted(-8,-8,8,8));
        return path;
    }
    void paint(QPainter *p,const QStyleOptionGraphicsItem*,QWidget*) override {
        p->setRenderHint(QPainter::Antialiasing);p->save();p->rotate(roi.angle);
        const QColor color=isSelected()?QColor("#1687ff"):
            outlineColor.isValid()?outlineColor:tint.isValid()?tint:QColor("#31ee73");
        p->setPen(QPen(color,4,locked?Qt::DashLine:Qt::SolidLine));p->setBrush(Qt::NoBrush);
        QRectF r(-roi.width/2,-roi.height/2,roi.width,roi.height);
        if(locked){QFont f=p->font();f.setBold(true);f.setPixelSize(std::max(12,int(std::min(roi.width,roi.height)/8)));p->setFont(f);
            p->drawText(QPointF(r.left()+4,r.bottom()+f.pixelSize()+6),QString::fromUtf8("\u2714 ROI fixed"));}
        if(!label.isEmpty()){QFont f=p->font();f.setBold(true);f.setPixelSize(std::max(12,int(roi.height/14)));p->setFont(f);p->drawText(QPointF(r.left()+6,r.top()-8),label);}
        if(roi.type<=1) p->drawRect(r);else {p->drawEllipse(r);if(roi.type==3){double iw=std::min(roi.inner,roi.width/2-2); double ih=std::min(roi.inner,roi.height/2-2);p->setPen(QPen(isSelected()?color:QColor("#3aa0ff"),4));p->drawEllipse(QRectF(-iw,-ih,iw*2,ih*2));}}
        if(!roiLabel.isEmpty()){
            p->setPen(color);p->drawText(r.topLeft()+QPointF(5,16),roiLabel);
        }
        if(isSelected()&&!locked){
            p->setPen(QPen(Qt::white,1));p->setBrush(color);
            for(QPointF q:handles())p->drawRect(QRectF(q.x()-6,q.y()-6,12,12));
            if(roi.type==3){p->setPen(QPen(QColor("#ff543a"),3));p->setBrush(QColor("#ff543a"));p->drawEllipse(QPointF(roi.inner,0),8,8);}
            if(roi.type==1){p->setPen(QPen(color,4));p->drawLine(QPointF(0,-roi.height/2),QPointF(0,-roi.height/2-23));p->setBrush(QColor("#ff543a"));p->drawEllipse(QPointF(0,-roi.height/2-23),8,8);}
        }
        p->restore();
    }
    QVector<QPointF> handles()const {
        const double x=roi.width/2,y=roi.height/2;
        const double diagonal=roi.type>=2?std::sqrt(0.5):1.0;
        return {{-x*diagonal,-y*diagonal},{0,-y},{x*diagonal,-y*diagonal},{x,0},
                {x*diagonal,y*diagonal},{0,y},{-x*diagonal,y*diagonal},{-x,0}};
    }
protected:
    QVariant itemChange(GraphicsItemChange c,const QVariant &v)override {if(c==ItemPositionHasChanged){roi.center=pos();if(handle_<0)notifyDrag();}return QGraphicsItem::itemChange(c,v);}
    void mousePressEvent(QGraphicsSceneMouseEvent *e)override{
        if(locked){if(lockedPoke)lockedPoke();e->accept();handle_=-2;return;}
        const bool allowHandles=!preciseRectHit||isSelected();
        if(pressed)pressed();
        QPointF q=e->pos();QTransform rotation;rotation.rotate(-roi.angle);q=rotation.map(q);
        handle_=-1;
        const auto h=handles();
        double nearest=std::numeric_limits<double>::infinity();
        const auto tryHandle=[&](int index,const QPointF& point,double tolerance){
            const double distance=QLineF(q,point).length();
            if(distance<tolerance&&distance<nearest){nearest=distance;handle_=index;}
        };
        if(allowHandles)
            for(int k=0;k<h.size();++k)tryHandle(k,h[k],12);
        if(roi.type==1)tryHandle(8,QPointF(0,-roi.height/2-23),17);
        if(roi.type==3)tryHandle(9,QPointF(roi.inner,0),18);
        if(handle_>=0){
            if(scene()&&!isSelected())scene()->clearSelection();
            setSelected(true);
            resizeStart_=roi;
            pressPosition_=mapToParent(e->pos());
            if(handle_<8)resizeHandle_=h[handle_];
            e->accept();
            return;
        }
        QGraphicsItem::mousePressEvent(e);
    }
    void mouseMoveEvent(QGraphicsSceneMouseEvent *e)override{
        if(locked||handle_==-2){e->accept();return;}
        if(handle_<0){QGraphicsItem::mouseMoveEvent(e);return;}
        if(handle_==9){roi.inner=std::max(3.0,std::min(roi.width/2-3,std::hypot(e->pos().x(),e->pos().y())));update();if(changed && !notifyOnReleaseOnly)changed();if(moving)moving();return;}
        if(handle_==8){roi.angle=std::atan2(e->pos().y(),e->pos().x())*180.0/M_PI+90.0;update();if(changed && !notifyOnReleaseOnly)changed();if(moving)moving();return;}
        resizeFromHandle(mapToParent(e->pos()));
        notifyDrag();
        e->accept();
    }
    void mouseReleaseEvent(QGraphicsSceneMouseEvent *e)override{if(locked||handle_==-2){handle_=-1;e->accept();return;}handle_=-1;QGraphicsItem::mouseReleaseEvent(e);if(changed)changed();}
private:
    void notifyDrag(){
        if(changed&&!notifyOnReleaseOnly)changed();
        if(moving)moving();
    }

    void resizeFromHandle(const QPointF& pointer){
        constexpr double minimumSize=12.0;
        QTransform rotation;
        rotation.rotate(resizeStart_.angle);
        const QPointF delta=rotation.inverted().map(pointer-pressPosition_);

        QPointF centreOffset;
        double width=resizeStart_.width;
        double height=resizeStart_.height;
        if(roi.type>=2){
            const double radius=std::hypot(resizeHandle_.x(),resizeHandle_.y());
            if(radius<=0)return;
            const QPointF direction=resizeHandle_/radius;
            const double diameter=std::max(minimumSize,2*radius+QPointF::dotProduct(delta,direction));
            // Keep the point across the diameter from the dragged handle fixed.
            centreOffset=direction*(diameter/2-radius);
            width=height=diameter;
        }else{
            const auto resizeAxis=[minimumSize](double side,double movement,double& length){
                if(side==0)return 0.0;
                const double direction=side>0?1.0:-1.0;
                const double next=std::max(minimumSize,length+direction*movement);
                const double offset=direction*(next-length)/2;
                length=next;
                return offset;
            };
            centreOffset.setX(resizeAxis(resizeHandle_.x(),delta.x(),width));
            centreOffset.setY(resizeAxis(resizeHandle_.y(),delta.y(),height));
        }

        prepareGeometryChange();
        roi.width=width;
        roi.height=height;
        if(roi.type==3)roi.inner=std::min(resizeStart_.inner,width/2-3);
        setPos(resizeStart_.center+rotation.map(centreOffset));
        update();
    }

    int handle_=-1;
    ROI resizeStart_;
    QPointF pressPosition_,resizeHandle_;
};

class ShieldItem:public QGraphicsPolygonItem {
public:
    std::function<void()> changed,pressed;
    explicit ShieldItem(const QPolygonF& p):QGraphicsPolygonItem(p){setFlags(ItemIsMovable|ItemIsSelectable);setPen(QPen(QColor("#ff4444"),3));setBrush(QColor(255,0,0,35));setZValue(7);}
    QRectF boundingRect()const override{return QGraphicsPolygonItem::boundingRect().adjusted(-8,-8,8,8);}
    QPainterPath shape()const override{auto path=QGraphicsPolygonItem::shape();for(auto pt:polygon())path.addEllipse(pt,8,8);return path;}
    void paint(QPainter* p,const QStyleOptionGraphicsItem* o,QWidget* w)override{
        QGraphicsPolygonItem::paint(p,o,w);p->setBrush(QColor("#ff4444"));p->setPen(Qt::white);for(auto q:polygon())p->drawRect(QRectF(q.x()-4,q.y()-4,8,8));
    }
protected:
    void mousePressEvent(QGraphicsSceneMouseEvent* e)override{
        if(pressed)pressed();
        if(e->modifiers()&Qt::ShiftModifier){mouseDoubleClickEvent(e);return;}
        vertex=-1;auto p=polygon();for(int k=0;k<p.size();++k)if(QLineF(e->pos(),p[k]).length()<10){vertex=k;break;}
        if(vertex>=0&&e->button()==Qt::RightButton&&p.size()>3){p.remove(vertex);setPolygon(p);vertex=-1;e->accept();if(changed)changed();return;}
        if(vertex>=0){setSelected(true);e->accept();return;}QGraphicsPolygonItem::mousePressEvent(e);
    }
    void mouseMoveEvent(QGraphicsSceneMouseEvent* e)override{if(vertex>=0){auto p=polygon();p[vertex]=e->pos();setPolygon(p);e->accept();}else QGraphicsPolygonItem::mouseMoveEvent(e);}
    void mouseReleaseEvent(QGraphicsSceneMouseEvent* e)override{vertex=-1;QGraphicsPolygonItem::mouseReleaseEvent(e);if(changed)changed();}
    void mouseDoubleClickEvent(QGraphicsSceneMouseEvent* e)override{
        auto p=polygon();if(p.size()>=12)return;int at=0;double best=1e100;
        for(int k=0;k<p.size();++k){QPointF a=p[k],v=p[(k+1)%p.size()]-a,q=e->pos()-a;double vv=QPointF::dotProduct(v,v);double t=vv>0?qBound(0.,QPointF::dotProduct(q,v)/vv,1.):0;double dist=QLineF(e->pos(),a+t*v).length();if(dist<best){best=dist;at=k+1;}}
        p.insert(at,e->pos());setPolygon(p);e->accept();if(changed)changed();
    }
private:int vertex=-1;
};
class ImageView:public QGraphicsView {
public:
    explicit ImageView(QWidget *p=nullptr):QGraphicsView(p){scene_=new QGraphicsScene(this);setScene(scene_);setDragMode(RubberBandDrag);setRenderHints(QPainter::Antialiasing|QPainter::SmoothPixmapTransform);setBackgroundBrush(QColor("#20252c"));setMinimumSize(S(340),S(250));}
    void showImage(const cv::Mat& m,bool preserveView=false){
        auto im=qimage(m);
        const bool sameSize=hasImage_ && !im.isNull() && lastSize_==im.size();
        scene_->clear();items.clear();
        if(im.isNull()){hasImage_=false;scene_->setSceneRect(QRectF());return;}
        scene_->addPixmap(QPixmap::fromImage(im));
        scene_->setSceneRect(QRectF(0,0,im.width(),im.height()));
        if(!preserveView || !sameSize || fitRegionChanged_)fitImage();
        lastSize_=im.size();hasImage_=true;
    }
    ROIItem* addROI(const ROI&r){auto *o=new ROIItem(r);scene_->addItem(o);items.push_back(o);return o;}
    QVector<ROIItem*> items;
    // The scene (a child) is deleted after this view's members: without this its
    // selectionChanged reaches handlers that read the already-destroyed items list.
    ~ImageView()override{if(scene_)scene_->blockSignals(true);}
    void zoom(double factor){manualZoom_=true;scale(factor,factor);}
    void setFitRegion(const QRectF& region=QRectF()){
        if(fitRegion_==region)return;
        fitRegion_=region;
        fitRegionChanged_=true;
    }
    void fitImage(){
        manualZoom_=false;
        fitRegionChanged_=false;
        const QRectF sceneBounds=scene_->sceneRect();
        const QRectF bounds=fitRegion_.intersected(sceneBounds);
        if(!sceneBounds.isEmpty())fitInView(bounds.isEmpty()?sceneBounds:bounds,Qt::KeepAspectRatio);
    }
protected:void resizeEvent(QResizeEvent*e)override{QGraphicsView::resizeEvent(e);if(scene_&&!manualZoom_)fitImage();}
    void wheelEvent(QWheelEvent*e)override{manualZoom_=true;scale(e->angleDelta().y()>0?1.13:1/1.13,e->angleDelta().y()>0?1.13:1/1.13);}
private:QGraphicsScene*scene_{};bool manualZoom_=false,hasImage_=false;QSize lastSize_;QRectF fitRegion_;bool fitRegionChanged_=false;
};
// Character boxes drawn by hand over the straightened OCR row (Teach tab). Drag on
// empty space to draw a box, drag a box to move it, drag its edges or corners to
// resize it; Delete or right-click removes a box. Boxes are in the row's own pixels
// and numbered left to right, as the cut table numbers them.
class CharBoxEditor:public QWidget {
public:
    std::function<void()> changed;
    explicit CharBoxEditor(const QImage&row,QWidget*p=nullptr):QWidget(p),row_(row){
        setMouseTracking(true);setFocusPolicy(Qt::StrongFocus);setMinimumSize(S(400),S(120));}
    QVector<QRect> boxes()const{QVector<QRect> b=boxes_;std::sort(b.begin(),b.end(),[](const QRect&a,const QRect&c){return a.x()<c.x();});return b;}
    // Positions (from 1, left to right) of boxes under half the median height:
    // almost always a stray drag rather than a character.
    QVector<int> tinyBoxes()const{const auto b=boxes();QVector<int> h;for(const QRect&r:b)h<<r.height();if(h.size()<3)return {};
        std::sort(h.begin(),h.end());const int med=h[h.size()/2];QVector<int> out;
        for(int n=0;n<b.size();++n)if(b[n].height()*2<med)out<<n+1;return out;}
    void setBoxes(const QVector<QRect>&b){boxes_.clear();for(const QRect&r:b){const QRect c=r&imageRect();if(c.width()>=3&&c.height()>=3)boxes_<<c;}sel_=-1;update();notify();}
protected:
    QSize sizeHint()const override{return QSize(S(1200),S(400));}
    void paintEvent(QPaintEvent*)override{
        QPainter p(this);p.fillRect(rect(),QColor("#20252c"));if(row_.isNull())return;
        p.setRenderHint(QPainter::SmoothPixmapTransform);p.drawImage(toWidget(imageRect()),row_);
        QVector<int> order(boxes_.size());std::iota(order.begin(),order.end(),0);
        std::sort(order.begin(),order.end(),[this](int a,int b){return boxes_[a].x()<boxes_[b].x();});
        QFont f=p.font();f.setBold(true);f.setPixelSize(std::max(11,S(16)));p.setFont(f);
        const QVector<int> tiny=tinyBoxes();
        for(int n=0;n<order.size();++n){
            const int k=order[n];const QRectF r=toWidget(boxes_[k]);const bool on=k==sel_;
            const QColor c=on?QColor("#ffd400"):tiny.contains(n+1)?QColor("#ff3b3b"):QColor("#22dd55");
            p.setPen(QPen(c,on?2.5:1.5));p.setBrush(Qt::NoBrush);p.drawRect(r);
            p.drawText(QPointF(r.left()+2,std::max<qreal>(r.top()-4,S(14))),QString::number(n+1));
            if(on){p.setBrush(c);const double h=S(4);for(const QPointF&q:{r.topLeft(),r.topRight(),r.bottomLeft(),r.bottomRight()})p.drawRect(QRectF(q.x()-h,q.y()-h,2*h,2*h));}
        }
    }
    void mousePressEvent(QMouseEvent*e)override{
        setFocus();const QPointF w=e->pos();
        if(e->button()==Qt::RightButton){const int k=boxAt(w);if(k>=0){boxes_.removeAt(k);sel_=-1;update();notify();}return;}
        if(e->button()!=Qt::LeftButton)return;
        anchor_=toImage(w);
        if(sel_>=0&&(edges_=edgesAt(toWidget(boxes_[sel_]),w))){drag_=Resize;start_=boxes_[sel_];return;}
        const int k=boxAt(w);
        if(k>=0){sel_=k;drag_=Move;start_=boxes_[k];update();return;}
        boxes_<<QRect(anchor_,QSize(1,1));sel_=boxes_.size()-1;drag_=Create;update();
    }
    void mouseMoveEvent(QMouseEvent*e)override{
        const QPointF w=e->pos();
        if(drag_==None){const int ed=sel_>=0?edgesAt(toWidget(boxes_[sel_]),w):0;
            setCursor(ed==5||ed==10?Qt::SizeFDiagCursor:ed==6||ed==9?Qt::SizeBDiagCursor:ed&3?Qt::SizeHorCursor:ed&12?Qt::SizeVerCursor:boxAt(w)>=0?Qt::SizeAllCursor:Qt::CrossCursor);return;}
        const QPoint at=toImage(w);QRect r;
        if(drag_==Create)r=QRect(anchor_,at).normalized();
        else if(drag_==Move){r=start_.translated(at-anchor_);
            r.moveLeft(std::clamp(r.left(),0,std::max(0,row_.width()-r.width())));r.moveTop(std::clamp(r.top(),0,std::max(0,row_.height()-r.height())));}
        else{r=start_;const QPoint d=at-anchor_;
            if(edges_&1)r.setLeft(r.left()+d.x());if(edges_&2)r.setRight(r.right()+d.x());
            if(edges_&4)r.setTop(r.top()+d.y());if(edges_&8)r.setBottom(r.bottom()+d.y());r=r.normalized();}
        boxes_[sel_]=r&imageRect();update();
    }
    void mouseReleaseEvent(QMouseEvent*)override{
        if(drag_==None)return;
        if(sel_>=0){const QRectF r=toWidget(boxes_[sel_]);   // a click or a slip of the mouse, not a box
            if(boxes_[sel_].width()<3||boxes_[sel_].height()<3||(drag_==Create&&(r.width()<S(12)||r.height()<S(12)))){boxes_.removeAt(sel_);sel_=-1;}}
        drag_=None;update();notify();
    }
    void keyPressEvent(QKeyEvent*e)override{
        if((e->key()==Qt::Key_Delete||e->key()==Qt::Key_Backspace)&&sel_>=0){boxes_.removeAt(sel_);sel_=-1;update();notify();return;}
        QWidget::keyPressEvent(e);
    }
private:
    enum Drag{None,Create,Move,Resize};
    QImage row_;QVector<QRect> boxes_;int sel_=-1;Drag drag_=None;int edges_=0;QPoint anchor_;QRect start_;
    void notify(){if(changed)changed();}
    QRect imageRect()const{return QRect(0,0,row_.width(),row_.height());}
    double scale()const{return row_.isNull()?1.0:std::min(width()/double(row_.width()),height()/double(row_.height()));}
    QPointF origin()const{const double s=scale();return QPointF((width()-row_.width()*s)/2,(height()-row_.height()*s)/2);}
    QRectF toWidget(const QRect&r)const{const double s=scale();return QRectF(origin()+QPointF(r.x()*s,r.y()*s),QSizeF(r.width()*s,r.height()*s));}
    QPoint toImage(const QPointF&w)const{const double s=scale();const QPointF q=(w-origin())/s;
        return QPoint(std::clamp(int(std::lround(q.x())),0,row_.width()),std::clamp(int(std::lround(q.y())),0,row_.height()));}
    int boxAt(const QPointF&w)const{for(int k=boxes_.size()-1;k>=0;--k)if(toWidget(boxes_[k]).contains(w))return k;return -1;}
    // Which edges of `r` the point is on: 1 left, 2 right, 4 top, 8 bottom.
    int edgesAt(const QRectF&r,const QPointF&w)const{
        const double t=S(6);if(!r.adjusted(-t,-t,t,t).contains(w))return 0;int e=0;
        if(std::abs(w.x()-r.left())<=t)e|=1;else if(std::abs(w.x()-r.right())<=t)e|=2;
        if(std::abs(w.y()-r.top())<=t)e|=4;else if(std::abs(w.y()-r.bottom())<=t)e|=8;
        return e;
    }
};

struct Operation {const char*group;const char*name;Op op;};
static const Operation operations[]={
{"Threshold","Manual Threshold",Op::Manual},{"Threshold","Auto Otsu",Op::Otsu},{"Threshold","Color Threshold",Op::ColorThreshold},
{"Morphology","Erode",Op::Erode},{"Morphology","Dilate",Op::Dilate},{"Morphology","Open",Op::Open},{"Morphology","Close",Op::Close},{"Morphology","Gradient",Op::Gradient},{"Morphology","Extract Border",Op::ExtractBorder},{"Morphology","Top Hat",Op::TopHat},{"Morphology","Black Hat",Op::BlackHat},
{"Filter","Gaussian",Op::Gaussian},{"Filter","Median",Op::Median},{"Filter","Sharpen",Op::Sharpen},{"Filter","Edge Enhance",Op::EdgeEnhance},
{"Edge","Sobel X",Op::SobelX},{"Edge","Sobel Y",Op::SobelY},{"Edge","Laplacian",Op::Laplacian},{"Edge","Canny",Op::Canny},{"Edge","Auto Canny",Op::AutoCanny},
{"Enhancement","Component Size Filter",Op::ComponentSize},{"Enhancement","Normalization",Op::Normalize},{"Enhancement","CLAHE",Op::CLAHE},{"Enhancement","Histogram Stretch",Op::HistStretch},{"Enhancement","Histogram Equalization",Op::HistEqualize},{"Enhancement","Gray to 8-bit (Normalize)",Op::GrayNormalize8},
{"Color","Extract Color Plane",Op::ExtractColorPlane},{"Color","BGR to Gray",Op::BGR2Gray},
{"Geometry","Mirror",Op::Mirror},{"Geometry","Rotate",Op::Rotate},{"Geometry","Crop ROI",Op::CropROI},{"Geometry","Affine Transform",Op::Affine},{"Geometry","Perspective Transform",Op::Perspective}};
static QString opname(Op op){for(auto&o:operations)if(o.op==op)return o.name;return "Unknown";}

// Help text viewer that also shows screenshots from resources/page_help.qrc,
// scaled smoothly beforehand (QTextBrowser's own scaling of a 1850 px
// screenshot is blocky; setHtml would drop resources added to the document).
struct HelpBrowser:QTextBrowser{
    using QTextBrowser::QTextBrowser;
    QHash<QString,QImage> images;
    // Registers ":/page_help/<file>" at `width` px; returns the <img> src, or
    // an empty string when the picture is missing.
    QString addShot(const QString& file,int width){
        const QImage image(":/page_help/"+file);
        if(image.isNull())return QString();
        const QString url="pagehelp:"+file;
        images.insert(url,image.scaledToWidth(std::min(width,image.width()),Qt::SmoothTransformation));
        return url;
    }
    QVariant loadResource(int type,const QUrl& name)override{
        const auto it=images.constFind(name.toString());
        return it!=images.constEnd()?QVariant(*it):QTextBrowser::loadResource(type,name);
    }
};

class Wizard:public QMainWindow{
public:
    // Scenes emit selectionChanged while their items are deleted at shutdown;
    // the handlers then touch lists and widgets that are already gone.
    ~Wizard()override{for(auto*s:findChildren<QGraphicsScene*>())s->blockSignals(true);}
    Wizard(){setAcceptDrops(true);setWindowTitle("Vision Inspection Setup — Qt Widgets");
        // 1500x900 (scaled) when the screen has room, otherwise the screen's usable area.
        {QSize want(S(1500),S(900));if(const QScreen*scr=QGuiApplication::primaryScreen())want=want.boundedTo(scr->availableGeometry().size());resize(want);}auto*c=new QWidget;setCentralWidget(c);auto*root=new QVBoxLayout(c);root->setContentsMargins(S(16),S(12),S(16),S(14));
        auto* header=new QHBoxLayout;
        auto* top=new QLabel("VISION INSPECTION SETUP");
        top->setObjectName("Brand");
        header->addWidget(top,1);
        editingLabel_=new QLabel;
        header->addWidget(editingLabel_);
        root->addLayout(header);

        auto* stepRow=new QHBoxLayout;
        stepRow->setSpacing(S(4));
        stepRow->addStretch();
        auto* pageGroup=new QButtonGroup(this);
        pageGroup->setExclusive(true);
        const QStringList pageNames={"Login","Import Image","Flowchart Design","ROI Selection",
                                     "Preprocessing","Detection + Relationships","Run Mode"};
        for(int index:{0,2,1,3,4,5,6}){
            auto* step=new QPushButton(pageNames[index]);
            step->setObjectName("PageStep");
            step->setCheckable(true);
            step->setAutoDefault(false);
            step->setCursor(Qt::PointingHandCursor);
            step->setToolTip(QString("Open %1").arg(pageNames[index]));
            pageGroup->addButton(step,index);
            pageSteps_[index]=step;
            stepRow->addWidget(step);
            connect(step,&QPushButton::clicked,this,[this,index]{
                if(index!=page_)navigate(index);
            });
        }
        stepRow->addStretch();
        auto* pageInfo=btn("i  Page Help");pageInfo->setToolTip("Instructions for the current page");
        pageInfo->setAccessibleName("Current page instructions");
        pageInfo->setStyleSheet("QPushButton { color: #0868dc; font-weight: bold; }");
        stepRow->addWidget(pageInfo);root->addLayout(stepRow);
        connect(pageInfo,&QPushButton::clicked,this,[this]{showPageHelp(page_);});
        stack_=new QStackedWidget;root->addWidget(stack_,1);
        makeLogin();makeImport();makeWindows();makeROI();makePreprocessing();makeDetection();makeRunMode();
        auto*nav=new QHBoxLayout;root->addLayout(nav);prev_=btn("◀  Previous");next_=btn("Next  ▶",true);prev_->setMinimumWidth(S(145));next_->setMinimumWidth(S(180));next_->setMinimumHeight(S(49));nav->addWidget(prev_);nav->addStretch();nav->addWidget(next_);
        connect(prev_,&QPushButton::clicked,this,[this]{navigate(page_==6||page_==1?2:page_==2?0:page_==3?1:page_-1);});connect(next_,&QPushButton::clicked,this,[this]{if(page_==0&&userEdit_->text().trimmed().isEmpty()){QMessageBox::information(this,"Login","Enter an operator name.");return;}if(page_==1&&(!sourceExists(importSource_)||imageSources_[importSource_].raw.empty())){QMessageBox::information(this,"Import","Import an image first.");return;}if(page_==0){navigate(2);return;}if(page_==1){navigate(3);return;}if(page_==6){saveProject();return;}if(page_==2){editFlowSettings();return;}if(page_==5){for(const auto&n:flow_.nodes)if(n.type=="Inspection"&&n.window==active_)flowSelected_=n.id;navigate(2);return;}navigate(page_+1);});
        windows_.push_back({"Block 1","",true,{},{}});flow_.reset(1);navigate(0);
        setStyleSheet(scaledStyle(R"(QWidget{font-family:'DejaVu Sans';font-size:12px;color:#1b2d46;background:#f4f7fb}QFrame#Panel{background:white;border:1px solid #dfe7f1;border-radius:10px}QFrame#Panel QLabel,QFrame#Panel QCheckBox,QFrame#Panel QSpinBox,QFrame#Panel QDoubleSpinBox,QFrame#Panel QLineEdit,QFrame#Panel QComboBox,QFrame#Panel QListWidget,QFrame#Panel QTreeWidget{background:white}QPushButton{background:#edf3fa;border:1px solid #cdd9e8;border-radius:6px;padding:7px 11px}QPushButton:hover{background:#dceafa}
QPushButton#PageStep{background:transparent;border:1px solid transparent;border-radius:6px;padding:6px 7px}
QPushButton#PageStep:hover{background:#e2efff;color:#0759b5;border-color:#b9d6f7}
QPushButton#PageStep:focus{border-color:#6ca7e7}
QPushButton#PageStep:checked{background:#d8eaff;border-color:#afcff3;color:#074c97;font-weight:bold}
QPushButton#PageStep:checked:hover{background:#cae2ff}QPushButton[primary="true"]{background:#0868dc;color:white;font-weight:bold;border:1px solid #0868dc}QPushButton[primary="true"]:hover{background:#005ac7}QLineEdit,QSpinBox,QDoubleSpinBox,QComboBox,QListWidget,QTreeWidget{background:white;border:1px solid #cfd9e6;border-radius:5px;padding:4px}QLabel#Brand{font-weight:bold;font-size:19px;color:#11233e}QLabel#PageTitle{font-weight:bold;font-size:20px;color:#132a47}QLabel#ImageDisplay{background:#20252c;color:#cedbed;border-radius:6px}QListWidget::item:selected{background:#d8eaff;color:#123f82})"));
    }
private:
    struct ImageSource { QString name,path; int crop=0; cv::Mat raw; cv::Mat working; };
    QVector<ImageSource> imageSources_{{"Image 1",QString(),0,cv::Mat()}};
    int importSource_=0;
    QHash<int,cv::Mat> runSourceImages_; QHash<int,QString> runSourcePaths_;
    static cv::Mat decodeSource(const QString& path){
        QFile f(path); if(!f.open(QIODevice::ReadOnly))return {}; auto bytes=f.readAll(); if(bytes.isEmpty())return {};
        try { cv::Mat buf(1,int(bytes.size()),CV_8U,(void*)bytes.constData()); auto src=cv::imdecode(buf,cv::IMREAD_UNCHANGED);
            if(!src.empty()&&src.depth()!=CV_8U){cv::Mat t;src.convertTo(t,CV_MAKETYPE(CV_8U,src.channels()),src.depth()==CV_16U?1.0/256.0:1);src=t;}return src;
        } catch(const cv::Exception&) {return {};}
    }
    static cv::Mat cropSource(const cv::Mat& raw,int mode){if(raw.empty())return {};if(mode==1&&raw.cols>=2)return raw(cv::Rect(0,0,raw.cols/2,raw.rows)).clone();if(mode==2&&raw.cols>=2)return raw(cv::Rect(raw.cols/2,0,raw.cols-raw.cols/2,raw.rows)).clone();return raw.clone();}
    bool sourceExists(int id)const{return id>=0&&id<imageSources_.size();}
    bool sameImageFrame(int a,int b)const{if(!sourceExists(a)||!sourceExists(b))return false;const auto&x=imageSources_[a];const auto&y=imageSources_[b];return !x.path.isEmpty()&&QFileInfo(x.path).absoluteFilePath()==QFileInfo(y.path).absoluteFilePath()&&x.crop==y.crop;}
    QString sourceLabel(int id)const{return sourceExists(id)?imageSources_[id].name:QString("Missing source");}
    QString blockImagePath(int wi)const{int id=windows_[wi].imageSourceId;return sourceExists(id)?imageSources_[id].path:QString();}
    void useBlockImage(){if(active_<0||active_>=windows_.size())return;int id=windows_[active_].imageSourceId;if(!sourceExists(id)){original_.release();return;}auto&src=imageSources_[id];if(src.working.empty()&&!src.raw.empty())src.working=cropSource(src.raw,src.crop);original_=src.working;}
    void showImportSource(int id){if(!sourceExists(id))return;importSource_=id;auto &src=imageSources_[id];source_=src.raw;imagePath_=src.path;{QSignalBlocker b(importCrop_);importCrop_->setCurrentIndex(src.crop);}applyImportCrop();if(!imagePath_.isEmpty())syncFolder(imagePath_);else{folderFiles_.clear();folderIndex_=-1;updateFolderNav();}}
    QVector<InspectWindow> windows_;cv::Mat source_,original_,preview_;QString imagePath_;int active_=0,page_=0,nextRoiId_=1;int activeROI_=0;
    struct FlowEdit final : QUndoCommand {
        struct IndexedEdge { int index; FlowEdge edge; };
        QVector<IndexedEdge> edges;
        int nodeIndex=-1;
        FlowNode node;
        InspectWindow inspection;
        bool addition=false;
        bool alreadyApplied=false;
        std::function<void(FlowEdit&,bool)> apply;
        void redo() override {
            if(alreadyApplied){
                alreadyApplied=false;
                return;
            }
            apply(*this,addition);
        }
        void undo() override { apply(*this,!addition); }
    };
    QUndoStack flowHistory_;
    FlowGraph flow_; QGraphicsScene* flowScene_{}; FlowCanvas* flowView_{}; QComboBox *flowFrom_{},*flowTo_{},*flowPort_{}; QListWidget* flowLinks_{}; QLabel* flowInfo_{}; int flowSelected_=0; bool flowDrawing_=false; QHash<int,FlowItem*> flowItems_; QVector<QGraphicsItem*> flowArrows_; QHash<int,int> flowStates_; QHash<int,double> flowValues_; QHash<int,vision_rel::Geometry> flowGeometry_; QHash<int,cv::Mat> flowOverlays_; QComboBox* flowReview_{}; bool flowRun_=false; bool stepFlow_=false; bool flowInspectionFault_=false; int nextDetectionId_=1; int nextRelationshipId_=1;
    bool syncingDetectionSelection_ = false; QTabWidget* detectionTabs_{};
    // Deep Learning: a model's FIRST run loads it into every engine (CUDA, ONNX
    // Runtime, OpenCV dnn, OpenVINO) and takes several seconds. dlLoaded_ holds
    // "feature|model|engine" keys already loaded; dlLoading_ stops a preview
    // re-entering while the screen is repainted before that load.
    QSet<QString> dlLoaded_;
    bool dlLoading_ = false;
    QStackedWidget*stack_{};QLabel*editingLabel_{};QPushButton*pageSteps_[7]{};QPushButton*prev_{},*next_{};QLineEdit*userEdit_{},*projectEdit_{};QLabel*fileMeta_{},*importPreview_{};QListWidget*windowList_{},*roiList_{},*pipelineList_{};QLineEdit*windowName_{};QTextEdit*windowDesc_{};QCheckBox*windowEnabled_{},*autoPreview_{};QComboBox*importCrop_{};QSpinBox*windowCount_{},*multiCount_{},*roiInner_{};QComboBox*roiWindowCombo_{},*prepWindowCombo_{},*prepRoiCombo_{},*category_{},*operation_{};ImageView*windowImage_{},*roiImage_{};ImageView*rawPreview_{},*outPreview_{};QLabel*pipelineStatus_{};QFormLayout*parameterForm_{};QTimer*timer_{};QComboBox*detWindow_{},*detRoi_{},*detCategory_{};QLineEdit*detSearch_{};QListWidget*detCatalog_{},*detAdded_{};QLabel*detStatus_{};QFormLayout*detParams_{};QDoubleSpinBox*pixelMm_{}; ImageView*detLineView_{}; QLabel*detLineResult_{}; QTimer*detLineTimer_{}; QTableWidget*measurementTable_{}; QComboBox*relWindow_{},*relA_{},*relB_{}; QListWidget*relPairs_{};QTableWidget*relTable_{};ImageView*relImage_{};QLabel*relStatus_{};bool refreshingRel_=false; QComboBox*runWindow_{};QTableWidget*runTable_{};ImageView*runImage_{};QLabel*runStatus_{};QCheckBox*runRelations_{};QStringList runFiles_;int runIndex_=0; QHash<int,vizalg::Model> trainedModels_;
    // OCR Tool panel (Tools page): Settings + Teach tabs.
    struct OcrTeachUi{QJsonObject preview;QStringList labels;QSet<int> confirmed;int featureIndex=-1;
        QLineEdit*expected{},*library{},*operatorName{},*placement{},*session{};QCheckBox*single{},*fromFailure{};
        QLabel*source{},*blocker{},*measured{},*cellCount{},*previewImage{},*storeResult{},*censusLine{},*censusWarn{},*classifierLine{},*calibrateResult{};
        QTableWidget*cells{},*perLabel{};QListWidget*glyphs{};QPushButton*store{};
        QLabel*manualLine{},*storeWhy{};QPushButton*autoCut{};
        // Step-by-step layout: the step bar, one status banner, Back / Next.
        QStackedWidget*steps{};QVector<QPushButton*> stepButtons;QLabel*banner{};QWidget*sink{};QPushButton*next{},*back{};QLabel*stepOf{};QWidget*nav{};int cutSerial=0;};
    QWidget*detParamBox_{},*detRightPanel_{},*detParamFooter_{};QVBoxLayout*detMiddleLayout_{};QSplitter*detBody_{};bool toolWindowOpen_=false;   // the feature tool window
    OcrTeachUi ocrTeach_;bool ocrTeachActive_=false;std::unique_ptr<sv_ocr_tool::Teacher> ocrTeacher_;
    // What the operator typed in Teach, and which tab was open, per OCR Tool -- kept
    // while they go to the Import page to change the image and come back.
    // manualBoxes: character boxes drawn by hand, in the pixels of a patch of
    // manualPatch's size; empty = the automatic cut.
    struct OcrTeachMemory{QString expected,placement,session;bool single=false,fromFailure=false,teachTabOpen=false;int step=0;
        QVector<QRect> manualBoxes;QSize manualPatch;};
    QHash<int,OcrTeachMemory> ocrTeachMemory_;
    QHash<QString,bool> foldOpen_;   // which foldable settings sections are open, kept across panel rebuilds
    // Image folder navigation on the Import page.
    QString folderDir_;QStringList folderFiles_;int folderIndex_=-1;QPushButton*folderPrev_{},*folderNext_{};QLabel*folderPos_{};
    // Fixture panel on the ROI Selection page.
    QPushButton*fixAdd_{},*fixTeach_{},*fixDelete_{},*fixTest_{};QLabel*fixPreview_{},*fixPreviewHint_{},*fixPreviewChips_{};QButtonGroup*fixPreviewModes_{};QTimer*fixPreviewTimer_{};int fixPreviewMode_=0;cv::Rect fixPreviewRoi_;sv_fixture::Preview fixPreviewData_;bool fixCheckMuted_=false,fixCheckOpen_=false;QString fixCheckLast_;qint64 fixCheckLastMs_=0;QComboBox*fixMethod_{};QWidget*fixClassic_{};QCheckBox*fixEnabled_{},*fixGradient_{},*fixPatch_{},*fixSymmetric_{};QDoubleSpinBox*fixMinScore_{},*fixAngle_{},*fixMargin_{};QSpinBox*fixThreshold_{};QComboBox*fixKernel_{};QLabel*fixStatus_{};QWidget*fixSettings_{};
    void navigate(int index){if(index<0||index>6)return;page_=index;if(index==1){if(active_<0||active_>=windows_.size())return;importSource_=windows_[active_].imageSourceId;showImportSource(importSource_);}if(index>=3&&index<=5)useBlockImage();stack_->setCurrentIndex(index);pageSteps_[index]->setChecked(true);const bool editing=(index==1||(index>=3&&index<=5))&&active_>=0&&active_<windows_.size();editingLabel_->setText(editing?QString("Editing: %1").arg(windows_[active_].name):QString());prev_->setEnabled(index>0);prev_->setText(index==1||index==6?"◀  Return to Flowchart":"◀  Previous");next_->setText(index==6?"Finish / Save Project  ▶":index==5?"Done / Return to Flowchart  ▶":index==2?"Configure Block  ▶":"Next  ▶");if(index==2){if(flow_.node(flowSelected_)&&flow_.node(flowSelected_)->type=="Inspection")for(const auto&n:flow_.nodes)if(n.type=="Inspection"&&n.window==active_)flowSelected_=n.id;refreshWindows();}if(index==3)refreshROIPage();if(index==4)refreshPrepPage();if(index==5)refreshDetectionPage();if(index==6)refreshRunMode();}
    // Each page sits in a scroll area: on a screen smaller than the page's
    // minimum size (e.g. 1280x720) scrollbars appear instead of the window
    // growing past the screen edge. On a large screen nothing changes.
    QWidget*pageWidget(QVBoxLayout*&v){auto*w=new QWidget;v=new QVBoxLayout(w);v->setSpacing(S(12));
        auto*scroll=new QScrollArea;scroll->setWidgetResizable(true);scroll->setFrameShape(QFrame::NoFrame);scroll->setWidget(w);
        stack_->addWidget(scroll);return w;}
    void makeLogin(){QVBoxLayout*v;pageWidget(v);v->addStretch();auto*g=new QVBoxLayout;g->setContentsMargins(S(55),S(45),S(55),S(45));g->setSpacing(S(20));auto*w=panel(g);w->setMaximumWidth(S(700));auto*title=new QLabel("Vision Inspection Setup");title->setObjectName("PageTitle");title->setAlignment(Qt::AlignCenter);g->addWidget(title);auto*sub=new QLabel("Login to design your inspection flowchart");sub->setAlignment(Qt::AlignCenter);g->addWidget(sub);g->addWidget(new QLabel("Operator / User Name"));userEdit_=new QLineEdit;userEdit_->setPlaceholderText("Enter operator name (no password)");userEdit_->setMinimumHeight(S(44));g->addWidget(userEdit_);auto*b=btn("Login  →",true);g->addWidget(b);connect(b,&QPushButton::clicked,this,[this]{next_->click();});auto*row=new QHBoxLayout;row->addStretch();row->addWidget(w);row->addStretch();v->addLayout(row);v->addStretch();}
    void applyImportCrop(){
        if(source_.empty()){original_.release();if(importPreview_){importPreview_->setPixmap(QPixmap());importPreview_->setText("Choose an image");}if(fileMeta_)fileMeta_->setText("No image selected");return;}
        int mode=importCrop_?importCrop_->currentIndex():0;
        if(mode==1&&source_.cols>=2) original_=source_(cv::Rect(0,0,source_.cols/2,source_.rows)).clone();
        else if(mode==2&&source_.cols>=2) original_=source_(cv::Rect(source_.cols/2,0,source_.cols-source_.cols/2,source_.rows)).clone();
        else original_=source_.clone();
        if(fileMeta_) fileMeta_->setText(QString("%1\nSource: %2 × %3  |  Working image: %4 × %5\n%6 KB")
            .arg(QFileInfo(imagePath_).fileName()).arg(source_.cols).arg(source_.rows)
            .arg(original_.cols).arg(original_.rows).arg(QFileInfo(imagePath_).size()/1024));
        if(importPreview_)setPic(importPreview_,original_);
    }
    void loadImage(const QString&path){auto src=decodeSource(path);if(src.empty()){QMessageBox::warning(this,"Open Image","Cannot decode this image.");return;}auto &item=imageSources_[importSource_];item.raw=src;item.working.release();item.path=path;item.name=windows_[active_].name+" image";for(auto&w:windows_)if(w.imageSourceId==importSource_)w.fixture.infoValid=false;runFiles_.clear();flowStates_.clear();flowOverlays_.clear();flowValues_.clear();flowGeometry_.clear();showImportSource(importSource_);
        QTimer::singleShot(0,this,[this,name=QFileInfo(path).fileName()]{checkImageForFixture(original_,name,false);});}

    // ---------------- Fixture image check ----------------
    // Every new image for a block that has a fixture is checked: lighting in
    // the fixture box, contrast, overexposure, focus and, once taught, whether
    // the fixture still finds the part. Any problem opens one popup.
    // Called for imported and folder images. A live camera frame calls it with
    // live=true: the same problems are then shown at most every 15 s.
    static cv::Mat greyForCheck(const cv::Mat& img){
        cv::Mat g;if(img.empty())return g;
        if(img.channels()==1)g=img.clone();else cv::cvtColor(img,g,img.channels()==4?cv::COLOR_BGRA2GRAY:cv::COLOR_BGR2GRAY);
        if(g.depth()==CV_16U)g.convertTo(g,CV_8U,1.0/256);else if(g.depth()!=CV_8U)cv::normalize(g,g,0,255,cv::NORM_MINMAX,CV_8U);
        return g;}
    static double focusScore(const cv::Mat& grey){   // variance of the Laplacian: higher = sharper
        if(grey.empty())return 0;cv::Mat g=grey;const double side=std::max(g.cols,g.rows);
        if(side>1200)cv::resize(grey,g,cv::Size(),1200/side,1200/side,cv::INTER_AREA);
        cv::Mat lap;cv::Laplacian(g,lap,CV_64F);cv::Scalar m,sd;cv::meanStdDev(lap,m,sd);return sd[0]*sd[0];}
    QStringList fixtureImageProblems(const cv::Mat& img,const InspectWindow& w){
        QStringList out;const auto&fx=w.fixture;
        const cv::Mat g=greyForCheck(img);if(g.empty())return out;
        const cv::Rect box=fx.roi&cv::Rect(0,0,g.cols,g.rows);
        const cv::Mat part=box.area()>0?g(box):g;
        cv::Scalar mean,sd;cv::meanStdDev(part,mean,sd);
        const double white=100.0*cv::countNonZero(part>=250)/part.total();
        const bool taught=fx.taught();
        cv::Mat ref;cv::Scalar refMean,refSd;
        if(taught){ref=greyForCheck(fx.model.reference);const cv::Rect rb=fx.model.roi&cv::Rect(0,0,ref.cols,ref.rows);if(rb.area()>0)cv::meanStdDev(ref(rb),refMean,refSd);}
        if(taught&&(img.cols!=fx.model.reference.cols||img.rows!=fx.model.reference.rows))
            out<<QString("The image is %1 × %2 px, the teach image was %3 × %4 px. A different camera, lens or crop? The fixture was taught at the other size.")
                 .arg(img.cols).arg(img.rows).arg(fx.model.reference.cols).arg(fx.model.reference.rows);
        if(mean[0]<40)out<<QString("Too dark in the fixture box (brightness %1 of 255). Add light or open the aperture.").arg(int(mean[0]));
        else if(mean[0]>215)out<<QString("Too bright in the fixture box (brightness %1 of 255). Reduce light or exposure.").arg(int(mean[0]));
        else if(taught&&refSd[0]>0&&std::abs(mean[0]-refMean[0])>45)
            out<<QString("Lighting changed: the fixture box is %1 than in the teach image (brightness %2, teach %3).")
                 .arg(mean[0]<refMean[0]?"darker":"brighter").arg(int(mean[0])).arg(int(refMean[0]));
        if(white>35)out<<QString("%1% of the fixture box is pure white (overexposed). Detail there is lost.").arg(int(white));
        if(sd[0]<12)out<<"Very low contrast in the fixture box: the part hardly stands out from the background.";
        if(taught){const double focus=focusScore(g),rf=focusScore(ref);
            if(rf>0&&focus<0.45*rf)out<<QString("Blurrier than the teach image (sharpness %1% of the teach image). Check the focus and that the part is not moving.").arg(int(std::lround(100*focus/rf)));}  // no absolute focus test: sharpness depends on the part and the camera
        if(taught&&w.fixture.enabled&&out.isEmpty()){   // the image looks fine: does the fixture still find the part?
            auto model=fx.model;   // copy: locate builds its locator lazily
            const auto r=sv_fixture::locate(img,fx.settings,model,orientationJudge(w,img));
            if(!r.found)out<<"The fixture did not find the part in this image"+(r.message.empty()?QString("."):": "+QString::fromStdString(r.message).toHtmlEscaped());}
        return out;}
    void checkImageForFixture(const cv::Mat& img,const QString& source,bool live){
        if(fixCheckMuted_||fixCheckOpen_||img.empty()||active_<0||active_>=windows_.size())return;
        const InspectWindow& w=windows_[active_];if(!w.fixture.defined)return;
        QApplication::setOverrideCursor(Qt::WaitCursor);
        QStringList problems;try{problems=fixtureImageProblems(img,w);}catch(...){}
        QApplication::restoreOverrideCursor();
        if(problems.isEmpty()){fixCheckLast_.clear();return;}
        const QString sig=problems.join('|');const qint64 now=QDateTime::currentMSecsSinceEpoch();
        if(live&&sig==fixCheckLast_&&now-fixCheckLastMs_<15000)return;
        fixCheckLast_=sig;fixCheckLastMs_=now;
        QString html="<b>The fixture needs a good image.</b> "+QString(live?"The camera image":"This image")+
            (source.isEmpty()?QString():" (<i>"+source.toHtmlEscaped()+"</i>)")+" may not be good enough:<ul>";
        for(const auto&p:problems)html+="<li>"+p+"</li>";
        html+=QString("</ul>")+(w.fixture.taught()?"Fix the lighting or focus, or use another image. If the setup itself changed, teach the fixture again."
                                                 :"Fix the lighting or focus before you teach, or teach on another image.")+
            "<br>The <b>&#9432; Setup guide</b> shows what a good fixture image looks like.";
        QMessageBox box(QMessageBox::Warning,"Fixture - check the image",html,QMessageBox::Ok,this);
        box.setTextFormat(Qt::RichText);
        auto*guide=box.addButton("Open Setup guide",QMessageBox::HelpRole);
        auto*mute=new QCheckBox("Don't show this again until the program restarts");box.setCheckBox(mute);
        fixCheckOpen_=true;box.exec();fixCheckOpen_=false;
        if(mute->isChecked())fixCheckMuted_=true;
        if(box.clickedButton()==guide)showFixtureHelp();}


    // ---------------- Image folder (Import page) ----------------
    // The images beside the current one, so the operator can step through a
    // folder with Previous / Next. Same filter and order as Run Mode's folder
    // run, so "image 3 of 24" means the same image on every page.
    static QStringList folderImages(const QString&dir){
        return QDir(dir).entryList({"*.png","*.jpg","*.jpeg","*.bmp","*.tif","*.tiff","*.webp","*.PNG","*.JPG","*.JPEG","*.BMP","*.TIF","*.TIFF","*.WEBP"},QDir::Files,QDir::Name);
    }
    void syncFolder(const QString&path){
        const QFileInfo info(path);folderDir_=info.absolutePath();folderFiles_=folderImages(folderDir_);
        folderIndex_=folderFiles_.indexOf(info.fileName());updateFolderNav();
    }
    void updateFolderNav(){
        if(!folderPos_)return;const bool have=folderIndex_>=0&&!folderFiles_.isEmpty();
        folderPrev_->setEnabled(have&&folderIndex_>0);folderNext_->setEnabled(have&&folderIndex_+1<folderFiles_.size());
        folderPos_->setText(have?QString("%1 / %2  ·  %3").arg(folderIndex_+1).arg(folderFiles_.size()).arg(folderFiles_[folderIndex_]):"No folder");
        folderPos_->setToolTip(have?QDir(folderDir_).filePath(folderFiles_[folderIndex_]):QString());
    }
    void stepFolder(int delta){
        if(folderIndex_<0||folderFiles_.isEmpty())return;
        const int next=folderIndex_+delta;if(next<0||next>=folderFiles_.size())return;
        loadImage(QDir(folderDir_).filePath(folderFiles_[next]));
    }
    void makeImport(){QVBoxLayout*v;pageWidget(v);auto*head=new QLabel("Import Image — Current Inspection Block");head->setObjectName("PageTitle");v->addWidget(head);v->addWidget(new QLabel("Choose the image for this block only, then proceed to ROI Selection."));auto*row=new QHBoxLayout;v->addLayout(row,1);auto*l=new QVBoxLayout;auto*left=panel(l);left->setMinimumWidth(S(300));left->setMaximumWidth(S(410));row->addWidget(left);
        l->addWidget(new QLabel("Imported Image"));fileMeta_=new QLabel("No image selected");fileMeta_->setWordWrap(true);l->addWidget(fileMeta_);l->addSpacing(S(12));l->addWidget(new QLabel("Image crop before inspection"));importCrop_=new QComboBox;importCrop_->addItems({"Full Image","Left Half","Right Half"});l->addWidget(importCrop_);l->addWidget(new QLabel("Crop applies only to this Inspection block."));connect(importCrop_,QOverload<int>::of(&QComboBox::currentIndexChanged),this,[this](int i){imageSources_[importSource_].crop=i;imageSources_[importSource_].working.release();applyImportCrop();runFiles_.clear();flowStates_.clear();flowOverlays_.clear();});l->addStretch();auto*r=new QVBoxLayout;row->addWidget(panel(r),1);importPreview_=new QLabel("Drag and drop images onto the application, or choose Browse Image");importPreview_->setObjectName("ImageDisplay");importPreview_->setAlignment(Qt::AlignCenter);importPreview_->setMinimumHeight(S(400));r->addWidget(importPreview_,1);
        // Step through the folder of the current image.
        auto*nav=new QHBoxLayout;r->addLayout(nav);folderPrev_=btn("◀  Previous");folderNext_=btn("Next  ▶");folderPos_=new QLabel("No folder");folderPos_->setAlignment(Qt::AlignCenter);
        folderPrev_->setToolTip("Previous image in this folder");folderNext_->setToolTip("Next image in this folder");
        nav->addStretch();nav->addWidget(folderPrev_);nav->addWidget(folderPos_,1);nav->addWidget(folderNext_);nav->addStretch();
        connect(folderPrev_,&QPushButton::clicked,this,[this]{stepFolder(-1);});connect(folderNext_,&QPushButton::clicked,this,[this]{stepFolder(+1);});
        updateFolderNav();
        auto*controls=new QHBoxLayout;r->addLayout(controls);auto*b=btn("📁  Browse Image",true);auto*clear=btn("Clear");controls->addStretch();controls->addWidget(b);controls->addWidget(clear);controls->addStretch();connect(b,&QPushButton::clicked,this,[this]{auto path=QFileDialog::getOpenFileName(this,"Import Image",QString(),"Images (*.png *.jpg *.jpeg *.bmp *.tif *.tiff *.webp *.pgm *.ppm);;All Files (*)");if(!path.isEmpty())loadImage(path);});
        connect(clear,&QPushButton::clicked,this,[this]{imageSources_[importSource_].raw.release();imageSources_[importSource_].working.release();imageSources_[importSource_].path.clear();imagePath_.clear();runFiles_.clear();flowStates_.clear();flowOverlays_.clear();flowValues_.clear();flowGeometry_.clear();windows_[active_].fixture.infoValid=false;source_.release();original_.release();fileMeta_->setText("No image selected");importPreview_->setPixmap(QPixmap());importPreview_->setText("Choose an image");folderFiles_.clear();folderIndex_=-1;updateFolderNav();});}
    QString flowName(const FlowNode& n)const{return n.type=="Inspection"&&n.window>=0&&n.window<windows_.size()?windows_[n.window].name:n.name;}
    int selectedFlowConnection() const {
        for(auto* item:flowScene_->selectedItems())
            if(auto* connection=dynamic_cast<FlowConnectionItem*>(item))return connection->row;
        return -1;
    }

    void applyFlowEdit(FlowEdit& change,bool restore){
        const int previousSelection=flowSelected_;
        if(restore){
            if(change.nodeIndex>=0){
                const int window=change.node.window;
                if(window>=0){
                    windows_.insert(window,change.inspection);
                    for(auto& node:flow_.nodes)
                        if(node.window>=window)++node.window;
                }
                flow_.nodes.insert(change.nodeIndex,change.node);
                flowSelected_=change.node.id;
            }
            for(const auto& entry:change.edges)
                flow_.edges.insert(entry.index,entry.edge);
        }else{
            for(int i=change.edges.size()-1;i>=0;--i)
                flow_.edges.removeAt(change.edges[i].index);
            if(change.nodeIndex>=0){
                // Capture the current settings in case the restored block was edited.
                change.node=flow_.nodes[change.nodeIndex];
                flow_.nodes.removeAt(change.nodeIndex);
                const int window=change.node.window;
                if(window>=0){
                    change.inspection=windows_[window];
                    windows_.removeAt(window);
                    if(active_>window)--active_;
                    active_=qBound(0,active_,windows_.size()-1);
                    for(auto& node:flow_.nodes)
                        if(node.window>window)--node.window;
                }
                if(previousSelection==change.node.id)flowSelected_=0;
            }
        }
        flowStates_.clear();flowValues_.clear();flowGeometry_.clear();flowOverlays_.clear();
        refreshWindows();
        if(restore&&change.nodeIndex<0)
            flowLinks_->setCurrentRow(change.edges.front().index);
    }

    void recordFlowEdit(FlowEdit* change,const QString& text,bool addition=false){
        change->setText(text);
        change->addition=addition;
        change->alreadyApplied=addition;
        change->apply=[this](FlowEdit& edit,bool restore){applyFlowEdit(edit,restore);};
        flowHistory_.push(change);
    }

    bool addFlowConnection(int from,int to,const QString& port){
        if(!flow_.connectNodes(from,to,port))return false;
        auto* change=new FlowEdit;
        change->edges.append(FlowEdit::IndexedEdge{flow_.edges.size()-1,flow_.edges.last()});
        recordFlowEdit(change,"Add connection",true);
        refreshWindows();
        flowLinks_->setCurrentRow(flow_.edges.size()-1);
        return true;
    }

    void removeFlowConnection(int row){
        if(row<0||row>=flow_.edges.size())return;
        auto* change=new FlowEdit;
        change->edges.append(FlowEdit::IndexedEdge{row,flow_.edges[row]});
        recordFlowEdit(change,"Delete connection");
    }

    void removeFlowBlock(int id){
        for(int index=0;index<flow_.nodes.size();++index){
            const auto& block=flow_.nodes[index];
            if(block.id!=id)continue;
            if(block.type=="Start"||block.type=="Result")return;
            if(block.window>=0&&(block.window>=windows_.size()||windows_.size()<=1))return;
            auto* change=new FlowEdit;
            change->nodeIndex=index;
            for(int row=0;row<flow_.edges.size();++row){
                const auto& edge=flow_.edges[row];
                if(edge.from==id||edge.to==id)
                    change->edges.append(FlowEdit::IndexedEdge{row,edge});
            }
            recordFlowEdit(change,"Delete block");
            return;
        }
    }

    void deleteFlowCanvasSelection(){
        const auto selection=flowScene_->selectedItems();
        if(selection.size()!=1)return;
        auto* item=selection.front();
        if(auto* connection=dynamic_cast<FlowConnectionItem*>(item)){
            removeFlowConnection(connection->row);
        }else if(auto* block=dynamic_cast<FlowItem*>(item)){
            removeFlowBlock(block->id);
        }
    }

    void drawFlowEdges(){
        const int selected=flowLinks_->currentRow();
        const QSignalBlocker guard(flowScene_);
        for(auto* item:flowArrows_)delete item;
        flowArrows_.clear();
        for(int row=0;row<flow_.edges.size();++row){
            const auto& e=flow_.edges[row];
            if(!flowItems_.contains(e.from)||!flowItems_.contains(e.to))continue;
            const auto a=flowItems_[e.from]->pos()+QPointF(e.port=="OK"?45:e.port=="NG"?135:90,62);
            const auto b=flowItems_[e.to]->pos()+QPointF(90,0);
            const double mid=(a.y()+b.y())/2;
            QPainterPath path(a);
            path.cubicTo(QPointF(a.x(),mid),QPointF(b.x(),mid),b);
            QPolygonF arrow;
            arrow<<b<<b+QPointF(-5,-10)<<b+QPointF(5,-10);
            auto* item=new FlowConnectionItem(row,path,arrow);
            flowScene_->addItem(item);
            flowArrows_<<item;
            item->setSelected(row==selected);
            if(e.port!="Always"){
                auto* label=new QGraphicsSimpleTextItem(e.port,item);
                label->setPos(path.pointAtPercent(.5));
                label->setAcceptedMouseButtons(Qt::NoButton);
            }
        }
    }
    void selectFlow(int id){flowSelected_=id;auto*n=flow_.node(id);if(!n)return;bool inspect=n->type=="Inspection"&&n->window>=0&&n->window<windows_.size();if(inspect){active_=n->window;}QSignalBlocker a(windowName_),b(windowDesc_),c(windowEnabled_);windowName_->setText(flowName(*n));windowDesc_->setPlainText(inspect?windows_[active_].description:QString());windowDesc_->setEnabled(inspect);windowEnabled_->setEnabled(inspect);windowEnabled_->setChecked(inspect?windows_[active_].enabled:true);flowInfo_->setText(n->type+" | "+n->logic+(inspect?QString(" | %1 detections").arg(windows_[active_].detections.size()):QString()));}
    void editFlowSettings(){auto*n=flow_.node(flowSelected_);if(!n)return;if(n->type=="Inspection"){active_=n->window;activeROI_=0;navigate(1);return;}QDialog d(this);d.setWindowTitle("Block configuration");QFormLayout form(&d);QComboBox logic;logic.addItems({"AND","OR","NOT","XOR","N of M"});logic.setCurrentText(n->logic);QSpinBox threshold;threshold.setRange(1,10000);threshold.setValue(n->threshold);QComboBox f1,f2;for(auto*c:{&f1,&f2}){c->addItem("Incoming block status",0);for(const auto&w:windows_)for(const auto&f:w.detections)if(!isCalibration(f))c->addItem(w.name+" / "+f.name+QString(" #%1").arg(f.instanceId),f.instanceId);}f1.setCurrentIndex(qMax(0,f1.findData(n->feature)));f2.setCurrentIndex(qMax(0,f2.findData(n->featureB)));for(auto*c:{&f1,&f2})for(const auto&other:flow_.nodes)if(other.id!=n->id&&(other.type=="Calculation"||other.type=="Data Transfer"||other.type=="Relationship"||other.type=="Comparison"))c->addItem(other.name+" / output",-other.id);f1.setCurrentIndex(qMax(0,f1.findData(n->feature)));f2.setCurrentIndex(qMax(0,f2.findData(n->featureB)));QComboBox op;op.addItems({"Add","Subtract","Multiply","Divide","Minimum","Maximum","Absolute difference"});op.setCurrentText(n->operation);QDoubleSpinBox constant;constant.setRange(-1e12,1e12);constant.setDecimals(6);constant.setValue(n->constant);QComboBox relation;for(const auto&e:vision_rel::catalog())relation.addItem(QString::fromStdString(e.label),QString::fromStdString(e.id));relation.setCurrentIndex(qMax(0,relation.findData(n->relation)));QDoubleSpinBox low,high;for(auto*c:{&low,&high}){c->setRange(-1e12,1e12);c->setDecimals(5);}low.setValue(n->low);high.setValue(n->high);QLabel incoming;incoming.setWordWrap(true);QStringList names;for(const auto&e:flow_.edges)if(e.to==n->id){auto*parent=flow_.node(e.from);if(parent)names<<flowName(*parent)+" ["+e.port+"]";}incoming.setText(names.isEmpty()?"No incoming blocks":names.join("\n"));if(n->type=="Logic"||n->type=="Result"){form.addRow("Input blocks",&incoming);form.addRow("Logic",&logic);form.addRow("Required passes",&threshold);}if(n->type=="Calculation"||n->type=="Data Transfer"||n->type=="Comparison"){form.addRow("Input A",&f1);if(n->type=="Calculation"){form.addRow("Input B (0 = constant)",&f2);form.addRow("Operation",&op);form.addRow("Constant B",&constant);}if(n->type=="Comparison"){form.addRow("Minimum",&low);form.addRow("Maximum",&high);}}if(n->type=="Switch"||n->type=="Relationship"){form.addRow("Feature A",&f1);if(n->type=="Relationship"){form.addRow("Feature B",&f2);form.addRow("Relationship",&relation);}form.addRow("Minimum",&low);form.addRow("Maximum",&high);}QDialogButtonBox buttons(QDialogButtonBox::Ok|QDialogButtonBox::Cancel);form.addRow(&buttons);connect(&buttons,&QDialogButtonBox::accepted,&d,&QDialog::accept);connect(&buttons,&QDialogButtonBox::rejected,&d,&QDialog::reject);if(d.exec()==QDialog::Accepted){n->operation=op.currentText();n->constant=constant.value();n->logic=logic.currentText();n->threshold=threshold.value();n->feature=f1.currentData().toInt();n->featureB=f2.currentData().toInt();n->relation=relation.currentData().toString();n->low=low.value();n->high=high.value();refreshWindows();}}
    void addFlowBlock(const QString& type,QPointF pos=QPointF(-1,-1)){
        int window=-1;
        if(type=="Inspection"){
            window=windows_.size();
            windows_.push_back({QString("Block %1").arg(window+1),"",true,{},{}});
            windows_.last().imageSourceId=imageSources_.size();
            imageSources_.push_back({QString("Block %1 image").arg(window+1),QString(),0,cv::Mat()});
        }
        flowSelected_=flow_.add(type,type+QString(" %1").arg(flow_.next-1),window);
        if(pos!=QPointF(-1,-1))flow_.nodes.last().pos=pos;
        auto* change=new FlowEdit;
        change->nodeIndex=flow_.nodes.size()-1;
        recordFlowEdit(change,"Add block",true);
        refreshWindows();
    }
    // Operator help is independent of the graph: opening it never adds a node.
    // Context-sensitive operator help; no recipe or execution state is changed.
    void showPageHelp(int index){
        QString title,html;
        switch(index){
        case 0:
            title=QString::fromUtf8("Login");
            html=QString::fromUtf8(R"PAGEHELP(<h1>Login</h1><h3>Purpose</h3><div>Identify the operator and begin configuring a vision inspection recipe. A recipe is the collection of images, inspection settings and decision rules for one part type.</div><h3>Steps</h3><div><ol><li>Enter your name in Operator / User Name.</li><li>Click Login or Next to open Flowchart Design.</li><li>To reuse an existing recipe, choose Load Project on the next page.</li></ol></div><h3>Before continuing</h3><div>Enter a non-empty operator name. This screen does not require a password; it is not an authentication or access-control system.</div>)PAGEHELP");
            break;
        case 2:
            title=QString::fromUtf8("Flowchart Design");
            html=QString::fromUtf8(R"PAGEHELP(<h1>Flowchart Design</h1><h3>Purpose</h3><div>Create the inspection sequence and decide how individual checks contribute to the final OK/NG result. You do not need to import an image on this page.</div><h3>Steps</h3><div><ol><li>Enter a Project Name, or use Load Project to reopen a saved JSON recipe.</li><li>Start with Block 1. Select it and rename it in Block properties, e.g. Top view diameter.</li><li>Double-click the Inspection block or press Configure selected block. Import its image and complete its configuration, then return here.</li><li>Add further Inspection blocks for other views or checks. The small i buttons beside toolbox entries explain each block.</li><li>Connect blocks by dragging the bottom output port to the destination, or select source, port and destination below the canvas and click Connect. Use Always for ordinary connections.</li><li>Double-click Final Result and choose AND if all required checks must pass.</li><li>Click Validate flowchart, then Run / Review Flowchart.</li></ol></div><h3>Example</h3><div>Start → Top view inspection and Side view inspection → Final Result (AND). Each inspection uses its own image. For conditional checks use Switch with its OK and NG ports.</div><h3>Important</h3><div>Every required block must be connected. Avoid loops, unintended bypasses and disconnected blocks. A direct Always connection does not stop the next block when the previous block is NG. Reset connections (parallel) can discard custom control blocks and connections; save first.</div><h3>Before continuing</h3><div>Check all mandatory inspections have images, configured features and a path to Final Result. Validation alone does not prove defect detection is correct.</div>)PAGEHELP");
            break;
        case 1:
            title=QString::fromUtf8("Import Image");
            html=QString::fromUtf8(R"PAGEHELP(<h1>Import Image</h1><h3>Purpose</h3><div>Choose the teaching image for the current Inspection block only. Other blocks keep their own images and settings.</div><h3>Steps</h3><div><ol><li>Check the Editing block name in the progress header.</li><li>Click Browse Image and select a clear representative image, preferably a known good part.</li><li>After opening an image, use Previous or Next to step through other images in the same folder.</li><li>Select Full Image unless you deliberately want only Left Half or Right Half.</li><li>Check the preview and image dimensions, then click Next to open ROI Selection.</li></ol></div><h3>Example</h3><div>For a bolt, import its top-view image in the head inspection block and its side-view image in the thread inspection block.</div><h3>Important</h3><div>Changing crop or resolution changes working coordinates; recheck existing ROIs, fixtures and taught features. Keep the source files available when reopening a recipe. For multi-view folder runs use identical filenames for images of the same physical part, in separate view folders.</div><h3>Before continuing</h3><div>Confirm the correct block, image, view and crop. Use a sharp image with stable lighting.</div>)PAGEHELP");
            break;
        case 3:
            title=QString::fromUtf8("ROI Selection");
            html=QString::fromUtf8(R"PAGEHELP(<h1>ROI Selection</h1><h3>Purpose</h3><div>ROI means Region of Interest: the area the inspection tool is allowed to search. A well-placed ROI reduces false detections and processing time.</div><h3>Steps</h3><div><ol><li>Click a ROI tool: Rectangle for general areas, Rotated Rectangle for slanted features, Circle for round regions, or Ring for annular regions.</li><li>Drag the ROI onto the feature. Drag square handles to resize; use the red rotation handle on a rotated rectangle or the inner-radius handle on a ring.</li><li>Select an ROI from the image or Selected ROIs list. For a ring, adjust Ring inner radius if needed.</li><li>Add more ROIs for other features. Delete only the selected unwanted ROI.</li><li>Optionally add Fixture ROI around the whole part and press Teach Fixture. In Detection enable ROI Alignment only for features that should follow that fixture.</li><li><b>Part moves or turns between images?</b> Use the <b>Fixture (part alignment)</b> box on the right. For more about the fixture, click the <b>&#9432; Setup guide</b> button next to <i>Fixture (part alignment)</i>: it walks through every step with pictures.</li><li>Click Next to proceed to Preprocessing.</li></ol></div><h3>Example</h3><div>For outer and inner burr or cut detection on a washer, use a rectangle ROI enclosing the entire part, including sufficient background and space for protrusions. Select Fitted annulus later in Scratch Detection.</div><h3>Important</h3><div>Do not tightly crop a defect or boundary. A ring ROI can exclude material that you intend to inspect. Retest fixtures on shifted parts. Do not delete an ROI that is still used by a detection without reassigning that detection.</div><h3>Before continuing</h3><div>Verify that at least one ROI covers the complete required inspection area.</div><h3>Fixture</h3><div>For more about the fixture, click the <b>&#9432; Setup guide</b> button next to <i>Fixture (part alignment)</i> on this page.</div>)PAGEHELP");
            break;
        case 4:
            title=QString::fromUtf8("Preprocessing");
            html=QString::fromUtf8(R"PAGEHELP(<h1>Preprocessing</h1><h3>Purpose</h3><div>Improve image quality or separate the part from its background before detection. This is optional: a clear original image often needs no preprocessing.</div><h3>Steps</h3><div><ol><li>Select the ROI to preview. Compare ROI Original and ROI Processed Output.</li><li>Choose a category and operation, then click Add to Pipeline.</li><li>Select the added operation and adjust its parameters. Auto preview or Apply Now shows its effect.</li><li>Use the up/down buttons to change processing order and Remove to delete unnecessary operations.</li><li>Check other relevant ROIs before clicking Next. Save Pipeline opens project saving if you want to save your work.</li></ol></div><h3>Examples</h3><div>Threshold: separate a bright or dark part from its background. Gaussian/Median: reduce noise. Black Hat/Top Hat: enhance dark/bright small defects. Morphological Open/Close: remove small noise or close gaps, but may also erase real defects.</div><h3>Important</h3><div>The selected ROI is used for preview; the pipeline is stored for the whole Inspection block and reused on its ROIs. Avoid unnecessary filtering, and avoid geometry-changing operations (crop, rotate, mirror, affine or perspective) when using geometry relationships or shape measurements unless their coordinate handling is verified.</div><h3>Before continuing</h3><div>Confirm that the real edges and defects are still visible and the processing status shows no error.</div>)PAGEHELP");
            break;
        case 5:
            title=QString::fromUtf8("Detection and Relationships");
            html=QString::fromUtf8(R"PAGEHELP(<h1>Detection and Relationships</h1><h3>Purpose</h3><div>Choose which features to inspect, tune their detection parameters and define how measurements are judged. This page has Detection Features and Relationship Matrix tabs.</div><h3>Detection Features</h3><div><ol><li>Choose the correct ROI. Search or select a detection tool and click Add Selected Feature.</li><li>Select the added feature, keep its checkbox enabled, and adjust its parameters while observing the overlay and result.</li><li>Tick Available Info / Measurements to display useful values. Displaying a measurement alone does not establish a tolerance.</li><li>For Scratch Detection choose Scratch, Cut / missing material, Extra material, Cut + extra material or All defects. For a washer use Fitted annulus, correct part polarity, boundary tolerance and minimum defect areas. A retained defect at or above the applicable area threshold causes NG in the simplified detector.</li><li>For circle or line checks adjust the search/edge settings for the correct boundary. Confirm whether the output is radius, diameter, pixels or calibrated units before setting limits.</li><li>Add all required features; use the arrow buttons to reorder and Delete only to remove an unwanted feature.</li></ol></div><h3>Relationship Matrix</h3><div><ol><li>Select two compatible detected features using Feature A/B and Add Pair, or select features in Detection and use Create relationships from selected features.</li><li>Choose the desired relationship measurement and enable it. Configure appropriate minimum and maximum limits where applicable.</li><li>Use contour ranks when selecting particular retained contours. Use Derived relationship for arithmetic between earlier enabled measurements.</li><li>Use Test all relationships to review the results.</li></ol></div><h3>Example</h3><div>Fit OD and ID circles on a washer, check their centre offset in the Relationship Matrix, then add Scratch Detection for surface or silhouette defects. Test a good washer and washers with each known defect.</div><h3>Important</h3><div>Red overlays and individual feature verdicts are not the entire recipe result. Do not assume a failed fit means a good part. Check the correct ROI, polarity, actual overlay and feature output. Use a common coordinate frame for geometry. For deep learning, OCR and code tools, configure their specific model or teaching settings and verify on representative samples.</div><h3>Before continuing</h3><div>Test good and bad samples, enable the mandatory features and relationships, and verify units and limits. Click Done / Return to Flowchart to configure another block.</div>)PAGEHELP");
            break;
        case 6:
            title=QString::fromUtf8("Run Mode");
            html=QString::fromUtf8(R"PAGEHELP(<h1>Run Mode</h1><h3>Purpose</h3><div>Execute the configured inspections and review the result for each image and the complete flowchart.</div><h3>Steps</h3><div><ol><li>Choose the complete flowchart in Execution to obtain the overall recipe decision. Select one Inspection block only when troubleshooting it independently.</li><li>Click Run Image to inspect the currently imported image or images.</li><li>For a multi-view batch, prepare one folder per view and use identical filenames for the same physical part. Click Run Folder and confirm matching filenames refer to the same part.</li><li>Use Previous Image / Next Image to review folder samples. Select a block overlay from the review dropdown to inspect its image and markings.</li><li>Use Step Run to execute the graph one block at a time, then Next block, Continue all or Stop. Reset Trace clears displayed results, not recipe settings.</li><li>Review the table columns Image, Feature / Relationship, Output, Result and Block. Check the FINAL INSPECTION row for the complete decision.</li><li>Click Finish / Save Project to save a JSON recipe. Reopen it using Load Project and verify that settings and image paths are restored.</li></ol></div><h3>Result meanings</h3><div>OK = passed; NG = failed; SKIPPED = block not executed (for example an inactive Switch branch); ERROR = operation could not complete. A stopped or incomplete flowchart must not be treated as a valid pass.</div><h3>Example</h3><div>Run a known good washer, one with an OD protrusion and one with an ID cut. Verify the expected final verdict and correct defect overlay on each.</div><h3>Important</h3><div>Folder runs may keep the interface busy. Missing view images or execution errors must not be accepted as a valid part. A successful single-block test does not establish overall OK. Keep the original teaching images and verify any taught models after reopening.</div><h3>Before production</h3><div>Validate the full recipe on representative OK and NG parts, including borderline cases. Save an approved revision only after the inspection results are confirmed.</div>)PAGEHELP");
            break;
        default:return;
        }
        // Screenshots of the page (resources/page_help.qrc), shown in a
        // "What it looks like" section ahead of the example.
        struct Shot{const char* file;const char* caption;};
        QVector<Shot> shots;QString shotsBefore="<h3>Example";
        switch(index){
        case 1:shots={{"import_browse.png","Before an image is chosen: <b>Browse Image</b> to choose an image; Previous / Next step through the other images in its folder."},
                      {"import_crop.png","An image loaded from a folder (29 / 30). <b>Image crop before inspection</b> = Left Half keeps only the left camera view for this block."}};break;
        case 3:shots={{"roi_tools.png","ROI tools on the left, the image in the middle, the selected ROIs and the fixture settings on the right."},
                      {"roi_fixture.png","A taught fixture: the magenta FIXTURE box round the marking, the dashed orange search area, and on the right "
                                         "<b>What Teach will learn</b> (Part / Outline / Edges), <b>Method</b> = Auto, <b>Teach Fixture</b>, <b>Test on folder…</b> "
                                         "and the self-test report under the buttons."}};break;
        case 4:shots={{"preprocessing_add.png","Pick an operation (here Threshold &rarr; Manual Threshold) and click <b>+ Add to Pipeline</b>. Original ROI on the left, processed output on the right."},
                      {"preprocessing_output.png","With Manual Threshold in the pipeline: its parameters below the list and the black/white result on the right."}};break;
        case 5:shots={{"detection_add.png","Pick a feature in the list, click <b>+ Add Selected Feature</b>, then set its parameters. Measurements to show in Run Mode are ticked on the right."},
                      {"detection_multiple.png","Several features on one ROI (Circle Existence and Contour Existence), each with its own parameters and measurements."},
                      {"detection_relationship.png","Relationship Matrix: choose Feature A and Feature B, <b>+ Add Pair</b>, then tick the relationships to measure (here the centre offset)."}};break;
        case 6:shots={{"run_result.png","Run Mode after <b>Run Image</b>: the overlay on the left; every feature, relationship and the FINAL INSPECTION row in the table."}};
               shotsBefore="<h3>Result meanings";break;
        default:break;
        }
        QSize size(S(860),S(720));
        if(const QScreen* screen=QGuiApplication::primaryScreen())size=size.boundedTo(screen->availableGeometry().size()-QSize(40,80));
        QDialog dialog(this);
        dialog.setWindowTitle(title+" - Page instructions");
        auto* layout=new QVBoxLayout(&dialog);
        auto* browser=new HelpBrowser(&dialog);
        browser->setOpenLinks(false);browser->setOpenExternalLinks(false);
        browser->document()->setDefaultStyleSheet("h1 { color:#132a47; font-size:22px; } h3 { color:#0868dc; margin-top:16px; } li { margin-bottom:6px; } .cap { color:#4a5a6a; }");
        if(!shots.isEmpty()){
            // Scaled smoothly here: QTextBrowser's own scaling of a 1850 px
            // screenshot is blocky.
            const int width=std::max(S(320),size.width()-S(90));
            QString block="<h3>What it looks like</h3><p class=\"cap\">Click a picture to enlarge it.</p>";int shotIndex=-1;
            for(const Shot& s:shots){++shotIndex;
                const QString url=browser->addShot(s.file,width);
                if(url.isEmpty())continue;
                block+="<p><a href=\"help-image:"+QString::number(shotIndex)+"\"><img src=\""+url+"\"></a><br><span class=\"cap\">"+QString::fromUtf8(s.caption)+"</span></p>";
            }
            const int at=html.indexOf(shotsBefore);
            if(at>=0)html.insert(at,block);else html+=block;
        }
        browser->setHtml(html);layout->addWidget(browser,1);
        connect(browser,&QTextBrowser::anchorClicked,&dialog,[&dialog,&shots,title](const QUrl& link){
            if(link.scheme()!="help-image")return;
            bool ok=false;
            const int index=link.path().toInt(&ok);
            if(!ok||index<0||index>=shots.size())return;
            const QPixmap full(":/page_help/"+QString::fromUtf8(shots[index].file));
            if(full.isNull())return;

            QDialog viewer(&dialog);
            viewer.setWindowTitle(title+" - picture");
            auto* viewerLayout=new QVBoxLayout(&viewer);
            class ScreenshotView final : public QWidget {
            public:
                ScreenshotView(const QPixmap& image,QWidget* parent)
                    : QWidget(parent),image_(image) {}

            protected:
                void paintEvent(QPaintEvent*) override {
                    const QSize imageSize=image_.size().scaled(size(),Qt::KeepAspectRatio);
                    QRect target(QPoint(0,0),imageSize);
                    target.moveCenter(rect().center());
                    QPainter painter(this);
                    painter.setRenderHint(QPainter::SmoothPixmapTransform);
                    painter.drawPixmap(target,image_);
                }

            private:
                QPixmap image_;
            };
            viewerLayout->addWidget(new ScreenshotView(full,&viewer),1);
            viewer.showMaximized();
            viewer.exec();
        });
        auto* buttons=new QDialogButtonBox(QDialogButtonBox::Close,&dialog);
        connect(buttons,&QDialogButtonBox::rejected,&dialog,&QDialog::reject);
        layout->addWidget(buttons);
        dialog.resize(size);dialog.exec();
    }
    // Fixture guide (ROI Selection page, "i" beside "Fixture (part alignment)").
    // Read-only help: nothing in the fixture or the recipe is changed.
    void showOcrHelp(){
        const QString html=QString::fromUtf8(R"OCRHELP(
<h1>OCR Tool</h1>
<div>Reads one row of text on the part and checks it against what the part should say.</div>

<h3>Quick setup (pretrained reader, no teaching)</h3>
<ol>
<li>Drag the box on the image round <b>ONE row</b> of text, close to the characters. Turn it with the red handle so the handle points at the <b>top</b> of the text.</li>
<li><b>How to find the text</b>: <i>Bypass</i> when the part always sits in the same place (or a fixture moves the box with it) - about 11 ms.
<i>Detect text in the whole ROI</i> when the part moves - about 1.5-2 s.</li>
<li><b>How to read</b>: leave <i>Pretrained line reader</i>.</li>
<li><b>What the marking should say</b>: type the expected text in <b>Expected strings</b>, one per line. Any line may match.</li>
<li><b>Judge</b>: <i>Reading matches a reference string</i> for a simple pass/fail on the text.</li>
<li>Run several good parts and one wrong / missing marking in Run Mode.</li>
</ol>

<h3>Strict checking (taught characters)</h3>
<div>For stamped or laser-marked parts where a single damaged character must fail the part.</div>
<ol>
<li>Tick <b>Train model</b>. The Teach tab appears and walks through 4 steps:
<b>Cut</b> (type what the part says, cut it into characters) &rarr; <b>Check</b> (correct any wrong character, confirm look-alikes)
&rarr; <b>Store</b> &rarr; <b>Library</b>.</li>
<li>Repeat Cut &rarr; Check &rarr; Store for several <b>placements</b>: take the part out, put it back, teach again. The pass/fail limits are set by themselves after each Store, once the minimum number of placements in Settings &rarr; Judge (30 by default) is reached.</li>
<li>Set <b>How to read</b> to <i>Character by character</i> or <i>Hybrid</i> (both readers; any disagreement fails), and <b>Judge</b> to <i>Verify string</i>.</li>
<li>Until the limits are set the tool reports EVALUATION, not PASS.</li>
</ol>

<h3>Reading the panel</h3>
<ul>
<li>Sections open by default are the ones every part needs. <b>Advanced</b> holds the detector, size guards, polar unwrap and display options - most parts never need them.</li>
<li>A folded section shows its current values in grey, so nothing is hidden.</li>
<li>Every section has an <b>&#9432;</b> with the full explanation.</li>
<li>In Teach, the coloured bar under the steps always says what to do next, or what is in the way.</li>
</ul>

<h3>Common mistakes</h3>
<ul>
<li><b>Box much taller than the row</b>: the reader picks up finer texture and reads the wrong size or nothing. Keep the box tight.</li>
<li><b>Bypass on a moving part</b>: the fixed box misses the text on the next part. Add a fixture, or use Detect mode.</li>
<li><b>Text round a circle</b> (e.g. a bolt head): switch on Advanced &rarr; <b>Polar unwrap</b>. Draw the box round the
<b>whole circle</b> and point the red handle at the top of the letters. Set the inner / outer radius to the ring that holds the letters,
Direction = Clockwise when the letters' tops face outward (Anticlockwise when they face the centre), and Arc span to just that word
(e.g. 170). The strip the reader sees is the ring straightened out - check it in Teach &rarr; Cut. Add a fixture so the box turns with the part.</li>
<li><b>Characters too small</b>: below Minimum character height (Advanced &rarr; Row and size guards) the tool says TEXT_TOO_SMALL rather than guessing.</li>
</ul>
)OCRHELP");
        QDialog dlg(this);dlg.setWindowTitle("OCR Tool - how to use");
        auto*v=new QVBoxLayout(&dlg);auto*b=new QTextBrowser;b->setHtml(html);b->setOpenExternalLinks(false);v->addWidget(b);
        auto*close=btn("Close",true);connect(close,&QPushButton::clicked,&dlg,&QDialog::accept);v->addWidget(close,0,Qt::AlignRight);
        if(const QScreen*scr=QGuiApplication::primaryScreen()){const QRect a=scr->availableGeometry();dlg.resize(qMin(S(720),int(a.width()*0.9)),int(a.height()*0.85));}
        dlg.exec();
    }
    void showFixtureHelp(){
        QString html=QString::fromUtf8(R"FIXHELP(
<h1>Fixture setup guide</h1>
<div>The fixture finds the part in every image and moves the inspection ROIs with it, so the boxes stay on the part
when it shifts or turns. Follow the steps in order: each one takes a minute, and step 6 tells you whether the fixture
will work in production before you rely on it.</div>

<h3>Step 1 - Load a good teaching image</h3>
@@S1@@
<ol>
<li>On <b>Import Image</b>, load a picture of a <b>good, typical part</b> - in its normal position, with normal lighting.</li>
<li>Set <b>Image crop before inspection</b> (Full / Left Half / Right Half) now. The fixture is taught and tested on the cropped image,
and Run Mode and Test on folder use the same crop, so changing it later means teaching again.</li>
</ol>

<h3>Step 2 - Draw the fixture box</h3>
@@S2@@
<ol>
<li>On <b>ROI Selection</b>, click <b>+ Fixture ROI (whole part)</b>. A magenta box labelled <b>FIXTURE</b> appears.</li>
<li>Drag it over the part and pull the corner squares to resize it. Put inside the box what <b>moves and turns with the part</b>:
<ul>
<li>usually the <b>whole part</b>;</li>
<li>for a round part (bolt head, washer) whose angle you need, a box <b>tight round the marking</b> (letters, logo, notch) works better
than the plain round outline, which looks the same at every angle;</li>
<li>keep out things that do <b>not</b> move with the part: holder edges, conveyor marks, a second part.</li>
</ul></li>
<li>The dashed orange box is the <b>search area</b> - where Run Mode will look for the part (see Search margin).</li>
</ol>

<h3>Step 3 - Read the live preview ("What Teach will learn")</h3>
@@S3@@
<div>The card above the settings redraws while you drag the box or change a setting. It shows exactly what Teach will learn.</div>
<table border="1" cellspacing="0" cellpadding="5">
<tr><th>View</th><th>What you see</th><th>Good sign</th><th>What to change if it is poor</th></tr>
<tr><td><b>Part</b></td><td>The box with cyan rings: the distinctive points AKAZE (the fastest method) will match.</td>
<td>40 or more points spread over the part.</td><td>Fewer than 8 (red): move the box onto detail (marking, holes, edges), or rely on the other methods.</td></tr>
<tr><td><b>Outline</b></td><td>What CONTOUR sees after Threshold: the part in blue, its outline in green (other pieces orange), the centre as a cross.</td>
<td>One clean green outline round the part, not touching the box edge.</td>
<td>"picks the BACKGROUND": use the Threshold value the hint gives. "fills the box" / "runs into the box edge": make the box bigger. "broken into pieces": raise Morph kernel.</td></tr>
<tr><td><b>Edges</b></td><td>Edge strength (bright = strong). What GRADIENT matches and what every result is checked against.</td>
<td>Clear bright edges on the part.</td><td>Very dark (under 2%): the box holds little detail - move it onto the part's features.</td></tr>
</table>
<ul>
<li>The coloured chips under the picture sum it up: <b style="color:#0a7d3b">&#10003; good</b>, <b style="color:#b06a00">! caution</b>,
<b style="color:#c02020">&#10005; problem</b>. The line below says what to do.</li>
<li>Click <b>&#10530;</b> to see all three views large, side by side.@@S3B@@</li>
<li>Changing <b>Threshold</b> or <b>Morph kernel</b> switches the card to the Outline view, so you see the effect at once.</li>
</ul>

<h3>Step 4 - Set the settings</h3>
@@S4@@
<table border="1" cellspacing="0" cellpadding="5">
<tr><th>Setting</th><th>What it does</th><th>How to set it</th></tr>
<tr><td><b>Enabled in Run Mode</b></td><td>Switches the fixture on or off for this inspection window.</td><td>Leave ticked.</td></tr>
<tr><td><b>Method</b></td><td>Auto tries the methods Teach's self test found reliable, fastest first, and checks every answer. "X only" uses one method.</td>
<td><b>Auto (recommended)</b>. Choose one method only with a reason, e.g. Test on folder shows Auto using a slow method you can do without.</td></tr>
<tr><td><b>Min match score</b></td><td>Below this score the fixture reports "not found" (0-100).</td>
<td>Start with the default; set it from <b>Test on folder</b> in step 6 (it suggests a value).</td></tr>
<tr><td><b>Angle range (&plusmn;&deg;)</b></td><td>How far the part may turn. 180 = any rotation.</td>
<td><b>As small as the real process allows.</b> A part that only slides: about 5-10. Smaller is faster and prevents wrong angles.</td></tr>
<tr><td><b>Threshold</b></td><td>The black/white cut CONTOUR uses. 0 = automatic, -N = part darker than background, +N = part brighter.</td>
<td>Leave 0 unless the Outline view is wrong; then use the value its hint suggests.</td></tr>
<tr><td><b>Search margin %</b></td><td>How far round the box to look (% of the box on each side). 300 = whole image.</td>
<td>Just more than the part really moves. Larger is slower and gives more chance of a wrong match.</td></tr>
<tr><td><b>Morph kernel</b></td><td>Closes small gaps in CONTOUR's outline (1, 3, 5 or 7).</td><td>3. Raise it when the outline is broken into pieces.</td></tr>
<tr><td><b>Symmetric part</b></td><td>CONTOUR gives the <b>position only</b>; the angle stays 0&deg;, so ROIs follow the part but never turn.</td>
<td>Only when the part looks the same when turned (plain washer, ring, disc) <b>and</b> the inspection does not need its angle.
For a pure position-only fixture also set Method = CONTOUR only. Never for parts with text, notches or slots you inspect.</td></tr>
</table>

<h3>Step 5 - Teach</h3>
@@S5@@
<ol>
<li>Click <b>Teach Fixture</b>. It takes a few seconds: besides learning the part, Teach runs a <b>self test</b> - the teach image is
turned to 8 known angles (and shifted, with noise and a brightness change), and each method tries to find the part. Because the right
answer is known, a method that gives a <b>wrong angle</b> is caught.</li>
<li>Read the report under the buttons:
<ul>
<li><b>Taught. Fixture taught: AKAZE 97%, 87 keypoints (suggested Min score 58)</b> - the part was learned and found again.</li>
<li><b>SELF TEST: works at all tested angles</b> - good. It names the order Auto will try the methods in.</li>
<li>One line per method, e.g. <i>AKAZE 8/8 right (12 ms) | CONTOUR 0/2 right, 2 WRONG angle</i>. A method with WRONG answers is put last.</li>
<li><b>No method was right at every angle</b>: Auto still tries them and checks each answer, but narrow the Angle range, or draw the box round more distinctive detail, and confirm with step 6.</li>
<li><b>No method found the part</b>: the box holds too little detail or the outline is unusable - go back to steps 2-3. For a part that looks the same at every angle, tick Symmetric part.</li>
</ul></li>
</ol>

<h3>Step 6 - Test on folder (do not skip)</h3>
@@S6@@
<div>The self test only uses turned copies of the teach image. <b>Test on folder</b> runs the taught fixture on your <b>real images</b>
and shows you every result, so you know it works before production.</div>
<ol>
<li>Prepare a folder of real images from the same camera: good parts in different positions, and if you can, <b>one or two images without a part</b>
or with a wrong part.</li>
<li>Click <b>Test on folder…</b> and choose that folder. The images must be <b>directly in</b> the folder; if it only holds sub-folders,
the tool lists them so you can pick one.</li>
<li>Up to <b>60 images</b>, spread evenly over the folder, are tested with the block's crop. Press <b>Stop</b> on the progress bar to end early -
the images done so far are still shown.</li>
<li>Read the result window:
<ul>
<li><b>Header</b>: "Found the part in N of M images" (green when all were found), the methods used, and the average / slowest time.</li>
<li><b>Tiles</b>: each image's fixture box <b>turned back to the teach position</b>. The first tile (blue) is the <b>TEACH BOX</b>;
<b>every green tile should look like it</b>. A tile that is turned, shifted or shows something else means the fixture went wrong on that image.
Hover over a tile for the full message.
<table border="1" cellspacing="0" cellpadding="4">
<tr><td style="color:#0868dc"><b>Blue</b></td><td>The teach box, for comparison.</td></tr>
<tr><td style="color:#00a05a"><b>Green</b></td><td>Found. Caption: method, score, angle, time.</td></tr>
<tr><td style="color:#e08a00"><b>Orange</b></td><td>Found, <b>angle unclear</b>: the position is reliable, the angle may not be (near-round part with faint marks).
Draw the box tighter round the marks, or if only the position matters tick Symmetric part.</td></tr>
<tr><td style="color:#d02020"><b>Red</b></td><td>NOT FOUND. Correct for an image without a part; on a good part, see the table below.</td></tr>
<tr><td style="color:#9aa3ad"><b>Grey</b></td><td>Skipped: unreadable, or a different size from the teach image.</td></tr>
</table></li>
<li><b>Min match score box</b>: the range good parts scored, and a <b>suggested Min score</b> - below the weakest good part and above
any image that did not look like the part. Click <b>Use N</b> to apply it, then run Test on folder again to confirm.
If the box is red ("no Min score separates them"), a non-part scored as high as good parts: draw the box tighter round what identifies the part.</li>
</ul></li>
<li>Repeat steps 2-6 until every good image is green and looks like the teach box, and images without a part are red.</li>
</ol>

<h3>Step 7 - Make the inspection ROIs follow the part</h3>
@@S7@@
<ol>
<li>On <b>Detection + Relationships</b>, select each feature that should move with the part and tick <b>ROI Alignment (follow fixture)</b>.
It can only be ticked once the fixture is taught.</li>
<li>Set up and teach the features on the teach image as usual - alignment is applied automatically in Run Mode.</li>
</ol>

<h3>Step 8 - Run Mode</h3>
@@S8@@
<ul>
<li>The fixture is located <b>once per image, before any feature</b>. The <b>Fixture</b> row shows the method, score, check and how far the part moved (dx, dy).</li>
<li>If the part is not found, the image fails on the Fixture row and aligned features show <b>"Not measured - fixture not located"</b>.</li>
<li>Extra fixture details (angle, score, search size, aligned features...) can be ticked under Available Info / Measurements to appear as rows.</li>
<li>Save the project: the fixture, its self-test results and its settings are saved with it.</li>
</ul>

<h3>When something goes wrong</h3>
<table border="1" cellspacing="0" cellpadding="5">
<tr><th>What you see</th><th>What to do</th></tr>
<tr><td>Good parts NOT FOUND, tooltip says "under Min score"</td><td>Lower Min match score - use the value Test on folder suggests.</td></tr>
<tr><td>Good parts NOT FOUND, no score</td><td>The part moved outside the search area (raise Search margin) or turned further than Angle range allows.</td></tr>
<tr><td>Green tiles that are turned (wrong angle)</td><td>Narrow Angle range; draw the box round detail that shows the angle (marking, notch). Check the self test lines for WRONG answers.</td></tr>
<tr><td>Many orange "angle unclear" tiles</td><td>Box tighter round the marks; or, if the angle is not needed, Symmetric part + Method = CONTOUR only.</td></tr>
<tr><td>An image without a part shows green</td><td>Raise Min match score above that image's score; draw the box round what identifies the part.</td></tr>
<tr><td>Slow (hundreds of ms per image)</td><td>Test on folder shows which method is used. Narrow Angle range and Search margin; or set Method to a faster one that still finds every part.</td></tr>
<tr><td>CONTOUR "off (symmetric outline)" in the report</td><td>Normal for round, hexagonal or square outlines - another angle fits almost as well, so CONTOUR is not trusted for the angle. AKAZE and the others still run.</td></tr>
</table>

<h3>The four methods (what Auto chooses from)</h3>
<table border="1" cellspacing="0" cellpadding="5">
<tr><th>Method</th><th>What it matches</th><th>Good for</th><th>Speed</th></tr>
<tr><td><b>AKAZE</b></td><td>Distinctive points: corners, texture, printing, holes</td><td>Parts with visible detail that moves with the part</td><td>Fast, ~10-40 ms</td></tr>
<tr><td><b>CONTOUR</b></td><td>The part's outline after Threshold</td><td>A clear part on a plain, contrasting background. Unreliable for the angle of repeating outlines (hexagon, square)</td><td>Fast</td></tr>
<tr><td><b>PATCH</b></td><td>The taught picture, compared at many angles</td><td>Low-texture parts, faint stamping</td><td>~200-500 ms</td></tr>
<tr><td><b>GRADIENT</b></td><td>The direction of every edge in the box</td><td>Parts where the outline cannot tell one end from the other</td><td>~600-900 ms</td></tr>
</table>
<div>Every answer, whichever method gives it, is checked before it is used: the part is turned back to the teach position and compared with the
taught picture and with the same spot at other angles. A wrong answer is rejected and the next method is tried; the Fixture row shows this as <b>check=</b>.</div>
)FIXHELP");
        QDialog dialog(this);
        dialog.setWindowTitle("Fixture - setup guide");
        auto* layout=new QVBoxLayout(&dialog);
        auto* browser=new HelpBrowser(&dialog);
        browser->setOpenLinks(false);browser->setOpenExternalLinks(false);
        browser->document()->setDefaultStyleSheet("h1 { color:#132a47; font-size:22px; } h3 { color:#0868dc; margin-top:18px; } li { margin-bottom:6px; } th { background:#edf3fa; } .cap { color:#4a5a6a; }");
        QSize size(S(900),S(760));
        if(const QScreen* screen=QGuiApplication::primaryScreen())size=size.boundedTo(screen->availableGeometry().size()-QSize(40,80));
        // One picture per step: what the screen looks like after that step.
        struct StepShot{const char* tag;const char* file;const char* caption;};
        const StepShot stepShots[]={
            {"@@S1@@","fixture_step1_import.png","Import Image with a bolt image loaded and <b>Image crop before inspection = Left Half</b>."},
            {"@@S2@@","fixture_step2_box.png","The magenta FIXTURE box drawn tight round the marking on the bolt head. The panel on the right already shows the live preview and the settings; the line under the buttons says what to do next."},
            {"@@S3@@","fixture_step3_card.png","The preview card in the <b>Outline</b> view, with its chips (87 points, outline 73%, edges 25%) and the hint for the outline."},
            {"@@S3B@@","fixture_step3_large.png","&#10530; opens all three views large: Part (AKAZE points), Outline (what CONTOUR follows) and Edges (GRADIENT and the check)."},
            {"@@S4@@","fixture_step4_settings.png","The settings with their usual starting values: Method = Auto (recommended), Min match score, Angle range, Threshold 0 (auto), Search margin 75, Morph kernel 3."},
            {"@@S5@@","fixture_step5_teach.png","After <b>Teach Fixture</b>: \"Taught\", the suggested Min score, \"SELF TEST: works at all tested angles\", the order Auto will use and one result per method."},
            {"@@S6@@","fixture_step6_folder.png","Test on folder on 60 real images: \"Found the part in 60 of 60 images\", the Min match score box, the blue TEACH BOX tile and a green tile per image - each looks like the teach box."},
            {"@@S7@@","fixture_step7_align.png","Detection + Relationships: an Edge Existence feature with <b>ROI Alignment (follow fixture)</b> ticked."},
            {"@@S8@@","fixture_step8_run.png","Run Mode after Run Image: the green FIXTURE box and the aligned ROI on the image; in the table the <b>Fixture</b> row (method, score, angle) and the feature marked <b>[aligned]</b>."},
        };
        const int shotWidth=std::max(S(320),size.width()-S(90));
        for(const auto& st:stepShots){
            const QString url=browser->addShot(st.file,shotWidth);
            const QString block=url.isEmpty()?QString():
                "<p><img src=\""+url+"\"><br><span class=\"cap\">"+QString::fromUtf8(st.caption)+"</span></p>";
            html.replace(st.tag,block);
        }
        browser->setHtml(html);layout->addWidget(browser,1);
        auto* buttons=new QDialogButtonBox(QDialogButtonBox::Close,&dialog);
        connect(buttons,&QDialogButtonBox::rejected,&dialog,&QDialog::reject);
        layout->addWidget(buttons);
        dialog.resize(size);dialog.exec();
    }
    void showFlowBlockHelp(const QString& type){
        QString purpose,steps,example,note;
        if(type=="Inspection"){
            purpose="Use whenever you need to inspect an image or measure a component feature.";
            steps="1. Add Inspection and connect Start (or an upstream block) to it.\n2. Double-click the block, import its image and configure ROI, preprocessing, detection and relationships.\n3. Return to the flowchart and connect its result to the next block or Final Result.";
            example="Top view: head diameter; side view: thread inspection; bottom view: burr detection. Use separate Inspection blocks for separate images.";
            note="For mandatory checks, include their verdicts in the final AND decision. Each block has its own image and configuration.";
        }else if(type=="Switch"){
            purpose="Use when only one of two alternative inspection paths should run.";
            steps="1. Connect the identifying Inspection to Switch.\n2. Double-click Switch and select Incoming block status or an upstream numeric feature with minimum and maximum limits.\n3. Connect the OK and NG ports to the appropriate inspections. Join the active branch at Final Result.";
            example="Identify slot side versus concentric side, then execute only the relevant inspection.";
            note="NG must mean a valid alternate category, not an uncertain identification. An inactive branch is skipped; errors must not be accepted as a valid category.";
        }else if(type=="Logic"){
            purpose="Use to combine several inspection verdicts into one intermediate decision.";
            steps="1. Connect the required inspections to Logic.\n2. Double-click Logic and select AND, OR, NOT, XOR or N of M.\n3. For N of M, enter the required number of passes. Connect Logic to the next block or Final Result.";
            example="Circle marking OR rectangular marking may pass, but the independent scratch inspection must also pass: connect the OR group and scratch inspection to Final Result (AND).";
            note="AND requires all active inputs; OR requires at least one; NOT requires one input; XOR requires exactly one pass. Skipped inputs are excluded.";
        }else if(type=="Calculation"){
            purpose="Use to compute a new numeric value from upstream measurements.";
            steps="1. Connect the source inspections to Calculation.\n2. Double-click Calculation, choose Input A, Input B and the operation. For a constant B, select the zero option and enter Constant B.\n3. Connect the output to another Calculation or Comparison.";
            example="Washer nominal wall thickness: subtract ID from OD, then divide by 2 using a second Calculation. Both diameters must use the same units.";
            note="A successful calculation does not mean the dimension is within tolerance. Use Comparison to check limits. Division by zero or unavailable values are errors.";
        }else if(type=="Comparison"){
            purpose="Use to check whether an upstream numeric measurement or calculated result is within an allowed range.";
            steps="1. Connect the source Inspection or Calculation to Comparison.\n2. Double-click Comparison and select Input A.\n3. Enter Minimum and Maximum, then connect Comparison to Final Result.";
            example="For an output measured in mm, a thickness of 4.00 mm with limits 3.95 to 4.05 mm passes.";
            note="Limits are inclusive. Confirm the selected output and its units; a pixel value is not a millimetre value.";
        }else if(type=="Relationship"){
            purpose="Use to measure a geometric relationship between two detected features in separate blocks.";
            steps="1. Connect both geometry-producing inspections to Relationship.\n2. Double-click Relationship, select Feature A, Feature B and a compatible relationship.\n3. Enter Minimum and Maximum and connect the verdict to Final Result.";
            example="Measure the centre offset between inner and outer circles, or the distance between a circle and a line.";
            note="Both features must share a valid coordinate frame. Do not compare unrelated camera images directly. For features inside one Inspection block, use its Relationship Matrix instead.";
        }else{return;}
        QMessageBox box(QMessageBox::Information,type+" - Block information",QString(),QMessageBox::Ok,this);
        box.setTextFormat(Qt::PlainText);
        box.setText("When to use\n"+purpose+"\n\nHow to use\n"+steps+"\n\nExample\n"+example+"\n\nImportant\n"+note);
        box.exec();
    }
    void makeWindows(){QVBoxLayout*v;pageWidget(v);auto*title=new QLabel("Design Inspection Flowchart");title->setObjectName("PageTitle");v->addWidget(title);auto*row=new QHBoxLayout;v->addLayout(row,1);auto*l=new QVBoxLayout;row->addWidget(panel(l));l->addWidget(new QLabel("Project Name"));projectEdit_=new QLineEdit;projectEdit_->setPlaceholderText("Project name");l->addWidget(projectEdit_);auto*loadRecipe=btn("Load Project");l->addWidget(loadRecipe);connect(loadRecipe,&QPushButton::clicked,this,[this]{loadProject();});l->addWidget(new QLabel("Block toolbox"));
        // Hide legacy control blocks from the toolbox only; existing recipes
        // retain their original node types and execution semantics.
        auto addToolGroup=[this,l](const QString& heading,const QStringList& types){
            auto* label=new QLabel(heading);label->setStyleSheet("font-weight:bold;");l->addWidget(label);
            for(const QString& type:types){
                auto* toolRow=new QHBoxLayout;
                toolRow->setSpacing(S(5));
                auto* b=new FlowTool(type);
                toolRow->addWidget(b,1);
                auto* info=btn("i");
                info->setFixedWidth(S(32));
                info->setToolTip("When to use "+type);
                info->setAccessibleName(type+" information");
                info->setStyleSheet("QPushButton { color: #0868dc; font-weight: bold; padding: 0px; }");
                toolRow->addWidget(info);
                l->addLayout(toolRow);
                connect(b,&QPushButton::clicked,this,[this,type]{addFlowBlock(type);});
                connect(info,&QPushButton::clicked,this,[this,type]{showFlowBlockHelp(type);});
            }
        };
        addToolGroup("Basic blocks",QStringList{"Inspection","Switch","Logic"});
        addToolGroup("Measurement blocks",QStringList{"Calculation","Comparison"});
        addToolGroup("Advanced blocks",QStringList{"Relationship"});l->addWidget(new QLabel("Click or drag a block to the canvas.\nDrag its bottom port to another block.\nSelect a block or connection, then press Delete.\nCtrl + wheel to zoom."));auto*runAll=btn("Run / Review Flowchart",true);l->addWidget(runAll);connect(runAll,&QPushButton::clicked,this,[this]{navigate(6);runFiles_.clear();runOneImage(false);});auto*remove=btn("Delete selected block");l->addWidget(remove);connect(remove,&QPushButton::clicked,this,[this]{removeFlowBlock(flowSelected_);});auto*reset=btn("Reset connections (parallel)");l->addWidget(reset);connect(reset,&QPushButton::clicked,this,[this]{if(QMessageBox::question(this,"Reset","Reset flowchart? Inspection configurations are preserved.")==QMessageBox::Yes){flowHistory_.clear();flow_.reset(windows_.size());flowSelected_=0;refreshWindows();}});l->addStretch();auto*m=new QVBoxLayout;row->addWidget(panel(m),1);flowScene_=new QGraphicsScene(this);flowView_=new FlowCanvas(flowScene_);flowView_->isSwitch=[this](int id){auto*n=flow_.node(id);return n&&n->type=="Switch";};flowView_->added=[this](QString t,QPointF p){addFlowBlock(t,p);};flowView_->linked=[this](int a,int b,QString port){if(!addFlowConnection(a,b,port))QMessageBox::warning(this,"Connection","Invalid, duplicate or cyclic connection");};flowView_->setRenderHint(QPainter::Antialiasing);flowView_->setDragMode(QGraphicsView::RubberBandDrag);m->addWidget(flowView_,1);auto*links=new QHBoxLayout;m->addLayout(links);flowFrom_=new QComboBox;flowTo_=new QComboBox;flowPort_=new QComboBox;flowPort_->addItems({"Always","OK","NG"});links->addWidget(flowFrom_,1);links->addWidget(flowPort_);links->addWidget(flowTo_,1);auto*link=btn("Connect",true);links->addWidget(link);connect(link,&QPushButton::clicked,this,[this]{int a=flowFrom_->currentData().toInt(),b=flowTo_->currentData().toInt();auto*n=flow_.node(a);if(!n||(n->type!="Switch"&&flowPort_->currentText()!="Always")||!addFlowConnection(a,b,flowPort_->currentText()))QMessageBox::warning(this,"Connection","Invalid, duplicate or cyclic connection. OK/NG ports require a Switch.");});flowLinks_=new QListWidget;flowLinks_->setMaximumHeight(S(100));m->addWidget(flowLinks_);auto*unlink=btn("Remove selected connection");m->addWidget(unlink);connect(unlink,&QPushButton::clicked,this,[this]{removeFlowConnection(flowLinks_->currentRow());});
        connect(flowLinks_,&QListWidget::currentRowChanged,this,[this](int row){
            if(flowDrawing_)return;
            const QSignalBlocker guard(flowScene_);
            if(row>=0)flowScene_->clearSelection();
            for(auto* item:flowArrows_){
                auto* connection=static_cast<FlowConnectionItem*>(item);
                item->setSelected(connection->row==row);
            }
        });
        auto* historyControls=new QHBoxLayout;
        m->addLayout(historyControls);
        const auto addHistoryControl=[this,historyControls](QAction* action,const QList<QKeySequence>& keys){
            auto* button=new QToolButton;
            button->setDefaultAction(action);
            button->setToolButtonStyle(Qt::ToolButtonTextOnly);
            button->setToolTip(keys.front().toString(QKeySequence::NativeText));
            historyControls->addWidget(button);
            for(auto* target:{static_cast<QWidget*>(flowView_),static_cast<QWidget*>(flowLinks_)}){
                for(const auto& key:keys){
                    auto* shortcut=new QShortcut(key,target);
                    shortcut->setContext(Qt::WidgetWithChildrenShortcut);
                    shortcut->setAutoRepeat(false);
                    connect(shortcut,&QShortcut::activated,action,&QAction::trigger);
                }
            }
        };
        addHistoryControl(flowHistory_.createUndoAction(this,"Undo"),{QKeySequence(Qt::CTRL|Qt::Key_Z)});
        addHistoryControl(flowHistory_.createRedoAction(this,"Redo"),
                          {QKeySequence(Qt::CTRL|Qt::Key_Y),QKeySequence(Qt::CTRL|Qt::SHIFT|Qt::Key_Z)});
        historyControls->addStretch();
        auto* deleteOnCanvas=new QShortcut(QKeySequence(Qt::Key_Delete),flowView_);
        deleteOnCanvas->setContext(Qt::WidgetWithChildrenShortcut);
        deleteOnCanvas->setAutoRepeat(false);
        connect(deleteOnCanvas,&QShortcut::activated,this,[this]{deleteFlowCanvasSelection();});
        auto* deleteInList=new QShortcut(QKeySequence(Qt::Key_Delete),flowLinks_);
        deleteInList->setContext(Qt::WidgetWithChildrenShortcut);
        deleteInList->setAutoRepeat(false);
        connect(deleteInList,&QShortcut::activated,this,[this]{removeFlowConnection(flowLinks_->currentRow());});auto*r=new QVBoxLayout;auto*rp=panel(r);rp->setMinimumWidth(S(270));row->addWidget(rp);r->addWidget(new QLabel("Block properties"));windowName_=new QLineEdit;r->addWidget(windowName_);windowDesc_=new QTextEdit;windowDesc_->setMaximumHeight(S(90));r->addWidget(windowDesc_);windowEnabled_=new QCheckBox("Enabled");r->addWidget(windowEnabled_);
        flowInfo_=new QLabel;flowInfo_->setWordWrap(true);r->addWidget(flowInfo_);auto*edit=btn("Configure selected block",true);r->addWidget(edit);connect(edit,&QPushButton::clicked,this,[this]{editFlowSettings();});auto*test=btn("Test selected inspection");r->addWidget(test);connect(test,&QPushButton::clicked,this,[this]{auto*n=flow_.node(flowSelected_);if(n&&n->type=="Inspection"){active_=n->window;navigate(6);runWindow_->setCurrentIndex(active_+1);}});auto*validate=btn("Validate flowchart");r->addWidget(validate);connect(validate,&QPushButton::clicked,this,[this]{QString e=validateFlowConfiguration();QMessageBox::information(this,"Flowchart",e.isEmpty()?"Flowchart is valid":e);});r->addStretch();connect(flowScene_,&QGraphicsScene::selectionChanged,this,[this]{
            if(flowDrawing_)return;
            const int row=selectedFlowConnection();
            {
                const QSignalBlocker guard(flowLinks_);
                flowLinks_->setCurrentRow(row);
            }
            if(row>=0)return;
            for(auto* item:flowScene_->selectedItems())
                if(auto* block=dynamic_cast<FlowItem*>(item)){selectFlow(block->id);return;}
        });connect(windowName_,&QLineEdit::editingFinished,this,[this]{auto*n=flow_.node(flowSelected_);if(!n)return;if(n->type=="Inspection")windows_[n->window].name=windowName_->text();else n->name=windowName_->text();refreshWindows();});connect(windowDesc_,&QTextEdit::textChanged,this,[this]{auto*n=flow_.node(flowSelected_);if(n&&n->type=="Inspection")windows_[n->window].description=windowDesc_->toPlainText();});connect(windowEnabled_,&QCheckBox::toggled,this,[this](bool b){auto*n=flow_.node(flowSelected_);if(n&&n->type=="Inspection")windows_[n->window].enabled=b;});}
    void refreshWindows(){flowDrawing_=true;flowScene_->clear();flowItems_.clear();flowArrows_.clear();flowFrom_->clear();flowTo_->clear();flowLinks_->clear();for(auto&n:flow_.nodes){auto*i=new FlowItem(n.id);flowScene_->addItem(i);i->setPos(n.pos);i->setPen(QPen(QColor("#6484a4"),2));int state=flowStates_.value(n.id,-1);i->setBrush(QColor(state==1?"#d9f5e5":state==0?"#ffe0df":state==2?"#e5e7eb":state==3?"#ffc9ca":n.type=="Inspection"?"#e5f0ff":"#fff0d6"));auto*t=new QGraphicsTextItem(i);t->setTextWidth(174);t->setPlainText(flowName(n)+"\n"+n.type+(n.type=="Inspection"&&n.window>=0&&n.window<windows_.size()?(blockImagePath(n.window).isEmpty()?QString(" / No image"):QString(" / Image ready")):QString())+(n.type=="Logic"||n.type=="Result"?" / "+n.logic:QString())+(state==1?" | OK":state==0?" | NG":state==2?" | SKIPPED":state==3?" | ERROR":""));t->setDefaultTextColor(QColor("#142b46"));if(n.type!="Start"){auto*p=new QGraphicsEllipseItem(84,-5,12,10,i);p->setBrush(QColor("#6484a4"));}if(n.type!="Result"){for(int x:(n.type=="Switch"?QVector<int>{45,135}:QVector<int>{90})){auto*p=new QGraphicsEllipseItem(x-6,55,12,12,i);p->setBrush(QColor(x==45?"#29966d":x==135?"#dc3545":"#2675c9"));}}i->opened=[this,id=n.id]{QTimer::singleShot(0,this,[this,id]{selectFlow(id);editFlowSettings();});};flowItems_[n.id]=i;i->moved=[this,id=n.id](QPointF p){if(auto*x=flow_.node(id))x->pos=p;drawFlowEdges();};if(n.type!="Result")flowFrom_->addItem(flowName(n),n.id);if(n.type!="Start")flowTo_->addItem(flowName(n),n.id);}for(const auto&e:flow_.edges){auto*a=flow_.node(e.from),*b=flow_.node(e.to);if(a&&b)flowLinks_->addItem(flowName(*a)+" → "+flowName(*b)+" ["+e.port+"]");else flowLinks_->addItem("Invalid connection");}drawFlowEdges();flowScene_->setSceneRect(flowScene_->itemsBoundingRect().adjusted(-30,-30,30,30));if(!flow_.node(flowSelected_))for(const auto&n:flow_.nodes)if(n.type=="Inspection"&&n.window==active_){flowSelected_=n.id;break;}if(flowItems_.contains(flowSelected_))flowItems_[flowSelected_]->setSelected(true);flowDrawing_=false;selectFlow(flowSelected_);}

    void makeROI(){
        auto* page=new QWidget;
        auto* v=new QVBoxLayout(page);
        v->setSpacing(S(12));
        stack_->addWidget(page);
        auto*title=new QLabel("ROI Selection — Drag and Resize on Image");title->setObjectName("PageTitle");v->addWidget(title);auto*row=new QHBoxLayout;v->addLayout(row,1);auto*l=new QVBoxLayout;auto*left=panel(l);left->setMinimumWidth(S(245));row->addWidget(left);l->addWidget(new QLabel("Active Inspection Window"));roiWindowCombo_=new QComboBox;roiWindowCombo_->setEnabled(false);l->addWidget(roiWindowCombo_);l->addWidget(new QLabel("ROI Tools"));const QStringList names={"Rectangle ROI","Rotated Rectangle ROI","Circle ROI","Ring ROI"};for(int type=0;type<4;++type){auto*b=btn("+  "+names[type]);l->addWidget(b);connect(b,&QPushButton::clicked,this,[this,type]{addROI(type);});}l->addSpacing(S(8));fixAdd_=btn("+  Fixture ROI (whole part)");fixAdd_->setToolTip("One per window. Draw it round the WHOLE part, then Teach Fixture. Features with ROI Alignment follow the part through it.");l->addWidget(fixAdd_);connect(fixAdd_,&QPushButton::clicked,this,[this]{addFixture();});l->addSpacing(S(12));l->addWidget(new QLabel("Multiple ROI Creation"));multiCount_=new QSpinBox;multiCount_->setRange(1,50);multiCount_->setValue(4);l->addWidget(multiCount_);auto*multi=btn("Create Multiple Rotatable ROIs",true);l->addWidget(multi);connect(multi,&QPushButton::clicked,this,[this]{for(int i=0;i<multiCount_->value();++i)addROI(1);});l->addSpacing(S(10));auto*del=btn("Delete Selected ROI",true);l->addWidget(del);connect(del,&QPushButton::clicked,this,[this]{auto&rr=windows_[active_].rois;if(activeROI_>=0&&activeROI_<rr.size()){rr.removeAt(activeROI_);activeROI_=0;refreshROIPage();}});l->addSpacing(S(8));
        l->addWidget(new QLabel("Selected ROIs"));
        roiList_=new QListWidget;
        roiList_->setMinimumHeight(S(50));
        roiList_->setVerticalScrollBarPolicy(Qt::ScrollBarAsNeeded);
        l->addWidget(roiList_,1);
        auto* deleteKey=new QShortcut(QKeySequence(Qt::Key_Delete),roiList_);
        deleteKey->setContext(Qt::WidgetWithChildrenShortcut);
        connect(deleteKey,&QShortcut::activated,del,&QPushButton::click);
        auto* ringLabel=new QLabel("Ring inner radius (selected ring only)");
        ringLabel->setWordWrap(true);
        l->addWidget(ringLabel);
        roiInner_=new QSpinBox;
        roiInner_->setRange(2,2000);
        l->addWidget(roiInner_);

        auto*mid=new QVBoxLayout;row->addWidget(panel(mid),1);roiImage_=new ImageView;mid->addWidget(roiImage_,1);connect(roiImage_->scene(),&QGraphicsScene::selectionChanged,this,[this]{if(!roiList_)return;for(int i=0;i<roiImage_->items.size();++i){if(roiImage_->items[i]->isSelected()){if(roiList_->currentRow()!=i)roiList_->setCurrentRow(i);return;}}});auto*z=new QHBoxLayout;mid->addLayout(z);auto* imageHint=new QLabel("Select an ROI, then drag its handles to resize or rotate it. Scroll to zoom.");
        imageHint->setWordWrap(true);
        z->addWidget(imageHint,1);auto*fit=btn("Fit Image");z->addWidget(fit);connect(fit,&QPushButton::clicked,this,[this]{roiImage_->fitInView(roiImage_->sceneRect(),Qt::KeepAspectRatio);});
        auto* fixtureScroll=new QScrollArea;
        fixtureScroll->setWidgetResizable(true);
        fixtureScroll->setFrameShape(QFrame::NoFrame);
        auto* fixtureLayout=new QVBoxLayout;
        auto* fixturePanel=panel(fixtureLayout);
        buildFixturePanel(fixtureLayout);
        fixtureLayout->addStretch();
        fixtureScroll->setWidget(fixturePanel);
        const int scrollWidth=fixtureScroll->style()->pixelMetric(QStyle::PM_ScrollBarExtent);
        fixtureScroll->setMinimumWidth(qMax(S(360),fixturePanel->minimumSizeHint().width()+scrollWidth));
        row->addWidget(fixtureScroll);
        connect(roiWindowCombo_,QOverload<int>::of(&QComboBox::currentIndexChanged),this,[this](int i){if(i>=0&&i<windows_.size()){active_=i;activeROI_=0;refreshROIPage();}});connect(roiList_,&QListWidget::currentRowChanged,this,[this](int i){activeROI_=i;for(int k=0;k<roiImage_->items.size();++k)roiImage_->items[k]->setSelected(k==i);if(i>=0&&i<windows_[active_].rois.size()){QSignalBlocker block(roiInner_);roiInner_->setValue(int(windows_[active_].rois[i].inner));}});connect(roiInner_,QOverload<int>::of(&QSpinBox::valueChanged),this,[this](int v){auto&rr=windows_[active_].rois;if(activeROI_>=0&&activeROI_<rr.size()&&rr[activeROI_].type==3){rr[activeROI_].inner=v;roiImage_->items[activeROI_]->roi.inner=v;roiImage_->items[activeROI_]->update();}});}
    void addROI(int type){if(original_.empty())return;ROI r;r.id=nextRoiId_++;r.type=type;int k=windows_[active_].rois.size();r.center=QPointF(original_.cols*(0.3+0.07*(k%5)),original_.rows*(0.3+0.07*(k%5)));r.width=std::max(30,original_.cols/5);r.height=type>=2?r.width:std::max(30,original_.rows/5);windows_[active_].rois.push_back(r);activeROI_=windows_[active_].rois.size()-1;refreshROIPage();}
    void refreshROIPage(){if(!roiImage_)return;useBlockImage();{QSignalBlocker block(roiWindowCombo_);roiWindowCombo_->clear();for(auto&w:windows_)roiWindowCombo_->addItem(w.name);roiWindowCombo_->setCurrentIndex(active_);}roiImage_->showImage(original_);roiList_->clear();const QStringList names={"Rect","Rotated Rect","Circle","Ring"};int idx=0;for(auto&r:windows_[active_].rois){auto*item=roiImage_->addROI(r);int current=idx++;item->changed=[this,item,current]{if(current<windows_[active_].rois.size())windows_[active_].rois[current]=item->roi;};roiList_->addItem(QString("ROI %1 — %2").arg(r.id).arg(names[r.type]));}if(!windows_[active_].rois.isEmpty()){roiList_->setCurrentRow(std::max(0,std::min(activeROI_,int(windows_[active_].rois.size())-1)));for(int i=0;i<roiImage_->items.size();++i)roiImage_->items[i]->setSelected(i==roiList_->currentRow());}showFixtureOnRoiPage();}

    // ---------------- Fixture (ROI Selection page) ----------------
    // The fixture box is NOT a source ROI: it is kept out of rois/roiList_ and
    // out of ImageView::items, so it never appears on Preprocessing/Detection.
    void addFixture(){
        if(original_.empty())return;
        auto&fx=windows_[active_].fixture;
        if(!fx.defined){fx=WindowFixture();fx.defined=true;
            // Whole-part default: the middle 60% of the working image.
            fx.roi=cv::Rect(original_.cols/5,original_.rows/5,original_.cols*3/5,original_.rows*3/5);
            fx.lastMessage="Drag the box round the WHOLE part, then press Teach Fixture.";}
        refreshROIPage();
    }
    void buildFixturePanel(QVBoxLayout*r){
        {auto*headRow=new QHBoxLayout;auto*head=new QLabel("Fixture (part alignment)");head->setStyleSheet("font-weight:700;");headRow->addWidget(head,1);
         auto*fixInfo=btn(QString::fromUtf8("\u24D8  Setup guide"));fixInfo->setToolTip("Step-by-step: draw the box, read the preview, set, teach, Test on folder, align the ROIs");
         fixInfo->setAccessibleName("Fixture setup guide");fixInfo->setStyleSheet("QPushButton { color: #0868dc; font-weight: bold; padding: 0px 8px; }");
         headRow->addWidget(fixInfo);r->addLayout(headRow);
         connect(fixInfo,&QPushButton::clicked,this,[this]{showFixtureHelp();});}
        // Live preview: what Teach will learn from the box, with the current settings.
        {auto*card=new QFrame;card->setObjectName("FixPreviewCard");
         card->setStyleSheet("#FixPreviewCard{border:1px solid #cfd8e3;border-radius:8px;background:#f5f8fc;}");
         auto*cl=new QVBoxLayout(card);cl->setContentsMargins(S(8),S(6),S(8),S(8));cl->setSpacing(S(5));
         auto*top=new QHBoxLayout;top->setSpacing(0);
         auto*title=new QLabel("What Teach will learn");title->setStyleSheet("font-weight:700;color:#132a47;");top->addWidget(title,1);
         fixPreviewModes_=new QButtonGroup(this);fixPreviewModes_->setExclusive(true);
         const QStringList names{"Part","Outline","Edges"};
         const QStringList tips{"The box as Teach sees it. Cyan rings: the distinctive points AKAZE (the fastest method) will match.",
                                "What CONTOUR sees: the part in blue after Threshold, the outline it will follow in green, its centre as a cross.\nChange Threshold or Morph kernel and watch it update.",
                                "Edge strength: what GRADIENT matches and what every located part is checked against. Bright = strong edge."};
         for(int i=0;i<3;++i){auto*b=new QToolButton;b->setText(names[i]);b->setCheckable(true);b->setToolTip(tips[i]);
             b->setStyleSheet(QString("QToolButton{border:1px solid #9fb3c8;background:white;color:#22405f;padding:%1px %2px;%3}"
                                      "QToolButton:checked{background:#0868dc;color:white;border-color:#0868dc;}")
                              .arg(S(2)).arg(S(9)).arg(i==0?"border-top-left-radius:6px;border-bottom-left-radius:6px;":i==2?"border-top-right-radius:6px;border-bottom-right-radius:6px;":""));
             fixPreviewModes_->addButton(b,i);top->addWidget(b);if(i==0)b->setChecked(true);}
         auto*big=new QToolButton;big->setText("⤢");big->setToolTip("Show all three views large");big->setStyleSheet("QToolButton{border:none;font-size:14pt;color:#0868dc;padding:0 4px;}");
         top->addSpacing(S(4));top->addWidget(big);
         cl->addLayout(top);
         fixPreview_=new QLabel;fixPreview_->setAlignment(Qt::AlignCenter);fixPreview_->setFixedHeight(S(210));fixPreview_->setMinimumWidth(S(200));
         fixPreview_->setStyleSheet("background:#161a1f;border-radius:6px;color:#aab6c3;");fixPreview_->setWordWrap(true);
         cl->addWidget(fixPreview_);
         fixPreviewChips_=new QLabel;fixPreviewChips_->setTextFormat(Qt::RichText);cl->addWidget(fixPreviewChips_);
         fixPreviewHint_=new QLabel;fixPreviewHint_->setWordWrap(true);fixPreviewHint_->setTextFormat(Qt::RichText);cl->addWidget(fixPreviewHint_);
         r->addWidget(card);
         fixPreviewTimer_=new QTimer(this);fixPreviewTimer_->setSingleShot(true);fixPreviewTimer_->setInterval(80);
         connect(fixPreviewTimer_,&QTimer::timeout,this,[this]{updateFixturePreview(true);});
         connect(fixPreviewModes_,QOverload<int>::of(&QButtonGroup::buttonClicked),this,[this](int id){fixPreviewMode_=id;updateFixturePreview(false);});
         connect(big,&QToolButton::clicked,this,[this]{showFixturePreviewLarge();});}
        fixSettings_=new QWidget;auto*f=new QFormLayout(fixSettings_);f->setContentsMargins(0,0,0,0);r->addWidget(fixSettings_);
        fixEnabled_=new QCheckBox("Enabled in Run Mode");f->addRow(fixEnabled_);
        fixMethod_=new QComboBox;
        fixMethod_->addItem("Auto (recommended)","AUTO");
        for(const char*m:{"AKAZE","GRADIENT","CONTOUR","PATCH"})fixMethod_->addItem(QString("%1 only").arg(m),m);
        fixMethod_->setToolTip("Auto: Teach tests every method on the teach image turned to 8 angles and uses the ones that got it right, fastest first.\n"
            "Every answer is checked against the taught picture before it is used, so a method that reports a wrong angle is skipped.\n"
            "Pick one method only if you have a reason to - e.g. Test on folder shows Auto choosing a method that is too slow.");
        f->addRow("Method",fixMethod_);
        fixMinScore_=new QDoubleSpinBox;fixMinScore_->setRange(0,100);fixMinScore_->setDecimals(0);f->addRow("Min match score",fixMinScore_);
        fixAngle_=new QDoubleSpinBox;fixAngle_->setRange(0,180);fixAngle_->setDecimals(0);f->addRow("Angle range (± deg)",fixAngle_);
        fixThreshold_=new QSpinBox;fixThreshold_->setRange(-255,255);fixThreshold_->setToolTip("0 = auto (Otsu), -N = part darker than background, +N = part brighter");f->addRow("Threshold (0 auto, -N dark, +N bright)",fixThreshold_);
        fixMargin_=new QDoubleSpinBox;fixMargin_->setRange(0,300);fixMargin_->setDecimals(0);fixMargin_->setToolTip("Added to each side, as % of the fixture box. 300 = search the whole image. A wider margin lowers the score without the fixture getting worse.");f->addRow("Search margin % (300 = whole)",fixMargin_);
        fixKernel_=new QComboBox;for(int k:{1,3,5,7})fixKernel_->addItem(QString::number(k),k);f->addRow("Morph kernel",fixKernel_);
        // Only for a fixture taught before the self test existed (no method
        // plan yet): its classic order still honours these two ticks.
        fixClassic_=new QWidget;{auto*cl=new QVBoxLayout(fixClassic_);cl->setContentsMargins(0,0,0,0);
            fixGradient_=new QCheckBox("Enable GRADIENT fallback");cl->addWidget(fixGradient_);
            fixPatch_=new QCheckBox("Enable PATCH fallback");cl->addWidget(fixPatch_);
            auto*hint=new QLabel("This fixture was taught with an older version. Press Teach Fixture once and Auto picks the methods itself.");
            hint->setWordWrap(true);hint->setStyleSheet("color:#6b7785;");cl->addWidget(hint);}
        f->addRow(fixClassic_);
        fixSymmetric_=new QCheckBox("Symmetric part: CONTOUR finds position only (angle fixed at 0°)");f->addRow(fixSymmetric_);
        fixSymmetric_->setToolTip("For a part that looks the same at every angle (plain ring, round disc). CONTOUR normally refuses such a part, "
            "because its outline cannot tell the rotation. Ticked, CONTOUR finds the part's position and the ROIs follow it, "
            "without rotating. Leave it off for parts whose rotation matters.");
        auto*buttons=new QHBoxLayout;fixTeach_=btn("Teach Fixture",true);fixTest_=btn("Test on folder…");fixDelete_=btn("Delete Fixture");
        fixTest_->setToolTip("Run the taught fixture on every image in a folder and show each part turned back to the teach position.\nIf every tile looks like the teach box, the fixture works.");
        buttons->addWidget(fixTeach_);buttons->addWidget(fixTest_);buttons->addWidget(fixDelete_);r->addLayout(buttons);
        fixStatus_=new QLabel("No fixture in this window.");fixStatus_->setWordWrap(true);r->addWidget(fixStatus_);
        auto settingsChanged=[this]{auto&fx=windows_[active_].fixture;if(!fx.defined)return;
            auto&s=fx.settings;s.minMatchScore=fixMinScore_->value();s.angleRangeDeg=fixAngle_->value();s.thresholdVal=fixThreshold_->value();
            s.searchMarginPct=fixMargin_->value();s.morphKernel=fixKernel_->currentData().toInt();s.useGradient=fixGradient_->isChecked();s.usePatch=fixPatch_->isChecked();s.contourSymmetric=fixSymmetric_->isChecked();
            s.method=fixMethod_->currentData().toString().toStdString();
            if(fx.model.taught())fx.lastMessage="Settings changed - press Teach Fixture to re-run the self check.";
            showFixtureOnRoiPage();};
        auto showOutline=[this]{setFixturePreviewMode(1);};
        connect(fixThreshold_,QOverload<int>::of(&QSpinBox::valueChanged),this,showOutline);
        connect(fixKernel_,QOverload<int>::of(&QComboBox::currentIndexChanged),this,showOutline);
        connect(fixMinScore_,QOverload<double>::of(&QDoubleSpinBox::valueChanged),this,settingsChanged);
        connect(fixAngle_,QOverload<double>::of(&QDoubleSpinBox::valueChanged),this,settingsChanged);
        connect(fixMargin_,QOverload<double>::of(&QDoubleSpinBox::valueChanged),this,settingsChanged);
        connect(fixThreshold_,QOverload<int>::of(&QSpinBox::valueChanged),this,settingsChanged);
        connect(fixKernel_,QOverload<int>::of(&QComboBox::currentIndexChanged),this,settingsChanged);
        connect(fixGradient_,&QCheckBox::toggled,this,settingsChanged);connect(fixPatch_,&QCheckBox::toggled,this,settingsChanged);connect(fixSymmetric_,&QCheckBox::toggled,this,settingsChanged);
        connect(fixMethod_,QOverload<int>::of(&QComboBox::currentIndexChanged),this,settingsChanged);
        connect(fixEnabled_,&QCheckBox::toggled,this,[this](bool v){windows_[active_].fixture.enabled=v;});
        connect(fixTeach_,&QPushButton::clicked,this,[this]{teachFixture();});
        connect(fixTest_,&QPushButton::clicked,this,[this]{testFixtureOnFolder();});
        connect(fixDelete_,&QPushButton::clicked,this,[this]{
            auto&fx=windows_[active_].fixture;if(!fx.defined)return;
            if(QMessageBox::question(this,"Delete Fixture","Delete this window's fixture? Features with ROI Alignment will run unaligned.")!=QMessageBox::Yes)return;
            fx=WindowFixture();refreshROIPage();});
    }
    void teachFixture(){
        auto&fx=windows_[active_].fixture;if(!fx.defined||original_.empty())return;
        QApplication::setOverrideCursor(Qt::WaitCursor);QElapsedTimer watch;watch.start();
        const auto rep=sv_fixture::teach(original_,fx.roi,fx.settings,fx.model);
        QApplication::restoreOverrideCursor();
        fx.infoValid=false;   // re-locate for the info table against the new model
        fx.lastMessage=QString::fromStdString(rep.message)+QString("  [%1 ms]").arg(watch.elapsed());
        if(!rep.ok&&!fx.model.taught())fx.lastMessage.prepend("NOT TAUGHT - ");
        showFixtureOnRoiPage(&rep.search);
    }
    // Test on folder: the taught fixture on every image of a folder, each part
    // turned back to the teach position. A working fixture gives a sheet of
    // look-alike tiles; an odd tile is a wrong or missed location.
    void testFixtureOnFolder(){
        if(active_<0||active_>=windows_.size())return;
        auto&w=windows_[active_];auto&fx=w.fixture;
        if(!fx.taught()){QMessageBox::information(this,"Test on folder","Teach the fixture first.");return;}
        QString start=folderDir_;if(start.isEmpty())start=QFileInfo(blockImagePath(active_)).absolutePath();
        const QString dir=QFileDialog::getExistingDirectory(this,"Test the fixture on the images in a folder",start);
        if(dir.isEmpty())return;
        const QStringList files=QDir(dir).entryList({"*.png","*.jpg","*.jpeg","*.bmp","*.tif","*.tiff","*.PNG","*.JPG","*.JPEG","*.BMP","*.TIF","*.TIFF"},QDir::Files,QDir::Name);
        if(files.isEmpty()){
            const QStringList subs=QDir(dir).entryList(QDir::Dirs|QDir::NoDotAndDotDot,QDir::Name);
            QMessageBox::information(this,"Test on folder",subs.isEmpty()?"No images in "+dir:
                "No images directly in "+QFileInfo(dir).fileName()+". It has these folders - pick one of them:\n\n  "+subs.join("\n  "));
            return;}
        // At most 60, spread evenly over the folder.
        const int maxImages=60;QStringList pick;
        if(files.size()<=maxImages)pick=files;else for(int i=0;i<maxImages;++i)pick<<files[int(i*double(files.size())/maxImages)];
        const int crop=sourceExists(w.imageSourceId)?imageSources_[w.imageSourceId].crop:0;
        struct Row{QString name;sv_fixture::LocateResult r;cv::Mat tile;QString problem;};
        QVector<Row> rows;
        QProgressDialog progress("Locating the part in each image…","Stop",0,pick.size(),this);
        progress.setWindowTitle("Test on folder");progress.setWindowModality(Qt::WindowModal);progress.setMinimumDuration(0);
        for(int i=0;i<pick.size();++i){
            progress.setValue(i);progress.setLabelText(QString("Image %1 of %2\n%3").arg(i+1).arg(pick.size()).arg(pick[i]));
            QApplication::processEvents();if(progress.wasCanceled())break;
            Row row;row.name=pick[i];
            const cv::Mat img=cropSource(decodeSource(QDir(dir).filePath(pick[i])),crop);
            if(img.empty())row.problem="cannot be read";
            else if(img.size()!=fx.model.reference.size())row.problem=QString("%1×%2, the teach image is %3×%4").arg(img.cols).arg(img.rows).arg(fx.model.reference.cols).arg(fx.model.reference.rows);
            else{row.r=sv_fixture::locate(img,fx.settings,fx.model,orientationJudge(w,img));row.tile=sv_fixture::straighten(img,fx.roi,row.r.t);}
            rows.push_back(row);
        }
        progress.setValue(pick.size());
        if(rows.isEmpty())return;

        int found=0,unreadable=0,unclear=0;double total=0,slowest=0;QMap<QString,int> byMethod;
        for(const auto&row:rows){if(!row.problem.isEmpty()){++unreadable;continue;}
            total+=row.r.ms;slowest=std::max(slowest,row.r.ms);
            if(row.r.found){++found;++byMethod[QString::fromStdString(row.r.t.method_used)];if(row.r.angleUnclear)++unclear;}}
        const int located=rows.size()-unreadable;
        QStringList methods;for(auto it=byMethod.begin();it!=byMethod.end();++it)methods<<QString("%1 %2").arg(it.key()).arg(it.value());

        QDialog dlg(this);dlg.setWindowTitle("Fixture test - "+QFileInfo(dir).fileName());
        auto*v=new QVBoxLayout(&dlg);
        auto*head=new QLabel;head->setWordWrap(true);head->setTextFormat(Qt::RichText);
        const bool allFound=located>0&&found==located;
        head->setText(QString("<span style='font-size:15pt;font-weight:700;color:%1'>Found the part in %2 of %3 images</span><br>"
                              "%4%5Average %6 ms, slowest %7 ms.%8<br>"
                              "<b>Look at the green tiles:</b> each one is the part turned back to the teach position, so every tile should look like the first one (the teach box). "
                              "A tile that is turned, shifted or shows something else means the fixture went wrong on that image - hover over it for the details.")
            .arg(allFound?"#00864c":"#c02020").arg(found).arg(located)
            .arg(methods.isEmpty()?QString():"Methods used: "+methods.join(", ")+". ")
            .arg(files.size()>pick.size()?QString("Tested %1 of the %2 images, spread over the folder. ").arg(pick.size()).arg(files.size()):QString())
            .arg(located?int(std::lround(total/located)):0).arg(int(std::lround(slowest)))
            .arg(QString(unreadable?QString(" %1 image(s) skipped (unreadable or a different size).").arg(unreadable):QString())+
                 (unclear?QString("<br><span style='color:#b06a00;font-weight:700'>%1 orange tile(s): angle unclear</span> - the part was found but no method was clearly sure of the angle "
                                  "(a near-round part with faint marks). Draw the fixture box tighter round the marks, or if only the position matters tick Symmetric part.").arg(unclear):QString())));
        v->addWidget(head);
        // ---- Min score suggestion from this folder ----
        // Good parts: every image the fixture found, plus those it turned down
        // only for Min score although the check said it was the part. Doubtful:
        // under-Min matches the check did NOT recognise (probably no part).
        {struct Seen{double score;QString name,method;};
         QVector<Seen> good;double doubtful=-1;QString doubtfulName;
         for(const auto&row:rows){if(!row.problem.isEmpty())continue;
             if(row.r.found)good.push_back({row.r.t.confidence,row.name,QString::fromStdString(row.r.t.method_used)});
             else if(row.r.underMinScore>0){
                 if(row.r.underMinLooksRight)good.push_back({row.r.underMinScore,row.name,QString::fromStdString(row.r.underMinMethod)});
                 else if(row.r.underMinScore>doubtful){doubtful=row.r.underMinScore;doubtfulName=row.name;}}}
         if(!good.isEmpty()){
             auto lowest=*std::min_element(good.begin(),good.end(),[](const Seen&a,const Seen&b){return a.score<b.score;});
             double highest=0;for(const auto&g:good)highest=std::max(highest,g.score);
             const double current=fx.settings.minMatchScore;
             int suggest=std::max(20,int(std::floor(lowest.score*0.85)));
             QString why=QString("Good parts scored <b>%1 – %2</b> (lowest: %3, %4 %5). ")
                 .arg(lowest.score,0,'f',0).arg(highest,0,'f',0).arg(lowest.name.toHtmlEscaped()).arg(lowest.method).arg(lowest.score,0,'f',1);
             bool clash=false;
             if(doubtful>=0){
                 if(doubtful<lowest.score-2){suggest=std::max(suggest,int(std::ceil(doubtful))+1);
                     why+=QString("Images that did not look like the part scored up to %1 (%2), so the minimum stays above that. ").arg(doubtful,0,'f',0).arg(doubtfulName.toHtmlEscaped());}
                 else{clash=true;
                     why+=QString("<span style='color:#c02020'>An image that did not look like the part scored %1 (%2) - as high as good parts, so no Min score separates them; "
                                  "the check decides there. Draw the box tighter round what identifies the part.</span> ").arg(doubtful,0,'f',0).arg(doubtfulName.toHtmlEscaped());}}
             suggest=std::min(suggest,int(std::floor(lowest.score))-1);
             suggest=std::max(suggest,20);
             const bool same=std::abs(suggest-current)<3;
             auto*box=new QFrame;box->setStyleSheet("QFrame{background:#eef4fb;border:1px solid #c5d6ea;border-radius:6px;}");
             auto*bl=new QHBoxLayout(box);bl->setContentsMargins(S(10),S(6),S(10),S(6));
             auto*txt=new QLabel;txt->setWordWrap(true);txt->setTextFormat(Qt::RichText);txt->setStyleSheet("border:none;background:transparent;");
             txt->setText(QString("<b>Min match score:</b> %1%2")
                 .arg(why)
                 .arg(same?QString("Your current %1 suits this folder.").arg(current,0,'f',0)
                          :QString("Suggested <b style='font-size:12pt;color:#0868dc'>%1</b> (now %2)%3.").arg(suggest).arg(current,0,'f',0)
                                .arg(suggest<current?" - good parts under your minimum are only kept when the check confirms them":" - a higher minimum turns away weak matches sooner")));
             bl->addWidget(txt,1);
             if(!same&&!clash){
                 auto*apply=btn(QString("Use %1").arg(suggest),true);
                 connect(apply,&QPushButton::clicked,this,[this,suggest,apply,txt]{
                     auto&f=windows_[active_].fixture;f.settings.minMatchScore=suggest;
                     f.lastMessage=QString("Min match score set to %1 from Test on folder - run Test on folder again to confirm.").arg(suggest);
                     showFixtureOnRoiPage();apply->setEnabled(false);apply->setText("Applied");
                     txt->setText(txt->text()+" <b style='color:#0a7d3b'>Applied - run Test on folder again to confirm.</b>");});
                 bl->addWidget(apply);}
             v->addWidget(box);}}
        auto*scroll=new QScrollArea;scroll->setWidgetResizable(true);auto*gridHost=new QWidget;auto*grid=new QGridLayout(gridHost);grid->setSpacing(S(8));
        scroll->setWidget(gridHost);v->addWidget(scroll,1);
        const int side=S(170);
        auto addTile=[&](int index,const cv::Mat&tile,const QString&caption,const QString&colour,const QString&tip){
            auto*cell=new QWidget;auto*cv=new QVBoxLayout(cell);cv->setContentsMargins(0,0,0,0);cv->setSpacing(S(2));
            auto*pic=new QLabel;pic->setFixedSize(side,side);pic->setAlignment(Qt::AlignCenter);
            pic->setStyleSheet(QString("border:3px solid %1;background:#1e1e1e;").arg(colour));
            if(!tile.empty()){const QImage q=qimage(tile);pic->setPixmap(QPixmap::fromImage(q).scaled(side-6,side-6,Qt::KeepAspectRatio,Qt::SmoothTransformation));}
            else pic->setText("—");
            auto*cap=new QLabel(caption);cap->setWordWrap(true);cap->setMaximumWidth(side);cap->setStyleSheet("font-size:8pt;");
            cell->setToolTip(tip);pic->setToolTip(tip);cap->setToolTip(tip);
            cv->addWidget(pic);cv->addWidget(cap);
            const int cols=std::max(3,(S(1100))/(side+S(12)));
            grid->addWidget(cell,index/cols,index%cols);
        };
        {sv_fixture::LocateResult none;cv::Mat ref;cv::cvtColor(fx.model.reference,ref,cv::COLOR_GRAY2BGR);
         addTile(0,sv_fixture::straighten(ref,fx.roi,none.t),"TEACH BOX\n(what every tile should look like)","#0868dc","The taught fixture box");}
        int k=1;
        for(const auto&row:rows){
            QString cap,tip,colour;
            const QString shortName=QFontMetrics(font()).elidedText(row.name,Qt::ElideMiddle,side);
            if(!row.problem.isEmpty()){cap=shortName+"\nskipped: "+row.problem;colour="#9aa3ad";tip=row.name+": "+row.problem;}
            else if(row.r.found){cap=QString("%1\n%2 %3%  ·  %4°  ·  %5 ms").arg(shortName).arg(QString::fromStdString(row.r.t.method_used))
                                     .arg(row.r.t.confidence,0,'f',0).arg(row.r.t.angle_deg,0,'f',1).arg(row.r.ms,0,'f',0);
                colour=row.r.angleUnclear?"#e08a00":"#00a05a";if(row.r.angleUnclear)cap+="\nangle unclear";tip=row.name+"\n"+QString::fromStdString(row.r.message);}
            else{cap=shortName+"\nNOT FOUND  ·  "+QString::number(row.r.ms,'f',0)+" ms";colour="#d02020";tip=row.name+"\n"+QString::fromStdString(row.r.message);}
            addTile(k++,row.tile,cap,colour,tip);
        }
        auto*close=btn("Close",true);connect(close,&QPushButton::clicked,&dlg,&QDialog::accept);v->addWidget(close,0,Qt::AlignRight);
        if(const QScreen*scr=QGuiApplication::primaryScreen()){const QRect a=scr->availableGeometry();dlg.resize(qMin(S(1200),int(a.width()*0.92)),int(a.height()*0.88));}
        dlg.exec();
    }
    void setFixturePreviewMode(int mode){
        fixPreviewMode_=mode;
        if(fixPreviewModes_)if(auto*b=fixPreviewModes_->button(mode))b->setChecked(true);
        if(fixPreviewTimer_)fixPreviewTimer_->start();
    }
    static QString levelColour(int level){return level==0?"#0a7d3b":level==1?"#b06a00":"#c02020";}
    static QString levelMark(int level){return level==0?"✓":level==1?"!":"✕";}
    // The fixture preview card: recompute (box / settings changed) or just
    // switch the view.
    void updateFixturePreview(bool recompute){
        if(!fixPreview_||active_<0||active_>=windows_.size())return;
        const auto&fx=windows_[active_].fixture;
        if(!fx.defined||original_.empty()){
            fixPreviewData_=sv_fixture::Preview();fixPreview_->setPixmap(QPixmap());
            fixPreview_->setText("Click  + Fixture ROI  and draw the box round the whole part.\nWhat Teach will learn from it shows here, live.");
            fixPreviewChips_->clear();fixPreviewHint_->clear();return;}
        const cv::Rect roi=fixPreviewRoi_.area()>0?fixPreviewRoi_:fx.roi;
        if(recompute)fixPreviewData_=sv_fixture::preview(original_,roi,fx.settings);
        const auto&pv=fixPreviewData_;
        const cv::Mat&view=fixPreviewMode_==0?pv.part:fixPreviewMode_==1?pv.outline:pv.edges;
        if(view.empty()){fixPreview_->setPixmap(QPixmap());fixPreview_->setText("The box is too small to preview.");fixPreviewChips_->clear();fixPreviewHint_->clear();return;}
        const QSize area=fixPreview_->contentsRect().size()-QSize(S(6),S(6));
        fixPreview_->setText(QString());
        fixPreview_->setPixmap(QPixmap::fromImage(qimage(view)).scaled(area.width()>20?area:QSize(S(300),S(200)),Qt::KeepAspectRatio,Qt::SmoothTransformation));
        auto chip=[&](int mode,const QString&text,int level){
            return QString("<span style='color:%1;font-weight:%2'>%3 %4</span>").arg(levelColour(level)).arg(mode==fixPreviewMode_?700:400).arg(levelMark(level)).arg(text);};
        fixPreviewChips_->setText(chip(0,QString("%1 points").arg(pv.keypoints),pv.partLevel)+"&nbsp;&nbsp;&nbsp;"+
                                  chip(1,pv.outlineLevel==2?"no clean outline":QString("outline %1%").arg(int(std::lround(pv.outlineAreaPct))),pv.outlineLevel)+"&nbsp;&nbsp;&nbsp;"+
                                  chip(2,QString("edges %1%").arg(int(std::lround(pv.edgeCoverPct))),pv.edgesLevel));
        const std::string&hint=fixPreviewMode_==0?pv.partHint:fixPreviewMode_==1?pv.outlineHint:pv.edgesHint;
        const int level=fixPreviewMode_==0?pv.partLevel:fixPreviewMode_==1?pv.outlineLevel:pv.edgesLevel;
        fixPreviewHint_->setText(QString("<span style='color:%1'>%2</span>").arg(level==0?"#33475b":levelColour(level)).arg(QString::fromStdString(hint).toHtmlEscaped()));
    }
    void showFixturePreviewLarge(){
        if(active_<0||active_>=windows_.size())return;
        const auto&fx=windows_[active_].fixture;if(!fx.defined||original_.empty())return;
        const cv::Rect roi=fixPreviewRoi_.area()>0?fixPreviewRoi_:fx.roi;
        const sv_fixture::Preview pv=sv_fixture::preview(original_,roi,fx.settings,700);
        QDialog dlg(this);dlg.setWindowTitle("Fixture - what Teach will learn");
        auto*v=new QVBoxLayout(&dlg);auto*row=new QHBoxLayout;v->addLayout(row,1);
        const int side=S(420);
        auto add=[&](const QString&title,const cv::Mat&m,const std::string&hint,int level){
            auto*col=new QVBoxLayout;auto*t=new QLabel(title);t->setStyleSheet("font-weight:700;font-size:11pt;color:#132a47;");col->addWidget(t);
            auto*pic=new QLabel;pic->setAlignment(Qt::AlignCenter);pic->setMinimumSize(side,side);pic->setStyleSheet("background:#161a1f;border-radius:6px;");
            if(!m.empty())pic->setPixmap(QPixmap::fromImage(qimage(m)).scaled(side,side,Qt::KeepAspectRatio,Qt::SmoothTransformation));
            col->addWidget(pic,1);
            auto*h=new QLabel(QString("<span style='color:%1;font-weight:700'>%2</span> %3").arg(levelColour(level)).arg(levelMark(level)).arg(QString::fromStdString(hint).toHtmlEscaped()));
            h->setWordWrap(true);h->setMaximumWidth(side);col->addWidget(h);row->addLayout(col);};
        add("Part - AKAZE points",pv.part,pv.partHint,pv.partLevel);
        add("Outline - what CONTOUR follows",pv.outline,pv.outlineHint,pv.outlineLevel);
        add("Edges - GRADIENT and the check",pv.edges,pv.edgesHint,pv.edgesLevel);
        auto*close=btn("Close",true);connect(close,&QPushButton::clicked,&dlg,&QDialog::accept);v->addWidget(close,0,Qt::AlignRight);
        dlg.exec();
    }
    // Draws the fixture box (and, right after a teach, the search window) on
    // the ROI page and syncs the settings panel to the active window.
    void showFixtureOnRoiPage(const cv::Rect* search=nullptr){
        if(!roiImage_||!fixSettings_)return;
        auto&fx=windows_[active_].fixture;
        if(fixAdd_)fixAdd_->setEnabled(!fx.defined&&!original_.empty());
        fixSettings_->setEnabled(fx.defined);fixTeach_->setEnabled(fx.defined);fixDelete_->setEnabled(fx.defined);fixTest_->setEnabled(fx.taught());
        fixClassic_->setVisible(fx.taught()&&fx.model.plan.empty());
        {QSignalBlocker a(fixEnabled_),b(fixMinScore_),c(fixAngle_),d(fixThreshold_),e(fixMargin_),g(fixKernel_),h(fixGradient_),k(fixPatch_),m(fixSymmetric_),n(fixMethod_);
            fixMethod_->setCurrentIndex(std::max(0,fixMethod_->findData(QString::fromStdString(fx.settings.method))));
            const auto&s=fx.settings;fixEnabled_->setChecked(fx.enabled);fixMinScore_->setValue(s.minMatchScore);fixAngle_->setValue(s.angleRangeDeg);
            fixThreshold_->setValue(s.thresholdVal);fixMargin_->setValue(s.searchMarginPct);fixKernel_->setCurrentIndex(std::max(0,fixKernel_->findData(s.morphKernel)));
            fixGradient_->setChecked(s.useGradient);fixPatch_->setChecked(s.usePatch);fixSymmetric_->setChecked(s.contourSymmetric);}
        fixPreviewRoi_=cv::Rect();if(fixPreviewTimer_)fixPreviewTimer_->start();
        if(!fx.defined){fixStatus_->setText("No fixture in this window. Add one to let features follow a moved or rotated part (ROI Alignment).");return;}
        fixStatus_->setText((fx.model.taught()?"Taught. ":"Not taught. ")+fx.lastMessage);
        for(auto*it:roiImage_->scene()->items())if(it->data(0).toString()=="fixture")delete it;
        ROI box;box.type=0;box.center=QPointF(fx.roi.x+fx.roi.width/2.,fx.roi.y+fx.roi.height/2.);box.width=fx.roi.width;box.height=fx.roi.height;
        auto*item=new ROIItem(box);item->tint=QColor("#e040fb");item->label="FIXTURE";item->setData(0,"fixture");item->notifyOnReleaseOnly=true;roiImage_->scene()->addItem(item);
        item->moving=[this,item]{
            const int w=std::max(8,int(std::round(item->roi.width))),h=std::max(8,int(std::round(item->roi.height)));
            fixPreviewRoi_=cv::Rect(int(std::round(item->roi.center.x()-w/2.)),int(std::round(item->roi.center.y()-h/2.)),w,h)&cv::Rect(0,0,original_.cols,original_.rows);
            if(fixPreviewTimer_)fixPreviewTimer_->start();};
        item->changed=[this,item]{fixPreviewRoi_=cv::Rect();if(fixPreviewTimer_)fixPreviewTimer_->start();auto&f=windows_[active_].fixture;
            const int w=std::max(8,int(std::round(item->roi.width))),h=std::max(8,int(std::round(item->roi.height)));
            cv::Rect next(int(std::round(item->roi.center.x()-w/2.)),int(std::round(item->roi.center.y()-h/2.)),w,h);
            next&=cv::Rect(0,0,original_.cols,original_.rows);
            if(next.area()>0&&next!=f.roi){f.roi=next;
                // Moving the box re-learns from the stored reference on the next
                // locate (as vizbot does); re-teach to refresh the self check.
                if(f.model.taught()){f.model.roi=next;f.lastMessage="Fixture box moved - press Teach Fixture to re-check it.";}
                if(fixStatus_)fixStatus_->setText((f.model.taught()?"Taught. ":"Not taught. ")+f.lastMessage);}};
        if(search&&search->area()>0){auto*s=roiImage_->scene()->addRect(QRectF(search->x,search->y,search->width,search->height),QPen(QColor("#ffa000"),2,Qt::DashLine));s->setData(0,"fixture");s->setZValue(3);}
    }
    // roiImage() is in backend/roi_geometry.cpp; aligned crops in backend/fixture/roi_alignment.cpp.
    void makePreprocessing(){QVBoxLayout*v;pageWidget(v);auto*title=new QLabel("Preprocessing — Selected ROI Only");title->setObjectName("PageTitle");v->addWidget(title);
        auto*select=new QHBoxLayout;v->addLayout(select);select->addWidget(new QLabel("Inspection Window:"));prepWindowCombo_=new QComboBox;prepWindowCombo_->setEnabled(false);select->addWidget(prepWindowCombo_);select->addWidget(new QLabel("ROI:"));prepRoiCombo_=new QComboBox;select->addWidget(prepRoiCombo_);select->addStretch();
        auto*row=new QHBoxLayout;v->addLayout(row,1);
        auto* settings=new QVBoxLayout;
        auto* settingsPanel=panel(settings);
        settingsPanel->setMinimumWidth(S(245));
        settingsPanel->setMaximumWidth(S(320));
        row->addWidget(settingsPanel);

        settings->addWidget(new QLabel("Preprocessing Operations"));
        category_=new QComboBox;
        category_->addItems({"Threshold","Morphology","Filter","Edge","Enhancement","Color","Geometry"});
        settings->addWidget(category_);
        operation_=new QComboBox;
        settings->addWidget(operation_);
        const auto populateOperations=[this]{
            operation_->clear();
            for(const auto& op:operations)
                if(category_->currentText()==op.group)operation_->addItem(op.name,int(op.op));
        };
        connect(category_,QOverload<int>::of(&QComboBox::currentIndexChanged),this,populateOperations);
        populateOperations();
        auto* add=btn("+ Add to Pipeline",true);
        settings->addWidget(add);

        settings->addWidget(new QLabel("Pipeline (top to bottom)"));
        pipelineList_=new QListWidget;
        settings->addWidget(pipelineList_,1);
        auto* controls=new QHBoxLayout;
        settings->addLayout(controls);
        auto* up=btn("▲");
        auto* down=btn("▼");
        auto* remove=btn("Remove");
        controls->addWidget(up);
        controls->addWidget(down);
        controls->addWidget(remove);
        settings->addWidget(new QLabel("Selected Operation Parameters"));
        auto* scroll=new QScrollArea;
        scroll->setWidgetResizable(true);
        auto* pw=new QWidget;
        parameterForm_=new QFormLayout(pw);
        scroll->setWidget(pw);
        settings->addWidget(scroll,2);

        const auto addPreview=[this,row](const QString& caption){
            auto* layout=new QVBoxLayout;
            row->addWidget(panel(layout),1);
            auto* header=new QHBoxLayout;
            layout->addLayout(header);
            auto* title=new QLabel(caption);
            title->setStyleSheet("font-weight: 600;");
            header->addWidget(title,1);
            auto* view=new ImageView;
            view->setMinimumSize(S(220),S(200));
            view->setFrameShape(QFrame::NoFrame);
            view->setBackgroundBrush(QColor("#e9eef4"));
            view->setDragMode(QGraphicsView::ScrollHandDrag);
            view->setTransformationAnchor(QGraphicsView::AnchorUnderMouse);
            view->setToolTip("Scroll to zoom and drag to pan.");
            layout->addWidget(view,1);
            auto* out=new QToolButton;
            out->setText("−");
            out->setToolTip("Zoom out");
            header->addWidget(out);
            connect(out,&QToolButton::clicked,view,[view]{view->zoom(1.0/1.2);});
            auto* in=new QToolButton;
            in->setText("+");
            in->setToolTip("Zoom in");
            header->addWidget(in);
            connect(in,&QToolButton::clicked,view,[view]{view->zoom(1.2);});
            auto* fit=new QToolButton;
            fit->setText("Fit");
            fit->setToolTip("Fit the whole preview");
            header->addWidget(fit);
            connect(fit,&QToolButton::clicked,view,&ImageView::fitImage);
            return view;
        };
        rawPreview_=addPreview("Original ROI");
        outPreview_=addPreview("Processed ROI");
        auto*bottom=new QHBoxLayout;v->addLayout(bottom);pipelineStatus_=new QLabel("Select window and ROI");bottom->addWidget(pipelineStatus_,1);autoPreview_=new QCheckBox("Auto preview");autoPreview_->setChecked(true);bottom->addWidget(autoPreview_);auto*apply=btn("Apply Now");bottom->addWidget(apply);auto*save=btn("Save Pipeline",true);bottom->addWidget(save);
        timer_=new QTimer(this);timer_->setSingleShot(true);timer_->setInterval(130);connect(timer_,&QTimer::timeout,this,[this]{processROI();});auto refresh=[this]{if(autoPreview_->isChecked())timer_->start();};
        connect(prepWindowCombo_,QOverload<int>::of(&QComboBox::currentIndexChanged),this,[this](int i){if(i<0||i>=windows_.size())return;active_=i;refreshPrepPage();});connect(prepRoiCombo_,QOverload<int>::of(&QComboBox::currentIndexChanged),this,[this]{processROI(false);});
        connect(add,&QPushButton::clicked,this,[this,refresh]{if(operation_->currentIndex()<0)return;sv_preprocessing_step s;s.op=Op(operation_->currentData().toInt());if(s.op==Op::CropROI&&!original_.empty())s.crop=cv::Rect(0,0,original_.cols,original_.rows);windows_[active_].steps.push_back(s);refreshPipelineList(int(windows_[active_].steps.size())-1);refresh();});
        connect(up,&QPushButton::clicked,this,[this,refresh]{int i=pipelineList_->currentRow();auto &s=windows_[active_].steps;if(i>0){std::swap(s[i],s[i-1]);refreshPipelineList(i-1);refresh();}});connect(down,&QPushButton::clicked,this,[this,refresh]{int i=pipelineList_->currentRow();auto&s=windows_[active_].steps;if(i>=0&&i+1<int(s.size())){std::swap(s[i],s[i+1]);refreshPipelineList(i+1);refresh();}});connect(remove,&QPushButton::clicked,this,[this,refresh]{int i=pipelineList_->currentRow();auto&s=windows_[active_].steps;if(i>=0&&i<int(s.size())){s.erase(s.begin()+i);refreshPipelineList(std::min(i,int(s.size())-1));refresh();}});
        connect(pipelineList_,&QListWidget::currentRowChanged,this,[this]{buildParameters();});connect(pipelineList_,&QListWidget::itemChanged,this,[this,refresh](QListWidgetItem*item){int i=pipelineList_->row(item);auto&s=windows_[active_].steps;if(i>=0&&i<int(s.size())){s[i].enabled=item->checkState()==Qt::Checked;refresh();}});
        connect(autoPreview_,&QCheckBox::toggled,this,[this](bool b){if(b)processROI();});connect(apply,&QPushButton::clicked,this,[this]{processROI();});connect(save,&QPushButton::clicked,this,[this]{saveProject();});
    }
    void refreshPrepPage(){if(!prepWindowCombo_)return;useBlockImage();{QSignalBlocker b(prepWindowCombo_);prepWindowCombo_->clear();for(auto&w:windows_)prepWindowCombo_->addItem(w.name);prepWindowCombo_->setCurrentIndex(active_);} {QSignalBlocker b(prepRoiCombo_);prepRoiCombo_->clear();for(auto&r:windows_[active_].rois)prepRoiCombo_->addItem(QString("ROI %1 — %2").arg(r.id).arg(QStringList{"Rect","Rotated Rect","Circle","Ring"}.at(r.type)));}refreshPipelineList();processROI(false);}
    void refreshPipelineList(int row=-1){QSignalBlocker b(pipelineList_);pipelineList_->clear();const auto&s=windows_[active_].steps;for(const auto&st:s){auto*i=new QListWidgetItem(opname(st.op));i->setFlags(i->flags()|Qt::ItemIsUserCheckable);i->setCheckState(st.enabled?Qt::Checked:Qt::Unchecked);pipelineList_->addItem(i);}if(!s.empty())pipelineList_->setCurrentRow(row<0?0:std::min(row,int(s.size())-1));buildParameters();}
    void buildParameters(){clearForm(parameterForm_);int index=pipelineList_->currentRow();auto&s=windows_[active_].steps;if(index<0||index>=int(s.size())){
            auto* hint=new QLabel(s.empty()?"Add an operation to edit its parameters.":"Select a pipeline step to edit its parameters.");
            hint->setWordWrap(true);
            parameterForm_->addRow(hint);
            return;
        }
        auto&step=s[index];auto changed=[this]{if(autoPreview_->isChecked())timer_->start();};
        auto integer=[&](QString title,int sv_preprocessing_step::*field,int mn,int mx){auto*w=new QSpinBox;w->setRange(mn,mx);w->setValue(step.*field);parameterForm_->addRow(title,w);connect(w,QOverload<int>::of(&QSpinBox::valueChanged),this,[this,index,field,changed](int v){auto&steps=windows_[active_].steps;if(index<int(steps.size())){steps[index].*field=v;changed();}});};
        auto real=[&](QString title,double sv_preprocessing_step::*field,double mn,double mx){auto*w=new QDoubleSpinBox;w->setRange(mn,mx);w->setDecimals(3);w->setValue(step.*field);parameterForm_->addRow(title,w);connect(w,QOverload<double>::of(&QDoubleSpinBox::valueChanged),this,[this,index,field,changed](double v){auto&steps=windows_[active_].steps;if(index<int(steps.size())){steps[index].*field=v;changed();}});};
        auto boolean=[&](QString title,bool sv_preprocessing_step::*field){auto*w=new QCheckBox;w->setChecked(step.*field);parameterForm_->addRow(title,w);connect(w,&QCheckBox::toggled,this,[this,index,field,changed](bool v){auto&steps=windows_[active_].steps;if(index<int(steps.size())){steps[index].*field=v;changed();}});};
        auto choice=[&](QString title,int sv_preprocessing_step::*field,QStringList names,QList<int>values){auto*w=new QComboBox;for(int i=0;i<names.size();++i)w->addItem(names[i],values[i]);int selected=values.indexOf(step.*field);w->setCurrentIndex(selected<0?0:selected);parameterForm_->addRow(title,w);connect(w,QOverload<int>::of(&QComboBox::currentIndexChanged),this,[this,index,field,w,changed](int v){auto&steps=windows_[active_].steps;if(index<int(steps.size())){steps[index].*field=w->itemData(v).toInt();changed();}});};
        Op op=step.op;
        if(op==Op::Manual){integer("Min threshold",&sv_preprocessing_step::min_thresh,0,255);integer("Max threshold",&sv_preprocessing_step::max_thresh,0,255);boolean("Invert selected range",&sv_preprocessing_step::part_dark);}
        if(op==Op::Otsu)boolean("Part Dark",&sv_preprocessing_step::part_dark);
        if(op==Op::ColorThreshold){choice("Color Space",&sv_preprocessing_step::color_space,{"BGR","HSV"},{0,1});boolean("Inverse mask",&sv_preprocessing_step::part_dark);for(int c=0;c<3;++c)for(int b=0;b<2;++b){auto*w=new QSpinBox;w->setRange(0,255);w->setValue(int(b?step.color_max[c]:step.color_min[c]));parameterForm_->addRow(QString("%1 channel %2").arg(b?"Maximum":"Minimum").arg(c),w);connect(w,QOverload<int>::of(&QSpinBox::valueChanged),this,[this,index,c,b,changed](int v){auto&st=windows_[active_].steps[index];if(b)st.color_max[c]=v;else st.color_min[c]=v;changed();});}}
        auto morph=(int(op)>=20&&int(op)<=27);
        if(morph){integer("Kernel (odd)",&sv_preprocessing_step::kernel_size,1,99);choice("Shape",&sv_preprocessing_step::kernel_shape,{"Rectangle","Ellipse","Cross"},{0,1,2});integer("Iterations",&sv_preprocessing_step::iterations,1,30);}
        if(op==Op::Gaussian){integer("Kernel (odd)",&sv_preprocessing_step::kernel_size,1,99);real("Sigma",&sv_preprocessing_step::sigma,0,100);}
        if(op==Op::Median)integer("Kernel (odd)",&sv_preprocessing_step::kernel_size,3,99);
        if(op==Op::Sharpen||op==Op::EdgeEnhance)real("Strength",&sv_preprocessing_step::strength,0,15);
        if(op==Op::SobelX||op==Op::SobelY||op==Op::Laplacian)integer("Kernel (odd)",&sv_preprocessing_step::kernel_size,3,7);
        if(op==Op::Canny){real("Low threshold",&sv_preprocessing_step::threshold1,0,1000);real("High threshold",&sv_preprocessing_step::threshold2,0,1000);}
        if(op==Op::ComponentSize){integer("Minimum component area (px)",&sv_preprocessing_step::component_min_area,0,100000000);integer("Maximum component area (px, 0=off)",&sv_preprocessing_step::component_max_area,0,100000000);choice("Connectivity",&sv_preprocessing_step::component_connectivity,{"4-connected","8-connected"},{4,8});boolean("Foreground is black",&sv_preprocessing_step::component_invert);parameterForm_->addRow(new QLabel("Apply after thresholding; removes components by pixel area."));}
        if(op==Op::Normalize){real("Output min",&sv_preprocessing_step::norm_low,0,255);real("Output max",&sv_preprocessing_step::norm_high,0,255);}
        if(op==Op::CLAHE){real("Clip limit",&sv_preprocessing_step::clip_limit,0.1,100);integer("Tile size",&sv_preprocessing_step::tile_size,1,64);}
        if(op==Op::HistStretch){real("Low percentile",&sv_preprocessing_step::stretch_low_percent,0,100);real("High percentile",&sv_preprocessing_step::stretch_high_percent,0,100);}
        if(op==Op::ExtractColorPlane)choice("Color channel",&sv_preprocessing_step::color_channel,{"Blue","Green","Red"},{0,1,2});
        if(op==Op::Mirror)choice("Flip direction",&sv_preprocessing_step::flip_code,{"Horizontal","Vertical","Both"},{1,0,-1});
        if(op==Op::Rotate){real("Angle in degrees",&sv_preprocessing_step::angle_deg,-360,360);real("Scale",&sv_preprocessing_step::scale,0.01,10);}
        if(op==Op::CropROI){for(int axis=0;axis<4;++axis){auto*w=new QSpinBox;w->setRange(0,100000);w->setValue(axis==0?step.crop.x:axis==1?step.crop.y:axis==2?step.crop.width:step.crop.height);parameterForm_->addRow(QStringList{"X","Y","Width","Height"}.at(axis),w);connect(w,QOverload<int>::of(&QSpinBox::valueChanged),this,[this,index,axis,changed](int v){auto&r=windows_[active_].steps[index].crop;if(axis==0)r.x=v;else if(axis==1)r.y=v;else if(axis==2)r.width=v;else r.height=v;changed();});}}
        if(op==Op::Affine||op==Op::Perspective){int rows=op==Op::Affine?2:3;for(int r=0;r<rows;++r)for(int c=0;c<3;++c){auto*w=new QDoubleSpinBox;w->setDecimals(4);w->setRange(-100000,100000);w->setValue(op==Op::Affine?step.affine(r,c):step.perspective(r,c));parameterForm_->addRow(QString("M(%1,%2)").arg(r).arg(c),w);connect(w,QOverload<double>::of(&QDoubleSpinBox::valueChanged),this,[this,index,op,r,c,changed](double v){auto&step=windows_[active_].steps[index];if(op==Op::Affine)step.affine(r,c)=v;else step.perspective(r,c)=v;changed();});}}
        if(op==Op::BGR2Gray||op==Op::HistEqualize||op==Op::GrayNormalize8||op==Op::AutoCanny)parameterForm_->addRow(new QLabel("No parameters"));
    }
    void processROI(bool preserveZoom=true){
        if(!rawPreview_)return;
        const auto clearPreviews=[this](const QString& message){
            preview_.release();
            rawPreview_->showImage(cv::Mat());
            outPreview_->showImage(cv::Mat());
            pipelineStatus_->setText(message);
        };
        if(original_.empty()){
            clearPreviews("Assigned image source is missing");
            return;
        }
        const auto& window=windows_[active_];
        const int index=prepRoiCombo_->currentIndex();
        if(index<0||index>=window.rois.size()){
            clearPreviews("Add an ROI in ROI Selection");
            return;
        }
        const auto& roi=window.rois[index];
        const cv::Rect crop=roiCropBox(roi,original_.size());
        if(crop.empty()){
            clearPreviews("Invalid ROI");
            return;
        }
        const cv::Mat mask=roiMask(original_.size(),roi);
        const cv::Rect visible=cv::boundingRect(mask(crop));
        if(visible.empty()){
            clearPreviews("Invalid ROI");
            return;
        }
        // Keep the pipeline input and coordinates identical to roiImage().
        cv::Mat region=cv::Mat::zeros(crop.size(),original_.type());
        original_(crop).copyTo(region,mask(crop));
        rawPreview_->showImage(region(visible),preserveZoom);

        std::string error;
        QElapsedTimer watch;
        watch.start();
        if(!run_pipeline(region,window.steps,preview_,error)||preview_.empty()){
            preview_.release();
            outPreview_->showImage(cv::Mat());
            pipelineStatus_->setText(error.empty()?"No processed output":QString::fromStdString(error).left(170));
            return;
        }
        const auto changesGeometry=[](const sv_preprocessing_step& step){
            if(!step.enabled)return false;
            return step.op==Op::Mirror||step.op==Op::Rotate||step.op==Op::CropROI||
                   step.op==Op::Affine||step.op==Op::Perspective;
        };
        // A transformed output needs its own coordinate frame.
        const bool sameGeometry=preview_.size()==region.size()&&
            std::none_of(window.steps.begin(),window.steps.end(),changesGeometry);
        const cv::Mat output=sameGeometry?preview_(visible):preview_;
        outPreview_->showImage(output,preserveZoom);
        pipelineStatus_->setText(QString("%1×%2 → %3×%4 | %5 ms | %6 stages")
            .arg(visible.width).arg(visible.height).arg(output.cols).arg(output.rows)
            .arg(watch.elapsed()).arg(window.steps.size()));
    }

    void addInspectionPreviewToolbar(QVBoxLayout* layout,ImageView* view,const QString& title){
        auto* bar=new QHBoxLayout;
        layout->addLayout(bar);
        auto* heading=new QLabel(title);
        heading->setStyleSheet("font-weight: 600;");
        bar->addWidget(heading,1);

        auto* zoomOut=new QToolButton;
        zoomOut->setText("−");
        zoomOut->setToolTip("Zoom out");
        bar->addWidget(zoomOut);
        connect(zoomOut,&QToolButton::clicked,view,[view]{view->zoom(1.0/1.2);});

        auto* zoomIn=new QToolButton;
        zoomIn->setText("+");
        zoomIn->setToolTip("Zoom in");
        bar->addWidget(zoomIn);
        connect(zoomIn,&QToolButton::clicked,view,[view]{view->zoom(1.2);});

        auto* fit=new QToolButton;
        fit->setText("Fit");
        fit->setToolTip("Fit the preview");
        bar->addWidget(fit);
        connect(fit,&QToolButton::clicked,view,&ImageView::fitImage);

        view->setMinimumSize(S(250),S(200));
        view->setFrameShape(QFrame::NoFrame);
        view->setBackgroundBrush(QColor("#e9eef4"));
        view->setDragMode(QGraphicsView::ScrollHandDrag);
        view->setTransformationAnchor(QGraphicsView::AnchorUnderMouse);
        view->setToolTip("Scroll to zoom and drag the background to pan.");
    }

    void makeDetection(){
        QVBoxLayout*root;pageWidget(root);
        auto*title=new QLabel("Detection and Relationships — Configure Inspection Block");title->setObjectName("PageTitle");root->addWidget(title);
        detectionTabs_=new QTabWidget;root->addWidget(detectionTabs_,1);auto*featurePage=new QWidget;auto*v=new QVBoxLayout(featurePage);detectionTabs_->addTab(featurePage,"Detection Features");
        auto*sel=new QHBoxLayout;v->addLayout(sel);
        sel->addWidget(new QLabel("Inspection Window:"));detWindow_=new QComboBox;detWindow_->setEnabled(false);sel->addWidget(detWindow_);
        sel->addWidget(new QLabel("ROI:"));detRoi_=new QComboBox;sel->addWidget(detRoi_);sel->addStretch();
        // Splitter, so the columns can be dragged wider or narrower; the
        // detection image takes all extra width by default.
        auto*body=new QSplitter(Qt::Horizontal);body->setChildrenCollapsible(false);v->addWidget(body,1);
        auto* sidebar=new QTabWidget;
        sidebar->setDocumentMode(true);
        sidebar->setMinimumWidth(S(290));
        sidebar->setMaximumWidth(S(520));
        body->addWidget(sidebar);

        auto* catalogLayout=new QVBoxLayout;
        sidebar->addTab(panel(catalogLayout),"Add Features");
        detSearch_=new QLineEdit;detSearch_->setPlaceholderText("Search detection, measurement, deep learning, OCR, code...");catalogLayout->addWidget(detSearch_);
        detCategory_=new QComboBox;detCategory_->addItems({"All","Existence","Measurement","Deep Learning","OCR","Code","Others"});catalogLayout->addWidget(detCategory_);
        detCatalog_=new QListWidget;catalogLayout->addWidget(detCatalog_,1);
        auto*add=btn("+ Add Selected Feature",true);catalogLayout->addWidget(add);
        auto* middleLayout=new QVBoxLayout;
        const int configureTab=sidebar->addTab(panel(middleLayout),"Configure");
        middleLayout->setSpacing(S(9));
        middleLayout->addWidget(new QLabel("Added Detection Features"));detAdded_=new QListWidget;detAdded_->setSelectionMode(QAbstractItemView::ExtendedSelection);detAdded_->setMinimumHeight(S(55));detAdded_->setMaximumHeight(S(140));middleLayout->addWidget(detAdded_,1);
        auto*createRel=btn("Create Relationship");createRel->setToolTip("Create relationships from the selected detection features.");
        auto*actions=new QHBoxLayout;middleLayout->addLayout(actions);
        auto*up=btn("▲");auto*down=btn("▼");auto*remove=btn("Delete");up->setToolTip("Move feature up");
        down->setToolTip("Move feature down");
        up->setMaximumWidth(S(42));down->setMaximumWidth(S(42));
        actions->addWidget(up);actions->addWidget(down);actions->addWidget(remove);
        auto*openWin=btn(QString::fromUtf8("Open \u29C9"));openWin->setToolTip("Open the selected feature in its own window, with a bigger image.\nDouble-clicking a feature does the same.");
        connect(openWin,&QPushButton::clicked,this,[this]{openToolWindow();});
        // Second row: the sidebar is narrow, five buttons in one row get cut off.
        auto*actions2=new QHBoxLayout;middleLayout->addLayout(actions2);actions2->addWidget(openWin,1);actions2->addWidget(createRel,1);
        detParamBox_=new QWidget;{auto*pb=new QVBoxLayout(detParamBox_);pb->setContentsMargins(0,0,0,0);
         pb->addWidget(new QLabel("Selected Feature Parameters"));auto*scroll=new QScrollArea;scroll->setWidgetResizable(true);auto*paramWidget=new QWidget;detParams_=new QFormLayout(paramWidget);scroll->setWidget(paramWidget);pb->addWidget(scroll,1);
         detParamFooter_=new QWidget;auto*fl=new QHBoxLayout(detParamFooter_);fl->setContentsMargins(0,S(4),0,0);pb->addWidget(detParamFooter_);}
        middleLayout->addWidget(detParamBox_,4);detMiddleLayout_=middleLayout;detBody_=body;
        auto*rightLayout=new QVBoxLayout;detRightPanel_=panel(rightLayout);body->addWidget(detRightPanel_);
        body->setStretchFactor(0,0);
        body->setStretchFactor(1,1);
        body->setSizes({S(335),S(1200)});
        detLineView_=new ImageView;
        addInspectionPreviewToolbar(rightLayout,detLineView_,"Detection Preview");
        detLineView_->setToolTip("Scroll to zoom. Drag the background to pan, or drag ROI handles to edit.");
        detLineView_->setViewportUpdateMode(QGraphicsView::FullViewportUpdate);
        // Second splitter: drag the border between the image and the info panel.
        auto*imageAndInfo=new QSplitter(Qt::Horizontal);imageAndInfo->setChildrenCollapsible(false);
        rightLayout->addWidget(imageAndInfo,1);
        imageAndInfo->addWidget(detLineView_);
        auto*infoPanel=new QFrame;
        infoPanel->setMinimumWidth(S(200));infoPanel->setMaximumWidth(S(480));
        auto*infoLayout=new QVBoxLayout(infoPanel);
        // Header: title + minimize / maximize icons. Minimized, the panel folds
        // to a thin "Info" strip at the edge; maximized, the table gets most of
        // the width. Works the same in a feature's own window.
        auto*infoHead=new QHBoxLayout;infoHead->setSpacing(S(2));infoLayout->addLayout(infoHead);
        auto*infoTitle=new QLabel("Info / Measurements");infoTitle->setStyleSheet("font-weight:700;");infoTitle->setToolTip("Available Info / Measurements for the selected feature");infoHead->addWidget(infoTitle,1);
        auto*scaleRow=new QHBoxLayout;scaleRow->setSpacing(S(4));
        auto* scaleLabel=new QLabel("mm / px");scaleLabel->setToolTip("Millimetres per pixel for the selected feature. Empty = pixels only.");
        scaleRow->addWidget(scaleLabel);
        featureScaleEdit_=new QLineEdit;
        featureScaleEdit_->setEnabled(false);
        featureScaleEdit_->setAccessibleName("Millimeters per pixel");
        featureScaleEdit_->setFixedWidth(S(86));
        auto* validator=new QDoubleValidator(featureScaleEdit_);
        validator->setBottom(0.0);
        validator->setLocale(QLocale::c());
        featureScaleEdit_->setValidator(validator);
        scaleLabel->setBuddy(featureScaleEdit_);
        scaleRow->addWidget(featureScaleEdit_);scaleRow->addStretch();
        connect(featureScaleEdit_,&QLineEdit::textEdited,this,[this](const QString& text){
            auto* feature=selectedScaleFeature();
            if(!feature||feature->instanceId!=scaleEditorFeatureId_)return;
            bool ok=false;
            const double scale=QLocale::c().toDouble(text,&ok);
            if(!text.isEmpty()&&(!featureScaleEdit_->hasAcceptableInput()||
                                 !ok||!std::isfinite(scale)||scale<0))return;
            feature->mmPerPixel=text.isEmpty()?0.0:scale;
            updateMeasurementRows();
        });
        connect(featureScaleEdit_,&QLineEdit::editingFinished,this,[this]{
            if(!featureScaleEdit_->hasFocus())syncFeatureScaleEditor();
        });
        auto*infoMax=new QToolButton;infoMax->setAutoRaise(true);infoMax->setIconSize(QSize(S(20),S(20)));infoMax->setIcon(panelIcon(1));infoMax->setToolTip("Maximize the info panel");infoMax->setCursor(Qt::PointingHandCursor);
        auto*infoMin=new QToolButton;infoMin->setAutoRaise(true);infoMin->setIconSize(QSize(S(20),S(20)));infoMin->setIcon(panelIcon(0));infoMin->setToolTip("Minimize the info panel");infoMin->setCursor(Qt::PointingHandCursor);
        infoHead->addWidget(infoMax,0,Qt::AlignTop);infoHead->addWidget(infoMin,0,Qt::AlignTop);infoLayout->addLayout(scaleRow);
        auto*infoHelp=new QLabel("Tick to display a measurement. Each detection has its own selection.");infoHelp->setWordWrap(true);infoLayout->addWidget(infoHelp);
        measurementTable_=new QTableWidget(0,6);
        measurementTable_->setHorizontalHeaderLabels({"Show","Measurement","Value / px","mm / mm²","Min","Max"});
        measurementTable_->horizontalHeader()->setSectionResizeMode(0,QHeaderView::Fixed);
        measurementTable_->setColumnWidth(0,S(49));
        measurementTable_->horizontalHeader()->setSectionResizeMode(1,QHeaderView::Stretch);
        measurementTable_->horizontalHeader()->setSectionResizeMode(2,QHeaderView::ResizeToContents);
        measurementTable_->horizontalHeader()->setSectionResizeMode(3,QHeaderView::ResizeToContents);
        for (int column : {4, 5}) {
            measurementTable_->horizontalHeader()->setSectionResizeMode(column, QHeaderView::Interactive);
            measurementTable_->setColumnWidth(column, S(65));
            measurementTable_->hideColumn(column);
        }
        measurementTable_->verticalHeader()->hide();measurementTable_->setAlternatingRowColors(true);
        measurementTable_->setSelectionMode(QAbstractItemView::NoSelection);
        measurementTable_->setEditTriggers(QAbstractItemView::NoEditTriggers);
        infoLayout->addWidget(measurementTable_,1);
        imageAndInfo->addWidget(infoPanel);
        auto*infoStrip=new QToolButton;infoStrip->setIcon(panelIcon(2));infoStrip->setIconSize(QSize(S(20),S(20)));infoStrip->setText("Info");
        infoStrip->setToolButtonStyle(Qt::ToolButtonTextUnderIcon);infoStrip->setToolTip("Show the info panel");infoStrip->setCursor(Qt::PointingHandCursor);
        infoStrip->setFixedWidth(S(46));infoStrip->setSizePolicy(QSizePolicy::Fixed,QSizePolicy::Expanding);
        infoStrip->setStyleSheet("QToolButton{border:1px solid palette(mid);border-radius:4px;padding-top:8px;}QToolButton:hover{background:palette(midlight);}");
        imageAndInfo->addWidget(infoStrip);infoStrip->hide();
        imageAndInfo->setStretchFactor(0,1);imageAndInfo->setStretchFactor(1,0);imageAndInfo->setStretchFactor(2,0);
        imageAndInfo->setSizes({S(1000),S(230),S(46)});
        {   auto normal=[=]{infoPanel->setMaximumWidth(S(480));infoMax->setIcon(panelIcon(1));infoMax->setToolTip("Maximize the info panel");
                const int w=imageAndInfo->width();imageAndInfo->setSizes({std::max(S(300),w-S(250)),S(250),S(46)});};
            connect(infoMin,&QToolButton::clicked,this,[=]{infoPanel->hide();infoStrip->show();if(detLineView_)QTimer::singleShot(0,this,[this]{detLineView_->fitImage();});});
            connect(infoStrip,&QToolButton::clicked,this,[=]{infoStrip->hide();infoPanel->show();normal();if(detLineView_)QTimer::singleShot(0,this,[this]{detLineView_->fitImage();});});
            connect(infoMax,&QToolButton::clicked,this,[=]{
                if(infoPanel->maximumWidth()>S(480)){normal();}
                else{infoPanel->setMaximumWidth(QWIDGETSIZE_MAX);infoMax->setIcon(panelIcon(3));infoMax->setToolTip("Restore the info panel");
                    const int w=imageAndInfo->width();imageAndInfo->setSizes({w*35/100,w*65/100,S(46)});}
                if(detLineView_)QTimer::singleShot(0,this,[this]{detLineView_->fitImage();});});
        }
        connect(measurementTable_,&QTableWidget::itemChanged,this,[this](QTableWidgetItem* item){
            if (!item || !detAdded_) return;
            if (item->column() >= 4) {
                const int row = detAdded_->currentRow();
                auto& features = windows_[active_].detections;
                if (row < 0 || row >= features.size() || features[row].name != "Thread Points") return;
                const QString key = item->data(Qt::UserRole).toString();
                if (key.isEmpty()) return;
                const QString input = item->text().trimmed();
                bool ok = false;
                const double value = input.toDouble(&ok);
                auto& limits = features[row].threadLimits;
                if (input.isEmpty()) limits.remove(key);
                else if (ok && std::isfinite(value) && value >= 0) limits.insert(key, value);
                const QSignalBlocker blocker(measurementTable_);
                const auto saved = limits.value(key);
                item->setText(saved.isDouble() ? QString::number(saved.toDouble(), 'g', 15) : QString());
                detLineTimer_->start();
                return;
            }
            if (item->column() != 0) return;
            {   // Fixture rows belong to the window's fixture, not to a feature.
                const QString id=item->data(Qt::UserRole).toString();
                if(id.startsWith("fixture_")){auto&s=windows_[active_].fixture.visibleInfo;
                    if(item->checkState()==Qt::Checked)s.insert(id);else s.remove(id);updateMeasurementRows();return;}
            }
            int selected=detAdded_->currentRow();
            if(selected<0||selected>=windows_[active_].detections.size())return;
            const QString id=item->data(Qt::UserRole).toString();
            if(id.isEmpty())return;
            auto& feature = windows_[active_].detections[selected];
            auto& selection = feature.visibleMeasurements;
            if(item->checkState()==Qt::Checked)selection.insert(id);else selection.remove(id);
            updateMeasurementRows();
            if (feature.name == "Thread Points") detLineTimer_->start();
        });
        detLineResult_=new QLabel("Add and select Line Existence to calibrate the line search.");detLineResult_->setWordWrap(true);rightLayout->addWidget(detLineResult_);
        detLineTimer_=new QTimer(this);detLineTimer_->setSingleShot(true);detLineTimer_->setInterval(130);
        connect(detLineTimer_,&QTimer::timeout,this,[this]{refreshDetectionPreview();});
        detStatus_=new QLabel("Choose a feature on the left, then click + Add Selected Feature.");detStatus_->setWordWrap(true);rightLayout->addWidget(detStatus_);
        auto*bottom=new QHBoxLayout;v->addLayout(bottom);bottom->addStretch();auto*save=btn("Save Project",true);bottom->addWidget(save);
        connect(save,&QPushButton::clicked,this,[this]{saveProject();});
        connect(detWindow_,QOverload<int>::of(&QComboBox::currentIndexChanged),this,[this](int i){if(i<0||i>=windows_.size())return;active_=i;refreshDetectionPage();});
        connect(detRoi_,QOverload<int>::of(&QComboBox::currentIndexChanged),this,[this](int index){
            if(syncingDetectionSelection_ || index<0) return;
            int selected=detAdded_->currentRow();
            if(selected<0 || selected>=windows_[active_].detections.size())return;
            auto &f=windows_[active_].detections[selected];
            if(isCalibration(f))return; // Calibration has no ROI; keep the selector for the next feature.
            if(f.roiLocked){syncSelectedDetectionRoi();lockedRoiPoke();return;}
            int newId=detRoi_->itemData(index).toInt();
            if(f.roiId!=newId){
                f.roiId=newId;
                // Search coordinates are relative to the processed ROI image.
                // Re-initialize geometry for the new source ROI, not another feature.
                f.line.search=cv::RotatedRect(cv::Point2f(-1.f,-1.f),cv::Size2f(0,0),0);
                f.circle.center=cv::Point2f(-1.f,-1.f);
                f.grayRect=cv::Rect();f.grayMasterArea=0;
                f.templateRect=cv::RotatedRect();f.templateMaster=sv_template_match::Master();
                f.threadRect=cv::Rect();f.contourRect=cv::Rect();f.contourMaster.points.clear();f.ocrRect=cv::RotatedRect();f.codeRect=cv::RotatedRect();
                f.colorRect=cv::Rect();f.colorSamples.assign(1,cv::Rect());f.colorMaster.colors.clear();f.colorEdit=0;f.recognitionMaster.labels.clear();f.recognitionNames=QStringList{"Label 1"};f.recognitionCategory=0;f.patchMaster.shields.clear();
                buildDetectionParameters();
                refreshDetectionAdded(selected);
            } else refreshDetectionPreview();
        });
        connect(detCategory_, QOverload<int>::of(&QComboBox::currentIndexChanged), this, [this] {
            const QSignalBlocker blockSearch(detSearch_);
            detSearch_->clear();
            refreshDetectionCatalog();
        });
        connect(detSearch_,&QLineEdit::textChanged,this,[this]{refreshDetectionCatalog();});
        connect(add,&QPushButton::clicked,this,[this,sidebar,configureTab]{
            if(!detCatalog_->currentItem())return;auto*item=detCatalog_->currentItem();
            DetectionFeature f;f.instanceId=nextDetectionId_++;f.name=item->text();f.category=item->data(Qt::UserRole).toString();
            if(isCalibration(f)){
                auto& list=windows_[active_].detections;
                for(int k=0;k<list.size();++k)if(isCalibration(list[k])){refreshDetectionAdded(k);sidebar->setCurrentIndex(configureTab);QMessageBox::information(this,"Calibration","One calibration per block. Edit the existing feature.");return;}
                f.extraParams={0.,0.};list.prepend(f);refreshDetectionAdded(0);sidebar->setCurrentIndex(configureTab);return;
            }
            const auto& rois=windows_[active_].rois;
            if(rois.isEmpty()){
                QMessageBox::information(this,"Detection","Add an ROI on the ROI Selection page before adding this feature.");
                return;
            }
            // Which ROI? One ROI: that one. Several: ask, with a picture of each.
            int idx=rois.size()==1?0:chooseRoiForFeature(f.name,detRoi_->currentIndex());
            if(idx<0||idx>=rois.size())return;   // cancelled: nothing added
            f.roiId=rois[idx].id;
            if(f.name=="Line Existence" && idx>=0){
                cv::Mat region=roiImage(original_,windows_[active_].rois[idx]);cv::Mat processed;std::string err;
                if(!region.empty()&&run_pipeline(region,windows_[active_].steps,processed,err)&&!processed.empty())
                    f.line.search=cv::RotatedRect(cv::Point2f(processed.cols/2.f,processed.rows/2.f),
                         cv::Size2f(std::max(20.f,processed.cols*0.32f),std::max(20.f,processed.rows*0.3f)),0);
            }
            if(f.name=="Circle Existence" && idx>=0){
                cv::Mat region=roiImage(original_,windows_[active_].rois[idx]);cv::Mat processed;std::string err;
                if(!region.empty()&&run_pipeline(region,windows_[active_].steps,processed,err)&&!processed.empty()){
                    double m=std::min(processed.cols,processed.rows);
                    f.circle.center=cv::Point2f(processed.cols/2.f,processed.rows/2.f);
                    f.circle.c1_rad=std::max(4.,m*0.15);f.circle.c2_rad=std::max(8.,m*0.43);
                }
            }
            if(vizcat::supported(f.name)){for(const auto&pm:vizcat::params(f.name))f.extraParams.append(pm.initial);}
            if(f.name=="Gray Area")f.maxValue=99999999;
            if(f.name=="Template Match"){f.minValue=70;f.maxValue=100;}
            if(f.name=="Color Count"){f.minValue=1;f.maxValue=999;}
            if(f.name=="OCR Tool"){f.extraParams=sv_ocr_tool::defaultNumbers();f.textParams=sv_ocr_tool::defaultTexts();}
            if(f.name=="Code Detection"){f.extraParams=sv_code_detection::defaultNumbers();f.textParams=sv_code_detection::defaultTexts();}
            if(sv_deep_learning::Model dm;sv_deep_learning::modelOf(f.name,&dm)){f.extraParams=sv_deep_learning::defaultNumbers(dm);f.textParams=sv_deep_learning::defaultTexts(dm);}
            windows_[active_].detections.append(f);refreshDetectionAdded(windows_[active_].detections.size()-1);
            sidebar->setCurrentIndex(configureTab);
            if(f.name=="OCR Tool")QTimer::singleShot(0,this,[this]{openToolWindow();});   // OCR opens in its own window
        });
        connect(up,&QPushButton::clicked,this,[this]{int i=detAdded_->currentRow();auto&d=windows_[active_].detections;if(i>0&&!isCalibration(d[i])&&!isCalibration(d[i-1])){qSwap(d[i],d[i-1]);refreshDetectionAdded(i-1);}});
        connect(down,&QPushButton::clicked,this,[this]{int i=detAdded_->currentRow();auto&d=windows_[active_].detections;if(i>=0&&i+1<d.size()&&!isCalibration(d[i])&&!isCalibration(d[i+1])){qSwap(d[i],d[i+1]);refreshDetectionAdded(i+1);}});
        connect(remove,&QPushButton::clicked,this,[this]{int i=detAdded_->currentRow();auto&d=windows_[active_].detections;if(i>=0&&i<d.size()){if(d[i].name=="OCR Tool")sv_ocr_tool::forget(d[i].instanceId);if(d[i].name=="Code Detection")sv_code_detection::forget(d[i].instanceId);d.removeAt(i);refreshDetectionAdded(qMin(i,d.size()-1));}});
        connect(detAdded_,&QListWidget::currentRowChanged,this,[this]{
            syncSelectedDetectionRoi();
            buildDetectionParameters();
            refreshDetectionPreview();
        });
        // Clicking an OCR Tool opens it in its own window (not when the click is on
        // its on/off box); double-clicking any feature does the same.
        connect(detAdded_,&QListWidget::itemClicked,this,[this](QListWidgetItem*item){
            const int i=detAdded_->row(item);const auto&d=windows_[active_].detections;
            if(i<0||i>=d.size()||d[i].name!="OCR Tool")return;
            const QPoint at=detAdded_->viewport()->mapFromGlobal(QCursor::pos());
            if(at.x()-detAdded_->visualItemRect(item).left()<S(26))return;
            QTimer::singleShot(0,this,[this]{openToolWindow();});});
        connect(detAdded_,&QListWidget::itemDoubleClicked,this,[this]{QTimer::singleShot(0,this,[this]{openToolWindow();});});
        connect(detAdded_,&QListWidget::itemChanged,this,[this](QListWidgetItem*item){int i=detAdded_->row(item);if(i>=0&&i<windows_[active_].detections.size()){auto& f=windows_[active_].detections[i];f.enabled=item->checkState()==Qt::Checked;if(isCalibration(f))refreshDetectionPreview();}});
        auto*relationPage=new QWidget;auto*relationLayout=new QVBoxLayout(relationPage);makeRelationships(relationLayout);detectionTabs_->addTab(relationPage,"Relationship Matrix");
        connect(detectionTabs_,&QTabWidget::currentChanged,this,[this](int i){if(i==1)refreshRelationshipPage();});
        connect(createRel,&QPushButton::clicked,this,[this]{
            QVector<int> ids;auto&w=windows_[active_];
            for(auto*item:detAdded_->selectedItems()){int i=detAdded_->row(item);if(i>=0&&i<w.detections.size()&&w.detections[i].enabled&&!geometryType(&w.detections[i]).isEmpty())ids.append(w.detections[i].instanceId);else {QMessageBox::warning(this,"Relationship","Select enabled Line, Circle or Contour Existence features only.");return;}}
            if(ids.size()<2){QMessageBox::information(this,"Relationship","Hold Ctrl or Shift to select two or more features in the Added Detection Features list.");return;}
            if(ids.size()>2&&QMessageBox::question(this,"Multiple features",QString("Create %1 independent feature pairs? Configure the measurements for each pair afterwards.").arg(ids.size()*(ids.size()-1)/2))!=QMessageBox::Yes)return;
            int first=w.relationships.size();for(int i=0;i<ids.size();++i)for(int j=i+1;j<ids.size();++j){RelationshipPair p;p.id=nextRelationshipId(w);p.aId=ids[i];p.bId=ids[j];w.relationships.append(p);}
            detectionTabs_->setCurrentIndex(1);refreshRelationshipPairs(first);
        });
    }
    void refreshDetectionCatalog(){
        if(!detCatalog_)return;
        static const QPair<QString,QString> features[]={
            {"Measurement","Calibration"},
            {"Existence","Line Existence"},
            {"Existence","Circle Existence"},
            {"Existence","Edge Existence"},
            {"Existence","Spot Existence"},
            {"Existence","Contour Existence"},
            {"Existence","Scratch Detection"},
            {"Measurement","Gray Area"},
            {"Measurement","Template Match"},
            {"Measurement","Contour Match"},
            {"Measurement","Thread Points"},
            {"Measurement","Color Count"},
            {"Measurement","Color Contrast"},
            {"Measurement","Color Recognition"},
            {"Measurement","Color Measurement"},
            {"Measurement","Color Patch Count"},
            {"OCR","OCR Tool"},
            {"Code","Code Detection"},
            {"Deep Learning","Segmentation"},
            {"Deep Learning","Classification"},
            {"Deep Learning","Anomaly Detection"}
        };
        detCatalog_->clear();QString category=detCategory_->currentText(),text=detSearch_->text().trimmed();
        for(const auto&f:features){if(category!="All"&&category!=f.first)continue;if(!text.isEmpty()&&!f.second.contains(text,Qt::CaseInsensitive)&&!f.first.contains(text,Qt::CaseInsensitive))continue;auto*item=new QListWidgetItem(f.second);item->setData(Qt::UserRole,f.first);detCatalog_->addItem(item);}
        if(detCatalog_->count()>0)detCatalog_->setCurrentRow(0);
        if(detAdded_)for(int i=0;i<detAdded_->count();++i)detAdded_->item(i)->setHidden(!text.isEmpty()&&!detAdded_->item(i)->text().contains(text,Qt::CaseInsensitive));
    }
    void refreshDetectionPage(){
        if(!detWindow_)return;useBlockImage();
        if(detectionTabs_)detectionTabs_->setCurrentIndex(0);
        {QSignalBlocker b(detWindow_);detWindow_->clear();for(const auto&w:windows_)detWindow_->addItem(w.name);detWindow_->setCurrentIndex(active_);}
        {QSignalBlocker b(detRoi_);detRoi_->clear();for(const auto&r:windows_[active_].rois)detRoi_->addItem(QString("ROI %1").arg(r.id),r.id);}
        refreshDetectionCatalog();refreshDetectionAdded();
    }
    void syncSelectedDetectionRoi(){
        if(!detRoi_ || !detAdded_)return;
        int selected=detAdded_->currentRow();
        auto& detections=windows_[active_].detections;
        QSignalBlocker blocker(detRoi_);
        if(selected<0 || selected>=detections.size() || isCalibration(detections[selected])){
            // Whole-block calibration must not clear the currently selected ROI.
            if(detRoi_->currentIndex()<0 && detRoi_->count()>0)detRoi_->setCurrentIndex(0);
            return;
        }
        auto& f=detections[selected];
        int index=detRoi_->findData(f.roiId);
        // Repair the unassigned ROI 0 created by the previous calibration UI
        // only when there is exactly one possible ROI. Otherwise require selection.
        if(index<0 && f.roiId==0 && detRoi_->count()==1){
            index=0;f.roiId=detRoi_->itemData(index).toInt();
            f.line.search=cv::RotatedRect(cv::Point2f(-1.f,-1.f),cv::Size2f(0,0),0);
            f.circle.center=cv::Point2f(-1.f,-1.f);
            detAdded_->item(selected)->setText(detectionDisplayName(f));
        }
        detRoi_->setCurrentIndex(index);
    }
    QString detectionDisplayName(const DetectionFeature&f) const {
        if(isCalibration(f))return QString("Calibration #%1 | Whole block").arg(f.instanceId);
        return QString("%1 #%2  |  ROI %3%4").arg(f.name).arg(f.instanceId).arg(f.roiId).arg(f.roiLocked?QString::fromUtf8("  \u2714 fixed"):QString());
    }
    void refreshDetectionAdded(int selected=0){
        if(!detAdded_)return;QSignalBlocker block(detAdded_);detAdded_->clear();
        const auto&list=windows_[active_].detections;
        for(const auto&f:list){auto*item=new QListWidgetItem(detectionDisplayName(f));item->setFlags(item->flags()|Qt::ItemIsUserCheckable);item->setCheckState(f.enabled?Qt::Checked:Qt::Unchecked);detAdded_->addItem(item);}
        if(!list.isEmpty())detAdded_->setCurrentRow(qBound(0,selected,list.size()-1));
        syncSelectedDetectionRoi();buildDetectionParameters();refreshDetectionPreview();
    }
    void buildDetectionParameters(){
        clearForm(detParams_);
        ocrTeachActive_=false;ocrTeach_=OcrTeachUi();   // the OCR panel's widgets were just deleted
        int i=detAdded_->currentRow();auto&d=windows_[active_].detections;if(i<0||i>=d.size())return;
        auto*name=new QLabel(d[i].name);name->setWordWrap(true);detParams_->addRow("Feature",name);
        if(isCalibration(d[i])){
            auto& f=d[i];
            if(f.name!="Calibration"){f.name="Calibration";f.extraParams={1.,windows_[active_].pixelToMm};}
            while(f.extraParams.size()<2)f.extraParams.append(0.);
            auto* px=new QDoubleSpinBox;auto* mm=new QDoubleSpinBox;
            for(auto* spin:{px,mm}){spin->setDecimals(8);spin->setRange(0.,1e9);spin->setKeyboardTracking(false);}
            px->setValue(f.extraParams[0]);mm->setValue(f.extraParams[1]);
            detParams_->addRow("Measured length (px)",px);detParams_->addRow("Known length (mm)",mm);
            auto* ratio=new QLabel;ratio->setWordWrap(true);detParams_->addRow("Scale (mm/px)",ratio);
            auto update=[this,i,px,mm,ratio]{auto& list=windows_[active_].detections;if(i>=list.size()||!isCalibration(list[i]))return;
                list[i].extraParams={px->value(),mm->value()};double k=calibrationScale(windows_[active_]);
                ratio->setText(k>0?QString::number(k,'g',12):"Inactive / enter two positive lengths");refreshDetectionPreview();};
            connect(px,QOverload<double>::of(&QDoubleSpinBox::valueChanged),this,[update](double){update();});
            connect(mm,QOverload<double>::of(&QDoubleSpinBox::valueChanged),this,[update](double){update();});
            auto* hint=new QLabel("Measure a known reference at the same camera, focus and magnification. Example: 1000 px = 10 mm. Applies to this entire block. Untick or delete Calibration for pixel-only output. Existing inspection tolerances remain in pixels.");hint->setWordWrap(true);detParams_->addRow(hint);
            const double k=calibrationScale(windows_[active_]);ratio->setText(k>0?QString::number(k,'g',12):"Inactive / enter two positive lengths");
        }else{
            auto*roi=new QComboBox;for(const auto&r:windows_[active_].rois)roi->addItem(QString("ROI %1").arg(r.id),r.id);int idx=roi->findData(d[i].roiId);roi->setCurrentIndex(idx);
            // ROI combo with the "Fix ROI" icon beside it: an ROI square with a tick.
            auto*fix=new QToolButton;fix->setCheckable(true);fix->setChecked(d[i].roiLocked);fix->setAutoRaise(true);
            fix->setIconSize(QSize(S(22),S(22)));fix->setIcon(roiFixIcon(d[i].roiLocked));fix->setCursor(Qt::PointingHandCursor);
            fix->setToolTip(d[i].roiLocked?"ROI fixed - it stays where it is. Click to release it.":"Fix ROI - keep this ROI and its box where they are.");
            {auto*row=new QWidget;auto*h=new QHBoxLayout(row);h->setContentsMargins(0,0,0,0);h->setSpacing(S(4));h->addWidget(fix);h->addWidget(roi,1);detParams_->addRow("ROI",row);}
            connect(roi,QOverload<int>::of(&QComboBox::currentIndexChanged),this,[this,i,roi](int index){
                if(index<0||i>=windows_[active_].detections.size())return;
                auto&f=windows_[active_].detections[i];
                int id=roi->currentData().toInt();
                if(f.roiId!=id){
                    f.roiId=id;
                    f.line.search=cv::RotatedRect(cv::Point2f(-1.f,-1.f),cv::Size2f(0,0),0);
                    f.circle.center=cv::Point2f(-1.f,-1.f);
                    f.grayRect=cv::Rect();f.grayMasterArea=0;
                    f.templateRect=cv::RotatedRect();f.templateMaster=sv_template_match::Master();
                    f.threadRect=cv::Rect();f.contourRect=cv::Rect();f.contourMaster.points.clear();f.ocrRect=cv::RotatedRect();f.codeRect=cv::RotatedRect();
                    f.colorRect=cv::Rect();f.colorSamples.assign(1,cv::Rect());f.colorMaster.colors.clear();f.colorEdit=0;f.recognitionMaster.labels.clear();f.recognitionNames=QStringList{"Label 1"};f.recognitionCategory=0;f.patchMaster.shields.clear();
                }
                refreshDetectionAdded(i);
            });
            {   // ROI Alignment: one control for every feature. The aligned crop
                // is applied before the pipeline, so no algorithm changes.
                const auto&fx=windows_[active_].fixture;
                auto*align=new QCheckBox("ROI Alignment (follow fixture)");align->setChecked(d[i].roiAlignment);
                align->setEnabled(fx.taught()||d[i].roiAlignment);
                align->setToolTip(fx.taught()?"In Run Mode this feature's ROI moves and rotates with the part located by the window's fixture. Calibrate here on the teach image as usual."
                                             :"Add and teach a Fixture ROI for this window on the ROI Selection page first.");
                detParams_->addRow(align);
                connect(align,&QCheckBox::toggled,this,[this,i](bool v){if(i<windows_[active_].detections.size())windows_[active_].detections[i].roiAlignment=v;});
            }
            // Fix ROI: keeps the ROI choice and the box on the image where they are,
            // so a slip of the mouse cannot move them. Saved with the project.
            roi->setEnabled(!d[i].roiLocked);
            connect(fix,&QToolButton::toggled,this,[this,i,roi,fix](bool v){
                if(i>=windows_[active_].detections.size())return;auto&f=windows_[active_].detections[i];f.roiLocked=v;roi->setEnabled(!v);
                fix->setIcon(roiFixIcon(v));fix->setToolTip(v?"ROI fixed - it stays where it is. Click to release it.":"Fix ROI - keep this ROI and its box where they are.");
                if(auto*it=detAdded_->item(i)){QSignalBlocker b(detAdded_);it->setText(detectionDisplayName(f));}
                if(detStatus_)detStatus_->setText(v?"ROI fixed: it stays where it is. Click the ROI icon again to release it.":"ROI released: drag the box to move it.");
                refreshDetectionPreview();});
            if(d[i].name=="Line Existence") {
                auto addCombo=[&](const QString&label,const QStringList&items,int field){auto*w=new QComboBox;w->addItems(items);auto &a=windows_[active_].detections[i].line;w->setCurrentIndex(field==0?a.direction:a.polarity);detParams_->addRow(label,w);connect(w,QOverload<int>::of(&QComboBox::currentIndexChanged),this,[this,i,field](int v){auto &a=windows_[active_].detections[i].line;if(field==0)a.direction=v;else a.polarity=v;refreshDetectionPreview();});};
                addCombo("Search Direction",{"Left → Right","Right → Left","Top → Bottom","Bottom → Top"},0);
                addCombo("Intensity Transition",{"Black → White","White → Black","Either direction"},1);
                auto addInt=[&](QString label,int ns_sv_line_detection::Args::*member,int lo,int hi){auto*w=new QSpinBox;w->setRange(lo,hi);w->setValue(windows_[active_].detections[i].line.*member);detParams_->addRow(label,w);connect(w,QOverload<int>::of(&QSpinBox::valueChanged),this,[this,i,member](int v){windows_[active_].detections[i].line.*member=v;refreshDetectionPreview();});};
                auto addDouble=[&](QString label,double ns_sv_line_detection::Args::*member,double lo,double hi){auto*w=new QDoubleSpinBox;w->setRange(lo,hi);w->setDecimals(2);w->setValue(windows_[active_].detections[i].line.*member);detParams_->addRow(label,w);connect(w,QOverload<double>::of(&QDoubleSpinBox::valueChanged),this,[this,i,member](double v){windows_[active_].detections[i].line.*member=v;refreshDetectionPreview();});};
                addInt("Sensitivity (1-100)",&ns_sv_line_detection::Args::sensitivity,1,100);
                addDouble("Min Line Rate (%)",&ns_sv_line_detection::Args::line_rate,0,100);
                addInt("Search Line Count",&ns_sv_line_detection::Args::scan_count,2,200);
                addDouble("Max Fit Error (px)",&ns_sv_line_detection::Args::max_fit_error,0.5,40);
                auto*run=btn("Run Line Detection",true);detParams_->addRow(run);connect(run,&QPushButton::clicked,this,[this]{refreshDetectionPreview();});
            } else if(d[i].name=="Circle Existence") {
                auto &a=d[i].circle;
                auto ci=[&](const QString&label,int ns_circle_pa::Args::*member,int lo,int hi){auto*w=new QSpinBox;w->setRange(lo,hi);w->setValue(a.*member);detParams_->addRow(label,w);connect(w,QOverload<int>::of(&QSpinBox::valueChanged),this,[this,i,member](int val){windows_[active_].detections[i].circle.*member=val;refreshDetectionPreview();});};
                auto cd=[&](const QString&label,double ns_circle_pa::Args::*member,double lo,double hi){auto*w=new QDoubleSpinBox;w->setRange(lo,hi);w->setDecimals(2);w->setValue(a.*member);detParams_->addRow(label,w);connect(w,QOverload<double>::of(&QDoubleSpinBox::valueChanged),this,[this,i,member](double val){windows_[active_].detections[i].circle.*member=val;refreshDetectionPreview();});};
                auto cc=[&](const QString&label,QStringList names,int ns_circle_pa::Args::*member){auto*w=new QComboBox;w->addItems(names);w->setCurrentIndex(qBound(0,a.*member,names.size()-1));detParams_->addRow(label,w);connect(w,QOverload<int>::of(&QComboBox::currentIndexChanged),this,[this,i,member](int val){windows_[active_].detections[i].circle.*member=val;refreshDetectionPreview();});};
                cc("Scan direction",{"Inner to Outer","Outer to Inner"},&ns_circle_pa::Args::scan_direction);
                cc("Edge transition",{"Black to White","White to Black"},&ns_circle_pa::Args::edge_polarity);
                cc("Edge selection",{"First","Best (max contrast)","Biggest radius","Smallest radius"},&ns_circle_pa::Args::edge_type);
                cd("Inner radius (px)",&ns_circle_pa::Args::c1_rad,2,10000);
                cd("Outer radius (px)",&ns_circle_pa::Args::c2_rad,3,10000);
                ci("Sensitivity (gray delta)",&ns_circle_pa::Args::sensitivity,1,255);
                ci("Circle rate (%)",&ns_circle_pa::Args::circle_rate,0,100);
                ci("Scan count",&ns_circle_pa::Args::scan_count,36,3600);
                cd("Outlier tolerance (px)",&ns_circle_pa::Args::outlier_tolerance,0.5,100);
                // Min/max diameter were removed with the RANSAC circle fit (circle_pa.h):
                // Circle Existence passes whenever a circle fits. Check the size with the
                // Diameter measurement and a Comparison block instead.
                detParams_->addRow(new QLabel("Drag ring center; cyan outer and magenta inner radii. Red handle changes inner radius."));
            } else if(d[i].name=="OCR Tool") {
                buildOcrToolPanel(i);
            } else if(d[i].name=="Code Detection") {
                buildCodeDetectionPanel(i);
            } else if(sv_deep_learning::Model dm;sv_deep_learning::modelOf(d[i].name,&dm)) {
                buildDeepLearningPanel(i,dm);
            } else if(vizcat::supported(d[i].name)) {
                const auto specs=vizcat::params(d[i].name);
                while(d[i].extraParams.size()<specs.size())d[i].extraParams.append(specs[d[i].extraParams.size()].initial);
                // SIMPLE_DEFECT_PANEL_V1
                const bool simpleScratch=d[i].name=="Scratch Detection";
                const bool contourExistence = d[i].name == "Contour Existence";
                QVector<int> parameterOrder;
                if (contourExistence) parameterOrder = {22, 0, 1, 2, 4, 5, 6, 7, 10, 11, 15, 17, 28, 23, 29};
                else if (d[i].name == "Thread Points") parameterOrder = {1, 2, 3, 4};
                else if(simpleScratch) parameterOrder={25,0,1,2,9,26,28,29,5,6,7,3,16};
                else for(int k=0;k<specs.size();++k)parameterOrder.append(k);
                QHash<int,QWidget*> scratchFields;
                QHash<int, QWidget*> contourFields;
                for(int k:parameterOrder){if(k>=specs.size())continue; const auto spec=specs[k];
                    if(!spec.choices.isEmpty()){
                        auto*cb=new QComboBox;cb->addItems(spec.choices);int ix=spec.values.indexOf(d[i].extraParams[k]);cb->setCurrentIndex(qMax(0,ix));detParams_->addRow(spec.label,cb);if(simpleScratch)scratchFields.insert(k,cb);
                        if (contourExistence) contourFields.insert(k, cb);
                        connect(cb,QOverload<int>::of(&QComboBox::currentIndexChanged),this,[this,i,k,spec](int ix){if(ix>=0&&ix<spec.values.size()){auto&f=windows_[active_].detections[i];if(f.name=="Contour Match"&&k==1&&f.extraParams[k]!=spec.values[ix])f.contourMaster.points.clear();if(f.name=="Color Contrast"&&(k==2||k==3)&&f.extraParams[k]!=spec.values[ix])f.contrastMaster.score=-1;setDetectionParameter(f,k,spec.values[ix]);}refreshDetectionPreview();});
                    }else{
                        auto*spin=new QDoubleSpinBox;spin->setRange(spec.lo,spec.hi);spin->setDecimals(d[i].name=="Color Measurement"&&k>=5?4:2);if(d[i].name=="Color Measurement"&&k>=5)spin->setSingleStep(.01);spin->setValue(d[i].extraParams[k]);detParams_->addRow(spec.label,spin);if(simpleScratch)scratchFields.insert(k,spin);
                        if (contourExistence) {
                            contourFields.insert(k, spin);
                            if (k == 17) spin->setDecimals(0);
                        }
                        connect(spin,QOverload<double>::of(&QDoubleSpinBox::valueChanged),this,[this,i,k](double val){setDetectionParameter(windows_[active_].detections[i],k,val);refreshDetectionPreview();});
                    }
                }
                if(simpleScratch){
                    auto updateScratchFields=[this,i,scratchFields]{
                        const auto& p=windows_[active_].detections[i].extraParams;
                        const int mode=int(p.value(25,0)),shape=int(p.value(0,1));
                        const bool surface=mode==0||mode==4, boundary=mode!=0;
                        const bool fitted=shape==1||shape==2;
                        for(auto it=scratchFields.constBegin();it!=scratchFields.constEnd();++it){
                            const int k=it.key(); bool show=true;
                            if(k==5||k==6||k==7||k==3)show=surface;
                            if(k==6||k==7)show=surface&&int(p.value(5,0))!=3;
                            if(k==1||k==2)show=shape!=0;
                            if(k==26||k==28)show=boundary&&fitted;
                            if(k==29)show=boundary&&shape==2;
                            it.value()->setVisible(show);
                            if(auto*label=detParams_->labelForField(it.value()))label->setVisible(show);
                        }
                    };
                    for(int k:{25,0,5})if(auto* cb=qobject_cast<QComboBox*>(scratchFields.value(k,nullptr)))
                        connect(cb,QOverload<int>::of(&QComboBox::currentIndexChanged),this,[updateScratchFields](int){updateScratchFields();});
                    updateScratchFields();
                }
                if(d[i].name=="Color Patch Count"){
                    auto*number=new QSpinBox;number->setRange(1,8);number->setValue(int(d[i].patchMaster.colors.size()));detParams_->addRow("Number of colours",number);
                    auto*shields=new QSpinBox;shields->setRange(0,4);shields->setValue(int(d[i].patchMaster.shields.size()));detParams_->addRow("Shield polygons",shields);
                    auto*edit=new QComboBox;edit->setObjectName("patchRoiEditor");detParams_->addRow("Edit ROI",edit);
                    auto*category=new QComboBox;detParams_->addRow("Expected category",category);
                    auto fill=[this,i,edit,category]{auto& f=windows_[active_].detections[i];QSignalBlocker a(edit),b(category);edit->clear();category->clear();edit->addItem("Detection area");
                        for(int k=0;k<int(f.patchMaster.colors.size());++k){auto n=patchName(f,k);edit->addItem(n);category->addItem(n);}
                        edit->setCurrentIndex(qBound(0,f.colorEdit,int(f.patchMaster.colors.size())));category->setCurrentIndex(qBound(0,f.recognitionCategory,int(f.patchMaster.colors.size())-1));};
                    fill();
                    connect(edit,QOverload<int>::of(&QComboBox::currentIndexChanged),this,[this,i](int n){if(n>=0){windows_[active_].detections[i].colorEdit=n;refreshDetectionPreview();}});
                    connect(category,QOverload<int>::of(&QComboBox::currentIndexChanged),this,[this,i](int n){if(n>=0){windows_[active_].detections[i].recognitionCategory=n;refreshDetectionPreview();}});
                    connect(number,QOverload<int>::of(&QSpinBox::valueChanged),this,[this,i,fill](int n){auto& f=windows_[active_].detections[i];f.patchMaster.colors.resize(n);f.colorSamples.resize(n);f.colorEdit=qMin(f.colorEdit,n);f.recognitionCategory=qMin(f.recognitionCategory,n-1);fill();refreshDetectionPreview();});
                    connect(shields,QOverload<int>::of(&QSpinBox::valueChanged),this,[this,i](int n){windows_[active_].detections[i].patchMaster.shields.resize(n);refreshDetectionPreview();});
                    auto*settings=btn("Edit Selected Colour Settings",false);detParams_->addRow(settings);
                    connect(settings,&QPushButton::clicked,this,[this,i,fill]{
                        auto& f=windows_[active_].detections[i];int k=f.colorEdit-1;if(k<0||k>=int(f.patchMaster.colors.size())){QMessageBox::information(this,"Colour settings","Select a pink colour sample first.");return;}
                        auto& c=f.patchMaster.colors[k];QDialog dialog(this);dialog.setWindowTitle("Colour settings");QFormLayout form(&dialog);
                        QLineEdit name(patchName(f,k));form.addRow("Colour name",&name);
                        QCheckBox enabled("Enable this HSV range");enabled.setChecked(c.valid);form.addRow(&enabled);
                        auto spin=[&](const QString& label,int value,int max){auto* s=new QSpinBox(&dialog);s->setRange(0,max);s->setValue(value);form.addRow(label,s);return s;};
                        auto* hl=spin("Hue low (wrap allowed)",c.hLow,179);auto* hh=spin("Hue high",c.hHigh,179);
                        auto* sl=spin("Saturation low",c.sLow,255);auto* sh=spin("Saturation high",c.sHigh,255);
                        auto* vl=spin("Value low",c.vLow,255);auto* vh=spin("Value high",c.vHigh,255);
                        auto* hole=spin("Hole fill area (px)",c.hole,100000);auto* area=spin("Patch area (px)",c.area,100000);auto* id=spin("Identify number (0 = off)",c.identify,1000);
                        QDialogButtonBox buttons(QDialogButtonBox::Ok|QDialogButtonBox::Cancel);form.addRow(&buttons);
                        connect(&buttons,&QDialogButtonBox::accepted,&dialog,&QDialog::accept);connect(&buttons,&QDialogButtonBox::rejected,&dialog,&QDialog::reject);
                        if(dialog.exec()!=QDialog::Accepted)return;
                        c.name=name.text().trimmed().toStdString();c.valid=enabled.isChecked();c.hLow=hl->value();c.hHigh=hh->value();c.sLow=sl->value();c.sHigh=sh->value();c.vLow=vl->value();c.vHigh=vh->value();c.hole=hole->value();c.area=area->value();c.identify=id->value();fill();refreshDetectionPreview();
                    });
                    auto*teach=btn("Teach Selected Colour",true);detParams_->addRow(teach);connect(teach,&QPushButton::clicked,this,[this]{refreshDetectionPreview(true);});
                    auto*t=new QLabel("Select a pink sample and teach, or edit its HSV range and name manually. Red shields exclude areas: drag the polygon or its vertices; Shift-click to add a vertex, right-click a vertex to remove it. Global settings override individual blob settings.");t->setWordWrap(true);detParams_->addRow(t);return;
                }
                if(d[i].name=="Color Measurement"){
                    auto*t=new QLabel("Move/resize the orange ROI inside the surface. No teaching required. RGB channels: 0–255. HSV hue: 0–179, S/V: 0–255. HSI hue: 0–360 degrees, S/I: 0–1. Set limits for the selected channel and statistic. Tick extra measurements on the right to show them in Run Mode.");t->setWordWrap(true);detParams_->addRow(t);return;
                }
                if(d[i].name=="Color Recognition"){
                    auto*number=new QSpinBox;number->setRange(1,4);number->setValue(int(d[i].colorSamples.size()));detParams_->addRow("Number of colours",number);
                    auto*edit=new QComboBox;edit->setObjectName("colorCountRoiEditor");detParams_->addRow("Edit ROI",edit);
                    auto*name=new QLineEdit;name->setObjectName("recognitionName");name->setMaxLength(80);detParams_->addRow("Colour name",name);
                    auto*category=new QComboBox;detParams_->addRow("Category (expected colour)",category);
                    auto update=[this,i,edit,name,category]{
                        auto&f=windows_[active_].detections[i];QSignalBlocker b(edit),c(category);
                        edit->clear();edit->addItem("Detection area");category->clear();
                        for(const auto&n:f.recognitionNames){edit->addItem(n);category->addItem(n);}
                        edit->setCurrentIndex(f.colorEdit);category->setCurrentIndex(f.recognitionCategory);
                        name->setEnabled(f.colorEdit>0);name->setText(f.colorEdit>0?f.recognitionNames.value(f.colorEdit-1):QString());
                    };
                    update();
                    connect(edit,QOverload<int>::of(&QComboBox::currentIndexChanged),this,[this,i,update](int index){if(index<0)return;windows_[active_].detections[i].colorEdit=index;update();refreshDetectionPreview();});
                    connect(category,QOverload<int>::of(&QComboBox::currentIndexChanged),this,[this,i](int index){if(index>=0){windows_[active_].detections[i].recognitionCategory=index;refreshDetectionPreview();}});
                    connect(number,QOverload<int>::of(&QSpinBox::valueChanged),this,[this,i,update](int n){
                        auto&f=windows_[active_].detections[i];f.colorSamples.resize(n);f.recognitionMaster.labels.resize(n);
                        while(f.recognitionNames.size()<n)f.recognitionNames.append(QString("Label %1").arg(f.recognitionNames.size()+1));
                        while(f.recognitionNames.size()>n)f.recognitionNames.removeLast();
                        f.colorEdit=qMin(f.colorEdit,n);f.recognitionCategory=qMin(f.recognitionCategory,n-1);update();refreshDetectionPreview();
                    });
                    connect(name,&QLineEdit::editingFinished,this,[this,i,name,update]{
                        auto&f=windows_[active_].detections[i];int k=f.colorEdit-1;if(k<0||k>=f.recognitionNames.size())return;
                        QString n=name->text().trimmed();if(n.isEmpty())n=QString("Label %1").arg(k+1);
                        if(f.recognitionNames[k]!=n){f.recognitionNames[k]=n;update();}
                        detLineTimer_->start();
                    });
                    connect(name,&QLineEdit::textEdited,this,[this,i,edit,category](const QString& text){
                        auto&f=windows_[active_].detections[i];int k=f.colorEdit-1;if(k<0||k>=f.recognitionNames.size())return;
                        QString n=text.trimmed();if(n.isEmpty())n=QString("Label %1").arg(k+1);
                        f.recognitionNames[k]=n;edit->setItemText(k+1,n);category->setItemText(k,n);
                        for(auto*box:detLineView_->items)if(box->roi.id==993+k){box->roiLabel=n;box->update();}
                    });
                    auto*teach=btn("Teach Selected Colour",true);detParams_->addRow(teach);
                    connect(teach,&QPushButton::clicked,this,[this]{refreshDetectionPreview(true);});
                    auto*t=new QLabel("Select a pink ROI, move/resize it onto a clean colour sample, enter its name and teach that colour. Repeat for each label. All active labels must be taught. Use BGR input.");t->setWordWrap(true);detParams_->addRow(t);return;
                }
                if(d[i].name=="Color Contrast"){
                    auto*edit=new QComboBox;edit->setObjectName("colorCountRoiEditor");
                    edit->addItems({"Detection area","Reference colour"});
                    edit->setCurrentIndex(qBound(0,d[i].colorEdit,1));detParams_->addRow("Edit ROI",edit);
                    connect(edit,QOverload<int>::of(&QComboBox::currentIndexChanged),this,[this,i](int n){windows_[active_].detections[i].colorEdit=n;refreshDetectionPreview();});
                    auto*teach=btn("Teach Reference Colour",true);detParams_->addRow(teach);
                    connect(teach,&QPushButton::clicked,this,[this]{refreshDetectionPreview(true);});
                    auto*masterLabel=new QLabel;masterLabel->setObjectName("contrastMasterScore");detParams_->addRow("Master score (%)",masterLabel);
                    auto*t=new QLabel("Move and resize both rectangles independently. Select Edit ROI to bring overlapping boxes to the front. Teach on a good master, then set minimum and maximum score around the master score. Changing either ROI, feature type or brightness requires re-teaching. Preserve colour in Preprocessing; enable brightness for grayscale.");
                    t->setWordWrap(true);detParams_->addRow(t);return;
                }
                if(d[i].name=="Color Count"){
                    auto*number=new QSpinBox;number->setRange(1,16);number->setValue(int(d[i].colorSamples.size()));
                    detParams_->addRow("Number of colour samples",number);
                    auto*edit=new QComboBox;edit->setObjectName("colorCountRoiEditor");
                    auto fillEditor=[edit](int n,int selected){QSignalBlocker guard(edit);edit->clear();edit->addItem("Detection area");for(int j=1;j<=n;++j)edit->addItem(QString("Colour sample %1").arg(j));edit->setCurrentIndex(qBound(0,selected,n));};
                    fillEditor(number->value(),d[i].colorEdit);detParams_->addRow("Edit ROI",edit);
                    connect(edit,QOverload<int>::of(&QComboBox::currentIndexChanged),this,[this,i](int n){if(n>=0)windows_[active_].detections[i].colorEdit=n;refreshDetectionPreview();});
                    connect(number,QOverload<int>::of(&QSpinBox::valueChanged),this,[this,i,fillEditor](int n){
                        auto&f=windows_[active_].detections[i];f.colorSamples.resize(n);f.colorMaster.colors.clear();
                        f.colorEdit=qMin(f.colorEdit,n);fillEditor(n,f.colorEdit);refreshDetectionPreview();
                    });
                    auto limit=[&](QString label,bool upper){
                        auto*s=new QSpinBox;s->setRange(0,99999999);s->setValue(int(upper?d[i].maxValue:d[i].minValue));detParams_->addRow(label,s);
                        connect(s,QOverload<int>::of(&QSpinBox::valueChanged),this,[this,i,upper](int value){auto&f=windows_[active_].detections[i];if(upper)f.maxValue=value;else f.minValue=value;refreshDetectionPreview();});
                    };
                    limit("Minimum count",false);limit("Maximum count",true);
                    auto*teach=btn("Teach Colours",true);detParams_->addRow(teach);
                    connect(teach,&QPushButton::clicked,this,[this]{refreshDetectionPreview(true);});
                    auto*t=new QLabel("Click and drag any pink colour sample or the orange detection area. Select a box to resize with its handles. Edit ROI is also available for overlapping boxes. Teach all samples after positioning. Preserve BGR colour in Preprocessing.");
                    t->setWordWrap(true);detParams_->addRow(t);return;
                }

                if(d[i].name=="Scratch Detection"){
                    auto*t=new QLabel("Select Scratch, Cut, Extra material or All. For shape defects use Fitted circle or Fitted annulus. Only blobs meeting the minimum area are counted; any accepted defect means NG. OD and ID limits are additional minimums. Yellow = fitted boundary; red = accepted defect. Keep the entire part inside the ROI.");
                    t->setWordWrap(true);detParams_->addRow(t);return;
                }
                if (d[i].name == "Thread Points") {
                    auto* hint = new QLabel("Fit the rectangle around both sides of the threads. "
                        "Uses the 0/255 binary mask from Preprocessing. Both silhouette polarities are supported. Green diamonds mark crests and orange crosses mark roots. Tick measurements to show their overlays: cyan for OD, magenta for ID, yellow for angle pairs. "
                        "Set optional limits under Available Info / Measurements in degrees or pixels.");
                    hint->setWordWrap(true);
                    detParams_->addRow(hint);
                    return;
                }
                if (contourExistence) {
                    auto* teach = btn("Teach Master Contour", true);
                    detParams_->addRow(teach);
                    connect(teach, &QPushButton::clicked, this, [this] { refreshDetectionPreview(true); });

                    const auto updateContourFields = [this, i, contourFields, teach] {
                        const auto& feature = windows_[active_].detections[i];
                        const int inputMethod = int(feature.extraParams.value(0, 1));
                        const bool shapeMatch = contourExistenceUsesShape(feature);
                        const auto showField = [this, &contourFields](int index, bool visible) {
                            auto* field = contourFields.value(index);
                            field->setVisible(visible);
                            if (auto* label = detParams_->labelForField(field)) label->setVisible(visible);
                        };
                        showField(1, inputMethod != 4);
                        showField(2, inputMethod == 2);
                        showField(4, inputMethod == 3);
                        showField(5, inputMethod == 3);
                        showField(6, inputMethod == 4);
                        showField(7, inputMethod == 4);
                        showField(28, shapeMatch || feature.extraParams.value(17, 1) > 0);
                        showField(23, shapeMatch);
                        showField(29, shapeMatch);
                        teach->setVisible(shapeMatch);
                    };
                    for (int index : {0, 22}) {
                        auto* combo = qobject_cast<QComboBox*>(contourFields.value(index));
                        connect(combo, QOverload<int>::of(&QComboBox::currentIndexChanged),
                                teach, updateContourFields);
                    }
                    auto* rank = qobject_cast<QDoubleSpinBox*>(contourFields.value(17));
                    connect(rank, QOverload<double>::of(&QDoubleSpinBox::valueChanged),
                            teach, updateContourFields);
                    updateContourFields();

                    auto* hint = new QLabel("Rank 1 is the largest eligible contour, 2 is the second largest, and so on. "
                                            "Rank 0 draws all in Draw contour mode and selects the largest in Shape match mode. "
                                            "Include nested contours adds boundaries inside the selected contour. "
                                            "For Shape match, teach a good part and enter the accepted score range.");
                    hint->setWordWrap(true);
                    detParams_->addRow(hint);
                    return;
                }
                if(d[i].name=="Contour Match"){
                    auto*teach=btn("Teach Master Contour",true);detParams_->addRow(teach);
                    connect(teach,&QPushButton::clicked,this,[this]{refreshDetectionPreview(true);});
                    auto*t=new QLabel("Use Threshold in Preprocessing to produce a filled binary mask. Leave room for the slot to rotate inside the rectangle. Choose the contour to teach on a good part. Run Mode checks complete contours near the taught position and displays one match. Changing the rectangle or teaching rank requires re-teaching.");
                    t->setWordWrap(true);detParams_->addRow(t);
                    return;
                }
                if(d[i].name=="Gray Area"||d[i].name=="Template Match"){
                    const bool isTemplate=d[i].name=="Template Match";
                    auto limit=[&](const QString&label,bool upper){
                        auto*s=new QDoubleSpinBox;s->setRange(0,isTemplate?100:99999999);s->setDecimals(isTemplate?2:0);
                        s->setValue(upper?d[i].maxValue:d[i].minValue);detParams_->addRow(label,s);
                        connect(s,QOverload<double>::of(&QDoubleSpinBox::valueChanged),this,[this,i,upper](double v){
                            auto&f=windows_[active_].detections[i];if(upper)f.maxValue=v;else f.minValue=v;refreshDetectionPreview();
                        });
                    };
                    limit(isTemplate?"Score Min (%)":"Area range Min",false);limit(isTemplate?"Score Max (%)":"Area range Max",true);
                    auto*teach=btn(isTemplate?"Teach Master Template":"Teach Master Area",true);detParams_->addRow(teach);
                    connect(teach,&QPushButton::clicked,this,[this]{refreshDetectionPreview(true);});
                }
                auto*t=new QLabel(d[i].name=="Template Match"?"Template area (rotatable): move, resize or rotate the box on a good part, then Teach Master Template. Use 8-bit grayscale from Preprocessing. Run mode compares to the saved master. Moving the box requires re-teaching.":d[i].name=="Gray Area"?"Drag or resize the rectangular ROI. Input must be a binary mask (0/255) from Preprocessing. Teach a good part for Similarity mode; Area range requires no teaching. Above 100000 px the donor divides the area output by ten.":d[i].name=="Spot Existence"?"Drag the square ROI to the spot inspection region. The input must be binary from Preprocessing; no secondary threshold or morphology is applied.":"Drag the circular ring onto the desired edge. Resize the outer circle using its yellow handles; drag the red handle to change inner radius. Only the annular band is scanned. The source ROI still defines preprocessing crop.");t->setWordWrap(true);detParams_->addRow(t);
            } else {auto*tip=new QLabel("Detection backend not connected yet.");tip->setWordWrap(true);detParams_->addRow(tip);}
        }
    }
    // ---------------- OCR Tool (Tools page) ----------------
    // The tool's preprocessed crop on the current image: what both the
    // Settings preview and the Teach tab work on.
    cv::Mat processedCropFor(const DetectionFeature&f)const{
        auto roi=std::find_if(windows_[active_].rois.begin(),windows_[active_].rois.end(),[&](const ROI&r){return r.id==f.roiId;});
        if(roi==windows_[active_].rois.end()||original_.empty())return {};
        cv::Mat region=roiImage(original_,*roi),processed;std::string err;
        if(region.empty()||!run_pipeline(region,windows_[active_].steps,processed,err))return {};
        return processed;
    }
    static QLabel* wrapped(const QString&s,const QString&color=QString()){auto*l=new QLabel(s);l->setWordWrap(true);if(!color.isEmpty())l->setStyleSheet("color:"+color+";");return l;}
    // A checkbox whose long label wraps in the narrow panel.
    QWidget* wrappedCheck(QCheckBox*&box,const QString&text,bool checked,const QString&tip=QString()){
        auto*w=new QWidget;auto*h=new QHBoxLayout(w);h->setContentsMargins(0,0,0,0);box=new QCheckBox;box->setChecked(checked);
        auto*l=wrapped(text);l->setBuddy(box);w->setToolTip(tip);h->addWidget(box,0,Qt::AlignTop);h->addWidget(l,1);
        auto*cb=box;l->installEventFilter(this);l->setProperty("toggles",QVariant::fromValue<QObject*>(cb));return w;
    }
    bool eventFilter(QObject*o,QEvent*e)override{   // clicking a wrapped checkbox label toggles its box
        if(e->type()==QEvent::MouseButtonRelease){if(auto*cb=qobject_cast<QCheckBox*>(o->property("toggles").value<QObject*>())){if(cb->isEnabled())cb->toggle();return true;}}
        return QMainWindow::eventFilter(o,e);
    }
    QWidget* folderField(QLineEdit*&edit,const QString&value,const QString&title){
        auto*w=new QWidget;auto*h=new QHBoxLayout(w);h->setContentsMargins(0,0,0,0);edit=new QLineEdit(value);auto*browse=btn("Browse…");browse->setMinimumHeight(S(28));
        h->addWidget(edit,1);h->addWidget(browse);auto*e=edit;
        connect(browse,&QPushButton::clicked,this,[this,e,title]{const QString d=QFileDialog::getExistingDirectory(this,title,e->text().isEmpty()?folderDir_:e->text());if(!d.isEmpty()){e->setText(d);emit e->editingFinished();}});
        return w;
    }
    // What the OCR Tool says about a reading: the verdict, the time, and -- when
    // it did not pass -- the engine's explanation of why.
    // The line under the image on the Detection page: what was read, the
    // verdict when there is one, the time. Details are on hover.
    static QString ocrResultLine(const sv_ocr_tool::Output&r){
        const QString text=r.reading.trimmed().toHtmlEscaped();QString head,color="#33475b";
        if(!r.ran){head="Not read: "+r.summary.section(" - ",0,0).remove("OCR Tool: ").toHtmlEscaped();color="#c0392b";}
        else if(!r.verdict)head=text.isEmpty()?QString("Nothing read in the box"):QString("Read <b>\"%1\"</b>").arg(text);
        else{head=QString("<b>%1</b> &nbsp;\"%2\"").arg(r.pass?"OK":"NG",text);color=r.pass?"#1e8e3e":"#c0392b";}
        return QString("<span style='color:%1;font-size:11pt'>%2</span> <span style='color:#8a96a3'>&nbsp;·&nbsp; %3 ms &nbsp;·&nbsp; &#9432; hover for details</span>")
            .arg(color,head).arg(r.ms,0,'f',0);
    }
    static QString ocrMessage(const sv_ocr_tool::Output&r){
        QString s=r.ran?QString("%1  |  %2 ms").arg(r.summary).arg(r.ms,0,'f',0):r.summary;
        if(!r.pass&&!r.detail.isEmpty())s+="\n"+r.detail;
        return s;
    }
    // The reading for the Available Info / Measurements table: the text, the
    // mean score, and every character with its own score (scores in %).
    static std::vector<vision_measure::Entry> ocrEntries(const sv_ocr_tool::Output&r){
        std::vector<vision_measure::Entry> e;
        const double na=vision_measure::unavailable();
        e.push_back({"ocr_count",QString("Reading: \"%1\" (characters)").arg(r.reading).toStdString(),r.ran?double(r.characters):na});
        e.push_back({"ocr_mean","Mean character score (%)",r.characterList.isEmpty()?na:r.meanScore*100});
        for(int k=0;k<r.characterList.size();++k){
            const auto&c=r.characterList[k];const QString shown=c.text.trimmed().isEmpty()?QString("space"):"'"+c.text+"'";
            e.push_back({QString("ocr_char_%1").arg(k+1).toStdString(),QString("Character %1  %2  score (%)").arg(k+1).arg(shown).toStdString(),c.score*100});
        }
        return e;
    }
    void buildOcrToolPanel(int i){
        auto&f=windows_[active_].detections[i];
        {const auto n=sv_ocr_tool::defaultNumbers();while(f.extraParams.size()<n.size())f.extraParams<<n[f.extraParams.size()];
         while(f.textParams.size()<sv_ocr_tool::kTextSlots)f.textParams<<QString();}
        QString why;if(!sv_ocr_tool::available(&why))detParams_->addRow(wrapped(why,"#c02020"));
        const int id=f.instanceId;auto&memory=ocrTeachMemory_[id];
        QCheckBox*train=nullptr;
        {auto*row=new QWidget;auto*h=new QHBoxLayout(row);h->setContentsMargins(0,0,0,0);
         h->addWidget(wrappedCheck(train,"Train model (show the Teach tab)",f.extraParams.value(sv_ocr_tool::kTrainModelSlot)!=0,
            "Teach this part's characters into a font library, from the current image. Change the image on the Import page (Browse Image or Previous / Next)."),1);
         auto*guide=btn("i");guide->setFixedWidth(S(32));guide->setToolTip("How to set up the OCR Tool");
         guide->setStyleSheet("QPushButton{background:#0868dc;color:white;font-weight:bold;border-radius:4px;}");
         connect(guide,&QPushButton::clicked,this,[this]{showOcrHelp();});h->addWidget(guide,0,Qt::AlignTop);
         detParams_->addRow(row);}
        auto*tabs=new QTabWidget;tabs->setDocumentMode(true);detParams_->addRow(tabs);
        tabs->addTab(buildToolSettingsTab(i,sv_ocr_tool::groups(),sv_ocr_tool::params(),"Region",
            "Drag the rotatable box on the image round ONE row of text. The red handle rotates it - point it at the TOP of the text.",true),"Settings");
        auto*teach=buildOcrTeachTab(i);teach->setParent(tabs);teach->hide();
        auto showTeach=[tabs,teach](bool on){const int at=tabs->indexOf(teach);if(on&&at<0)tabs->addTab(teach,"Teach");else if(!on&&at>=0)tabs->removeTab(at);};
        showTeach(train->isChecked());
        if(train->isChecked()&&memory.teachTabOpen)tabs->setCurrentWidget(teach);
        ocrTeachActive_=tabs->currentWidget()==teach;if(ocrTeach_.nav)ocrTeach_.nav->setVisible(ocrTeachActive_);
        connect(tabs,&QTabWidget::currentChanged,this,[this,tabs,teach,id]{
            const bool now=tabs->currentWidget()==teach;if(ocrTeach_.nav)ocrTeach_.nav->setVisible(now);if(now==ocrTeachActive_)return;
            ocrTeachActive_=now;ocrTeachMemory_[id].teachTabOpen=now;if(now)updateOcrTeachSource();detLineTimer_->start();});
        connect(train,&QCheckBox::toggled,this,[this,i,showTeach,tabs,teach](bool on){
            if(i>=windows_[active_].detections.size())return;
            auto&ff=windows_[active_].detections[i];
            if(sv_ocr_tool::kTrainModelSlot<ff.extraParams.size())ff.extraParams[sv_ocr_tool::kTrainModelSlot]=on?1:0;
            showTeach(on);if(on)tabs->setCurrentWidget(teach);});
    }
    // A section that folds: a header line (arrow + title, a grey one-line summary
    // while folded, an optional on/off box, a small (i) for the long help) and a
    // body underneath. Open / closed is remembered under `key` across rebuilds.
    struct Fold{QWidget*root{};QWidget*body{};QToolButton*arrow{};QLabel*summary{};QCheckBox*enable{};};
    Fold foldSection(const QString&key,const QString&title,const QString&help,bool defaultOpen,bool checkable=false,bool checked=false){
        Fold f;auto*root=new QFrame;root->setObjectName("foldSection");
        root->setStyleSheet("QFrame#foldSection{border:1px solid palette(mid);border-radius:4px;}");
        auto*v=new QVBoxLayout(root);v->setContentsMargins(S(4),S(2),S(6),S(4));v->setSpacing(S(2));
        auto*head=new QHBoxLayout;head->setSpacing(S(4));v->addLayout(head);
        if(checkable){f.enable=new QCheckBox;f.enable->setChecked(checked);f.enable->setToolTip("Switch this section on or off");head->addWidget(f.enable);}
        auto*arrow=new QToolButton;arrow->setAutoRaise(true);arrow->setCheckable(true);arrow->setToolButtonStyle(Qt::ToolButtonTextBesideIcon);
        arrow->setText(title);arrow->setStyleSheet("QToolButton{font-weight:bold;}");head->addWidget(arrow);
        auto*summary=new QLabel;summary->setStyleSheet("color:#808080;");summary->setSizePolicy(QSizePolicy::Ignored,QSizePolicy::Preferred);head->addWidget(summary,1);
        if(!help.isEmpty()){auto*info=new QToolButton;info->setText("ⓘ");info->setAutoRaise(true);info->setToolTip("What is this?");head->addWidget(info);
            connect(info,&QToolButton::clicked,this,[this,title,help]{QMessageBox::information(this,title,help);});}
        auto*body=new QWidget;v->addWidget(body);
        const bool open=foldOpen_.value(key,defaultOpen);
        arrow->setChecked(open);arrow->setArrowType(open?Qt::DownArrow:Qt::RightArrow);body->setVisible(open);summary->setVisible(!open);
        connect(arrow,&QToolButton::toggled,this,[this,key,arrow,body,summary](bool on){foldOpen_[key]=on;arrow->setArrowType(on?Qt::DownArrow:Qt::RightArrow);body->setVisible(on);summary->setVisible(!on);});
        if(f.enable){body->setEnabled(checked);connect(f.enable,&QCheckBox::toggled,body,&QWidget::setEnabled);}
        f.root=root;f.body=body;f.arrow=arrow;f.summary=summary;return f;
    }
    // Sections every operator needs are open; the rest fold away under "Advanced".
    static bool advancedGroup(const QString&g){
        static const QSet<QString> a={"Detector controls","Row and size guards","Polar unwrap","Display","Filter rule","Results","Engine","Part masking"};
        return a.contains(g);
    }
    // One settings panel for every ported vizbot tool (OCR Tool, Code Detection),
    // built from the tool's parameter table (backend/tool_params.h).
    // `areaGroup` gets `areaHint` as its first line; `ocrFontLibrary` keeps the
    // OCR Teach tab's library folder in step with the setting.
    QWidget* buildToolSettingsTab(int i,const QVector<tool_params::Group>&groups,const QVector<tool_params::Param>&params,
                                  const QString&areaGroup,const QString&areaHint,bool ocrFontLibrary=false){
        using tool_params::Kind;using tool_params::isShown;using sv_ocr_tool::kFontLibrarySlot;
        auto*w=new QWidget;auto*v=new QVBoxLayout(w);v->setContentsMargins(0,S(6),0,0);
        struct Row{tool_params::Param p;QWidget*label;QWidget*field;};auto rows=std::make_shared<QVector<Row>>();
        auto applyVisibility=[this,i,rows]{if(i>=windows_[active_].detections.size())return;const auto&n=windows_[active_].detections[i].extraParams;
            for(auto&r:*rows){const bool s=isShown(r.p,n);if(r.label)r.label->setVisible(s);r.field->setVisible(s);}};
        // (summaries are refreshed through `changed`, which every field calls)
        // The grey one-line summary each folded section shows: its current choices
        // and values, so a folded section is never a blind spot.
        auto summaries=std::make_shared<std::function<void()>>();
        auto changed=[this,summaries]{detLineTimer_->start();if(*summaries)(*summaries)();};
        const auto&f=windows_[active_].detections[i];
        QVector<QPlainTextEdit*> linesFields;QHash<QString,QFormLayout*> forms;
        const QString keyBase=groups.isEmpty()?QString():groups.first().name+"/";
        QHash<QString,QToolButton*> arrows;QHash<QString,QLabel*> summaryLabels;QHash<QString,QCheckBox*> enables;
        Fold advanced;QVBoxLayout*advancedLayout=nullptr;QStringList advancedNames;
        for(const auto&g:groups)if(advancedGroup(g.name))advancedNames<<g.name;
        if(!advancedNames.isEmpty()){
            advanced=foldSection(keyBase+"__advanced","Advanced","Settings most parts never need. Each section shows its current values while folded.",false);
            advanced.summary->setText(advancedNames.join(" · "));
            advancedLayout=new QVBoxLayout(advanced.body);advancedLayout->setContentsMargins(S(8),0,0,0);
        }
        for(const auto&g:groups){
            const bool adv=advancedGroup(g.name);
            const Fold fs=foldSection(keyBase+g.name,g.name,g.help,!adv,g.enableSlot>=0,g.enableSlot>=0&&f.extraParams.value(g.enableSlot)!=0);
            auto*form=new QFormLayout(fs.body);form->setContentsMargins(S(4),0,0,0);forms[g.name]=form;arrows[g.name]=fs.arrow;summaryLabels[g.name]=fs.summary;
            form->setRowWrapPolicy(QFormLayout::WrapLongRows);form->setFieldGrowthPolicy(QFormLayout::AllNonFixedFieldsGrow);
            if(fs.enable){enables[g.name]=fs.enable;
                connect(fs.enable,&QCheckBox::toggled,this,[this,i,g,changed](bool on){if(i<windows_[active_].detections.size()&&g.enableSlot<windows_[active_].detections[i].extraParams.size())windows_[active_].detections[i].extraParams[g.enableSlot]=on?1:0;changed();});}
            if(g.name==areaGroup){auto*hint=wrapped(areaHint,"#707070");form->addRow(hint);}
            for(const auto&p:params){
                if(p.group!=g.name)continue;
                QWidget*label=nullptr,*field=nullptr;const int slot=p.slot;
                auto setNumber=[this,i,slot](double val){if(i<windows_[active_].detections.size()&&slot<windows_[active_].detections[i].extraParams.size())windows_[active_].detections[i].extraParams[slot]=val;};
                auto setText=[this,i,slot](const QString&val){if(i<windows_[active_].detections.size()&&slot<windows_[active_].detections[i].textParams.size())windows_[active_].detections[i].textParams[slot]=val;};
                if(p.kind==Kind::Number){auto*s=new QDoubleSpinBox;s->setDecimals(0);s->setRange(p.lo,p.hi);s->setValue(f.extraParams.value(slot,p.initial));field=s;
                    connect(s,QOverload<double>::of(&QDoubleSpinBox::valueChanged),this,[setNumber,changed](double val){setNumber(val);changed();});}
                else if(p.kind==Kind::Choice){auto*c=new QComboBox;c->addItems(p.choices);c->setCurrentIndex(qBound(0,int(f.extraParams.value(slot,0)),p.choices.size()-1));field=c;
                    connect(c,QOverload<int>::of(&QComboBox::currentIndexChanged),this,[setNumber,changed,applyVisibility](int ix){setNumber(ix);applyVisibility();changed();});}
                else if(p.kind==Kind::Toggle){QCheckBox*c=nullptr;field=wrappedCheck(c,p.label,f.extraParams.value(slot,p.initial)!=0);
                    connect(c,&QCheckBox::toggled,this,[setNumber,changed](bool on){setNumber(on?1:0);changed();});}
                else if(p.kind==Kind::Lines){auto*t=new QPlainTextEdit(f.textParams.value(slot));t->setTabChangesFocus(true);t->setLineWrapMode(QPlainTextEdit::NoWrap);
                    t->setPlaceholderText("Type the text the part should carry, e.g. A 654 140 64 04\nPress Enter to add another line - as many as you need; any one may match.");
                    // Grows with the text: 3 lines when empty, up to 12, then it scrolls.
                    auto fit=[t]{const int n=std::clamp(t->document()->blockCount()+1,3,12);t->setFixedHeight(t->fontMetrics().lineSpacing()*n+S(14));};fit();
                    field=t;linesFields<<t;
                    connect(t,&QPlainTextEdit::textChanged,this,[t,setText,changed,fit]{setText(t->toPlainText());fit();changed();});}
                else if(p.kind==Kind::Text){auto*t=new QLineEdit(f.textParams.value(slot));field=t;
                    connect(t,&QLineEdit::textChanged,this,[setText](const QString&s){setText(s);});connect(t,&QLineEdit::editingFinished,this,changed);}
                else{QLineEdit*e=nullptr;field=folderField(e,f.textParams.value(slot),p.label);
                    connect(e,&QLineEdit::editingFinished,this,[this,e,setText,changed,slot,ocrFontLibrary]{setText(e->text().trimmed());
                        if(ocrFontLibrary&&slot==kFontLibrarySlot&&ocrTeach_.library&&ocrTeach_.library->text()!=e->text()){ocrTeach_.library->setText(e->text());refreshOcrCensus();}
                        changed();});}
                if(!p.tip.isEmpty())field->setToolTip(p.tip);
                if(p.kind==Kind::Toggle)form->addRow(field);else{auto*l=wrapped(p.label);label=l;form->addRow(l,field);}
                rows->push_back({p,label,field});
            }
            if(adv&&advancedLayout)advancedLayout->addWidget(fs.root);else v->addWidget(fs.root);
        }
        if(advanced.root)v->addWidget(advanced.root);
        *summaries=[this,i,rows,summaryLabels,enables]{
            if(i>=windows_[active_].detections.size())return;const auto&d=windows_[active_].detections[i];
            QHash<QString,QStringList> parts;
            for(const auto&r:*rows){
                if(!r.label&&r.p.kind!=tool_params::Kind::Toggle)continue;   // hints
                if(!isShown(r.p,d.extraParams))continue;
                const double val=d.extraParams.value(r.p.slot);QString shortLabel=r.p.label.section('(',0,0).trimmed();
                if(r.p.kind==tool_params::Kind::Choice)parts[r.p.group]<<r.p.choices.value(int(val));
                else if(r.p.kind==tool_params::Kind::Number)parts[r.p.group]<<QString("%1 %2").arg(shortLabel).arg(val);
                else if(r.p.kind!=tool_params::Kind::Toggle){const QString t=d.textParams.value(r.p.slot).trimmed().section('\n',0,0);if(!t.isEmpty())parts[r.p.group]<<"\""+t+"\"";}
            }
            for(auto it=summaryLabels.begin();it!=summaryLabels.end();++it){
                QStringList p=parts.value(it.key());if(enables.contains(it.key()))p.prepend(enables[it.key()]->isChecked()?"on":"off");
                it.value()->setText(p.join(" · "));}
        };
        // OCR: the judges that compare against a reference string read the
        // "Expected strings" box, which sits in an earlier section. Point to it
        // right under the Judge choice (link scrolls to it and puts the cursor in).
        if(ocrFontLibrary&&!linesFields.isEmpty()){
            for(const auto&p:params){
                if(p.kind!=Kind::Choice||p.label!="Judge"||!forms.contains(p.group))continue;
                tool_params::Param when=p;when.showSlot=p.slot;when.showValues.clear();
                for(const QString&j:{QString("Reading matches a reference string"),QString("Verify string (character by character)")}){const int ix=p.choices.indexOf(j);if(ix>=0)when.showValues<<ix;}
                auto*hint=wrapped("Type the reference in <a href=\"#expected\">Expected strings</a> (one per line).","#0868dc");
                QPlainTextEdit*target=linesFields.first();
                QToolButton*targetArrow=nullptr;for(const auto&r:*rows)if(r.field==target)targetArrow=arrows.value(r.p.group);
                hint->setTextFormat(Qt::RichText);hint->setTextInteractionFlags(Qt::TextBrowserInteraction);
                connect(hint,&QLabel::linkActivated,this,[target,targetArrow]{
                    if(targetArrow&&!targetArrow->isChecked())targetArrow->setChecked(true);
                    for(QWidget*a=target->parentWidget();a;a=a->parentWidget())if(auto*sa=qobject_cast<QScrollArea*>(a)){sa->ensureWidgetVisible(target);break;}
                    target->setFocus();});
                QFormLayout*form=forms[p.group];int row=-1;QFormLayout::ItemRole role;
                for(const auto&r:*rows)if(r.p.slot==p.slot&&r.p.kind==Kind::Choice&&r.p.label==p.label){form->getWidgetPosition(r.field,&row,&role);break;}
                if(row>=0)form->insertRow(row+1,hint);else form->addRow(hint);
                rows->push_back({when,nullptr,hint});
                break;
            }
        }
        applyVisibility();(*summaries)();
        return w;
    }
    // ---------------- Code Detection (Tools page) ----------------
    // vizbot's code_detection: same settings panel as the OCR Tool, no Teach tab.
    void buildCodeDetectionPanel(int i){
        auto&f=windows_[active_].detections[i];
        {const auto n=sv_code_detection::defaultNumbers();while(f.extraParams.size()<n.size())f.extraParams<<n[f.extraParams.size()];
         while(f.textParams.size()<sv_code_detection::kTextSlots)f.textParams<<QString();}
        QString why;if(!sv_code_detection::available(&why))detParams_->addRow(wrapped(why,"#c02020"));
        detParams_->addRow(buildToolSettingsTab(i,sv_code_detection::groups(),sv_code_detection::params(),"Detection area",
            "Drag the rotatable box on the image round the code, a little larger than the code (include its quiet zone). The red handle rotates it."));
    }
    static QString codeMessage(const sv_code_detection::Output&r){
        QString s=r.ran?QString("%1  |  %2 ms").arg(r.summary).arg(r.ms,0,'f',0):r.summary;
        if(!r.pass&&!r.detail.isEmpty())s+="\n"+r.detail;
        return s;
    }
    // For the Available Info / Measurements table: how many codes, then every
    // code with its type, text and score.
    static std::vector<vision_measure::Entry> codeEntries(const sv_code_detection::Output&r){
        std::vector<vision_measure::Entry> e;
        const double na=vision_measure::unavailable();
        e.push_back({"code_count","Codes read",r.ran?double(r.count):na});
        for(int k=0;k<r.codes.size();++k){
            const auto&c=r.codes[k];
            e.push_back({QString("code_%1").arg(k+1).toStdString(),QString("Code %1  %2  \"%3\"  score (%)").arg(k+1).arg(c.type,c.text).toStdString(),c.score});
        }
        return e;
    }
    // ---------------- Deep Learning (Tools page) ----------------
    // vizbot's segmentation / dl_classify / dl_anomaly: the model and its class
    // outputs, then the same settings panel as the OCR Tool and Code Detection.
    // The model runs on the feature's whole ROI (after the window's preprocessing).
    void buildDeepLearningPanel(int i,sv_deep_learning::Model model){
        namespace dl=sv_deep_learning;
        auto&f=windows_[active_].detections[i];
        {const auto n=dl::defaultNumbers(model);while(f.extraParams.size()<n.size())f.extraParams<<n[f.extraParams.size()];
         while(f.textParams.size()<dl::kTextSlots)f.textParams<<QString();}
        QString why;if(!dl::available(&why))detParams_->addRow(wrapped(why,"#c02020"));
        auto*box=new QGroupBox("Model");box->setToolTip(dl::modelHelp(model));auto*form=new QFormLayout(box);
        form->setRowWrapPolicy(QFormLayout::WrapLongRows);form->setFieldGrowthPolicy(QFormLayout::AllNonFixedFieldsGrow);
        auto*help=new QToolButton;help->setText("ⓘ  What is this?");help->setAutoRaise(true);
        connect(help,&QToolButton::clicked,this,[this,model]{QMessageBox::information(this,"Model",dl::modelHelp(model));});form->addRow(help);
        // The model file: an .onnx, or the folder Qualviz's download unpacks to.
        auto*pathRow=new QWidget;auto*ph=new QHBoxLayout(pathRow);ph->setContentsMargins(0,0,0,0);
        auto*path=new QLineEdit(f.textParams.value(dl::kModelText));path->setPlaceholderText("model .onnx file or its folder");
        auto*pickFile=btn("File…");auto*pickFolder=btn("Folder…");pickFile->setMinimumHeight(28);pickFolder->setMinimumHeight(28);
        ph->addWidget(path,1);ph->addWidget(pickFile);ph->addWidget(pickFolder);form->addRow(wrapped("Model file"),pathRow);
        // Choosing a model: keep the .onnx it resolves to and start from the
        // model's own class outputs (vizbot's upload does the same).
        auto setModel=[this,i,model](const QString&picked){
            if(i>=windows_[active_].detections.size())return;auto&ff=windows_[active_].detections[i];
            QString err;const QString resolved=dl::resolveModel(picked,&err);
            ff.textParams[dl::kModelText]=resolved.isEmpty()?picked.trimmed():resolved;
            ff.textParams[dl::kClassesText]=resolved.isEmpty()?QString():dl::classTableJson(resolved,dl::classRows(model,resolved,QString()));
            QTimer::singleShot(0,this,[this]{buildDetectionParameters();refreshDetectionPreview();});
        };
        const QString start=f.textParams.value(dl::kModelText).isEmpty()?folderDir_:QFileInfo(f.textParams.value(dl::kModelText)).absolutePath();
        // Qt's own dialog, not the GTK one: GTK's waits on network locations
        // ("Failed to fetch network locations: Timeout was reached") and can
        // sit frozen for ~25 s before or after a model is picked.
        connect(pickFile,&QPushButton::clicked,this,[this,setModel,start]{const QString m=QFileDialog::getOpenFileName(this,"Choose the model",start,"ONNX model (*.onnx);;All files (*)",nullptr,QFileDialog::DontUseNativeDialog);if(!m.isEmpty())setModel(m);});
        connect(pickFolder,&QPushButton::clicked,this,[this,setModel,start]{const QString d=QFileDialog::getExistingDirectory(this,"Choose the model folder",start,QFileDialog::ShowDirsOnly|QFileDialog::DontUseNativeDialog);if(!d.isEmpty())setModel(d);});
        connect(path,&QLineEdit::editingFinished,this,[this,i,path,setModel]{if(i<windows_[active_].detections.size()&&path->text().trimmed()!=windows_[active_].detections[i].textParams.value(dl::kModelText))setModel(path->text());});
        // The class outputs: what each of the model's classes means for the part.
        const QString modelPath=dl::resolveModel(f.textParams.value(dl::kModelText));
        if(modelPath.isEmpty()){
            form->addRow(wrapped(f.textParams.value(dl::kModelText).trimmed().isEmpty()
                ?"Choose the trained model. Keep the files that came with it (class_category_info.json, preprocessing.json, roi.json) beside it."
                :"This model cannot be used: "+[&]{QString w;dl::resolveModel(f.textParams.value(dl::kModelText),&w);return w;}(),
                f.textParams.value(dl::kModelText).trimmed().isEmpty()?QString():"#c02020"));
        }else{
            bool fromModel=false;QString err;
            const auto rows=std::make_shared<QVector<dl::ClassRow>>(dl::classRows(model,modelPath,f.textParams.value(dl::kClassesText),&fromModel,&err));
            if(fromModel&&!rows->isEmpty())f.textParams[dl::kClassesText]=dl::classTableJson(modelPath,*rows);
            if(!err.isEmpty())form->addRow(wrapped(err,"#c02020"));
            auto*table=new QTableWidget(rows->size(),2);table->setHorizontalHeaderLabels({"Class","Output"});
            table->verticalHeader()->hide();table->setSelectionMode(QAbstractItemView::NoSelection);table->setEditTriggers(QAbstractItemView::NoEditTriggers);
            table->horizontalHeader()->setSectionResizeMode(0,QHeaderView::Stretch);table->horizontalHeader()->setSectionResizeMode(1,QHeaderView::ResizeToContents);
            for(int r=0;r<rows->size();++r){
                const auto&c=(*rows)[r];table->setItem(r,0,new QTableWidgetItem(QString("%1  (%2)").arg(c.name).arg(c.id)));
                auto*out=new QComboBox;out->addItems({"NOK","OK","IGNORE"});out->setCurrentIndex(int(c.output));
                out->setToolTip("NOK fails the part (counted against Min / Max); OK is drawn but never fails it; IGNORE is not looked at.");
                table->setCellWidget(r,1,out);
                connect(out,QOverload<int>::of(&QComboBox::currentIndexChanged),this,[this,i,rows,r,modelPath](int ix){
                    if(i>=windows_[active_].detections.size()||r>=rows->size())return;(*rows)[r].output=dl::ClassOutput(ix);
                    windows_[active_].detections[i].textParams[dl::kClassesText]=dl::classTableJson(modelPath,*rows);detLineTimer_->start();});
            }
            table->setMinimumHeight(std::min(220,40+28*std::max(1,int(rows->size()))));table->setMaximumHeight(std::min(220,40+28*std::max(1,int(rows->size()))));
            form->addRow(wrapped(QString("Class outputs  (%1)").arg(QFileInfo(modelPath).fileName())));form->addRow(table);
            auto*reload=btn("Reload classes from the model");reload->setToolTip("Start again from the outputs the model came with (class_category_info.json), e.g. after replacing the model file.");
            connect(reload,&QPushButton::clicked,this,[this,setModel,modelPath]{setModel(modelPath);});form->addRow(reload);
        }
        detParams_->addRow(box);
        detParams_->addRow(buildToolSettingsTab(i,dl::groups(model),dl::params(model),QString(),QString()));
    }
    static QString dlMessage(const sv_deep_learning::Result&r,const QVector<double>&numbers){
        QString s=r.ran?QString("%1  %2  |  %3 ms").arg(r.pass?"OK":"NG",r.summary).arg(r.ms,0,'f',0):r.summary;
        if(!r.pass&&!r.detail.isEmpty())s+="\n"+r.detail;
        const QString note=sv_deep_learning::engineNote(numbers);if(!note.isEmpty())s+="\n"+note;
        return s;
    }
    // For the Available Info / Measurements table: the judged count and the time.
    static std::vector<vision_measure::Entry> dlEntries(sv_deep_learning::Model model,const sv_deep_learning::Result&r){
        const double na=vision_measure::unavailable();
        const char* label=model==sv_deep_learning::Model::Segmentation?"NOK regions":model==sv_deep_learning::Model::Classification?"NOK readings":"Anomalous regions";
        return {{"dl_count",label,r.ran?r.value:na},{"dl_ms","Inspection time (ms)",r.ran?r.ms:na}};
    }
    void updateOcrTeachSource(){
        if(!ocrTeach_.source)return;
        const QString name=QFileInfo(blockImagePath(active_)).fileName();
        ocrTeach_.source->setText(folderIndex_>=0&&!folderFiles_.isEmpty()
            ?QString("Teaching from <b>%1</b> (%2 / %3). Change the image on the Import page (Browse Image or Previous / Next); keep the box where it is.").arg(name.toHtmlEscaped()).arg(folderIndex_+1).arg(folderFiles_.size())
            :QString("Teaching from <b>%1</b>. Change the image on the Import page (Browse Image or Previous / Next); keep the box where it is.").arg(name.toHtmlEscaped()));
    }
    QWidget* buildOcrTeachTab(int i){
        auto&t=ocrTeach_;t=OcrTeachUi();t.featureIndex=i;
        if(!ocrTeacher_)ocrTeacher_.reset(new sv_ocr_tool::Teacher);
        const auto&f=windows_[active_].detections[i];const int id=f.instanceId;auto&memory=ocrTeachMemory_[id];
        if(memory.placement.isEmpty())memory.placement="phys-1";
        if(memory.session.isEmpty())memory.session=QDate::currentDate().toString(Qt::ISODate);
        auto*w=new QWidget;auto*v=new QVBoxLayout(w);v->setContentsMargins(0,S(6),0,0);v->setSpacing(S(6));
        // Step bar: one page at a time instead of five stacked sections.
        auto*bar=new QHBoxLayout;bar->setSpacing(S(4));v->addLayout(bar);
        const QStringList stepNames={"Cut","Check","Store","Library"};
        for(int k=0;k<stepNames.size();++k){auto*b=new QPushButton(QString("%1 %2").arg(k+1).arg(stepNames[k]));b->setCheckable(true);
            b->setSizePolicy(QSizePolicy::Ignored,QSizePolicy::Fixed);b->setMinimumHeight(S(30));b->setCursor(Qt::PointingHandCursor);
            b->setStyleSheet(QString("QPushButton{border:1px solid #c5ccd6;border-radius:%1px;background:#f4f6f9;color:#45505e;padding:0 %2px;}"
                "QPushButton[done=\"true\"]{background:#e3f4e6;border-color:#9fd3aa;color:#14632b;}"
                "QPushButton:checked{background:#0868dc;border:2px solid #0550aa;color:white;font-weight:bold;}"
                "QPushButton:hover:!checked{border-color:#0868dc;}"
                "QPushButton:disabled{color:#a7afba;background:#f4f6f9;}").arg(S(14)).arg(S(2)));
            bar->addWidget(b);t.stepButtons<<b;
            b->setToolTip(QString("Step %1 of %2: %3").arg(k+1).arg(stepNames.size()).arg(stepNames[k]));}
        // One status banner: the thing to do next, or what is in the way.
        t.banner=new QLabel;t.banner->setWordWrap(true);t.banner->setMargin(S(6));t.banner->setTextFormat(Qt::PlainText);v->addWidget(t.banner);
        t.steps=new QStackedWidget;v->addWidget(t.steps);
        // Messages produced by the teach logic; the banner shows them, so they live
        // in a container that is never shown.
        t.sink=new QWidget(w);t.sink->hide();auto*sinkLayout=new QVBoxLayout(t.sink);
        auto page=[&]{auto*pw=new QWidget;auto*l=new QVBoxLayout(pw);l->setContentsMargins(0,0,0,0);t.steps->addWidget(pw);return l;};
        // 1. Cut
        auto*a=page();
        t.source=wrapped("");t.source->setTextFormat(Qt::RichText);a->addWidget(t.source);updateOcrTeachSource();
        auto*goImport=btn("Change image (Import page)");a->addWidget(goImport);connect(goImport,&QPushButton::clicked,this,[this]{navigate(1);});
        a->addWidget(new QLabel("The string on the PART"));
        t.expected=new QLineEdit(memory.expected);t.expected->setPlaceholderText("what you read off the part (spaces are ignored)");
        t.expected->setToolTip("What you read off the part. Not what the reader says - that is the thing being checked. To teach ONE character, draw the box round that character and type just it.");
        a->addWidget(t.expected);
        a->addWidget(wrappedCheck(t.single,"The box holds ONE character",memory.single,
            "Tick when the box holds a single character, so a letter whose strokes do not touch is not cut into several cells."));
        auto*cut=btn("Cut into characters",true);a->addWidget(cut);
        // When the automatic cut gets the row wrong: one box per character, by hand.
        auto*handRow=new QHBoxLayout;a->addLayout(handRow);
        auto*draw=btn("Draw boxes by hand…");handRow->addWidget(draw);
        draw->setToolTip("Draw one box round each character on the straightened row. Use it when the automatic cut splits or joins characters.");
        t.autoCut=btn("Back to automatic cut");handRow->addWidget(t.autoCut);
        t.manualLine=wrapped("","#707070");a->addWidget(t.manualLine);updateOcrManualLine();
        t.blocker=wrapped("","#b35c00");t.blocker->hide();sinkLayout->addWidget(t.blocker);
        t.measured=wrapped("","#707070");a->addWidget(t.measured);a->addStretch();
        // 2. Check
        auto*b=page();
        t.cellCount=wrapped("Press Cut to see the row cut into numbered characters.");b->addWidget(t.cellCount);
        t.previewImage=new QLabel;t.previewImage->setAlignment(Qt::AlignCenter);t.previewImage->hide();b->addWidget(t.previewImage);
        b->addWidget(wrapped("Correct the \"Is\" column where a character is wrong, and answer any look-alike question in the last column.","#707070"));
        t.cells=new QTableWidget(0,6);t.cells->setHorizontalHeaderLabels({"#","Is","How","width","ink","Confirm"});t.cells->verticalHeader()->hide();
        t.cells->horizontalHeader()->setSectionResizeMode(QHeaderView::ResizeToContents);t.cells->horizontalHeader()->setStretchLastSection(true);
        t.cells->setEditTriggers(QAbstractItemView::NoEditTriggers);t.cells->setSelectionMode(QAbstractItemView::NoSelection);t.cells->setMinimumHeight(S(160));b->addWidget(t.cells,1);
        // 3. Store
        auto*c=page();
        c->addWidget(new QLabel("Font library folder (one per part)"));
        c->addWidget(folderField(t.library,f.textParams.value(sv_ocr_tool::kFontLibrarySlot),"Font library folder"));
        t.library->setToolTip("One folder per part. Every character you teach goes in here; Settings → Font library folder is the same value.");
        if(t.library->text().trimmed().isEmpty()){
            // Store refuses without a folder, and an empty field is easy to miss:
            // start with one named after the project (relative = the app's data folder).
            QString name=projectEdit_?projectEdit_->text().trimmed():QString();
            name.replace(QRegularExpression("[^A-Za-z0-9_.-]+"),"_");
            t.library->setText("font_library_"+(name.isEmpty()?QString("part"):name));
            auto&tp=windows_[active_].detections[i].textParams;
            if(sv_ocr_tool::kFontLibrarySlot<tp.size())tp[sv_ocr_tool::kFontLibrarySlot]=t.library->text();
        }
        // Who / which placement / session fill themselves in: folded away.
        const Fold details=foldSection("ocrTeach/details","Details","Every crop is stored with who confirmed it, which placement of the part it came from, and when.\n\n"
            "Placement advances by itself after each Store. A placement means the part taken OUT of the fixture and put back.",false);
        auto*detailsLayout=new QVBoxLayout(details.body);detailsLayout->setContentsMargins(S(4),0,0,0);c->addWidget(details.root);
        auto field=[&](const QString&label,QLineEdit*&edit,const QString&value,const QString&tip){detailsLayout->addWidget(new QLabel(label));edit=new QLineEdit(value);edit->setToolTip(tip);detailsLayout->addWidget(edit);};
        field("Your name",t.operatorName,userEdit_?userEdit_->text().trimmed():QString(),"Who confirmed these characters. Filled in from your login; change it if somebody else is doing the confirming.");
        field("Placement",t.placement,memory.placement,"Which presentation of the part this is. It advances by itself after each Store - change it only if you jump around. A placement means the part taken OUT of the fixture and put back.");
        field("Session",t.session,memory.session,"Optional. A name for this sitting, so a day's teaching can be told apart later.");
        auto detailsSummary=[t=&ocrTeach_,label=details.summary]{if(t->operatorName)label->setText(QStringList{t->operatorName->text(),t->placement->text(),t->session->text()}.join(" · "));};
        detailsSummary();
        for(QLineEdit*e:{t.operatorName,t.placement,t.session})connect(e,&QLineEdit::textChanged,details.summary,detailsSummary);
        c->addWidget(wrappedCheck(t.fromFailure,"This frame was REJECTED and I have checked the part by eye",memory.fromFailure));
        t.store=btn("Store",true);t.store->setEnabled(false);c->addWidget(t.store);
        t.storeWhy=wrapped("","#b35c00");t.storeWhy->hide();sinkLayout->addWidget(t.storeWhy);
        t.storeResult=wrapped("");c->addWidget(t.storeResult);c->addStretch();
        // 4. Library
        auto*d=page();
        t.censusLine=wrapped("");t.censusWarn=wrapped("","#b35c00");t.censusWarn->hide();t.classifierLine=wrapped("","#707070");
        d->addWidget(t.censusLine);sinkLayout->addWidget(t.censusWarn);d->addWidget(t.classifierLine);
        t.perLabel=new QTableWidget(0,3);t.perLabel->setHorizontalHeaderLabels({"Character","Crops","Placements"});t.perLabel->verticalHeader()->hide();
        t.perLabel->horizontalHeader()->setSectionResizeMode(QHeaderView::Stretch);t.perLabel->setEditTriggers(QAbstractItemView::NoEditTriggers);t.perLabel->setMinimumHeight(S(110));d->addWidget(t.perLabel);
        t.glyphs=new QListWidget;t.glyphs->setViewMode(QListView::IconMode);t.glyphs->setIconSize(QSize(S(48),S(48)));t.glyphs->setResizeMode(QListView::Adjust);
        t.glyphs->setMinimumHeight(S(130));t.glyphs->setToolTip("Every taught crop. Select one and press Remove to take it out of the library.");d->addWidget(t.glyphs);
        auto*removeGlyph=btn("Remove selected crop");d->addWidget(removeGlyph);
        // Limits are calibrated by themselves after every Store (no separate step).
        t.calibrateResult=wrapped("","#707070");t.calibrateResult->hide();d->addWidget(t.calibrateResult);
        // Back / Next
        // Pinned under the parameter column (not inside the scroll), so they are always on screen.
        auto*navBox=new QWidget(detParamFooter_?detParamFooter_:w);auto*nav=new QHBoxLayout(navBox);nav->setContentsMargins(0,0,0,0);
        if(detParamFooter_)detParamFooter_->layout()->addWidget(navBox);else v->addWidget(navBox);
        t.back=btn("◀ Back");t.next=btn("Next ▶",true);t.stepOf=new QLabel;t.stepOf->setStyleSheet("color:#707070;");t.stepOf->setAlignment(Qt::AlignCenter);t.stepOf->setSizePolicy(QSizePolicy::Ignored,QSizePolicy::Preferred);
        nav->addWidget(t.back);nav->addWidget(t.stepOf,1);nav->addWidget(t.next);
        t.nav=navBox;navBox->setVisible(ocrTeachActive_);
        connect(w,&QObject::destroyed,navBox,&QObject::deleteLater);
        auto go=[this,id](int k){auto&tt=ocrTeach_;if(!tt.steps)return;k=qBound(0,k,tt.steps->count()-1);
            tt.steps->setCurrentIndex(k);ocrTeachMemory_[id].step=k;ocrTeachSync();};
        for(int k=0;k<t.stepButtons.size();++k)connect(t.stepButtons[k],&QPushButton::clicked,this,[go,k]{go(k);});
        connect(t.back,&QPushButton::clicked,this,[this,go]{go(ocrTeach_.steps->currentIndex()-1);});
        connect(t.next,&QPushButton::clicked,this,[this,go]{const int k=ocrTeach_.steps->currentIndex();go(k>=ocrTeach_.steps->count()-1?0:k+1);});
        t.steps->setCurrentIndex(qBound(0,memory.step,t.steps->count()-1));
        // The teach logic sets its messages in many places; follow them here.
        auto*sync=new QTimer(w);sync->setInterval(300);connect(sync,&QTimer::timeout,this,[this]{ocrTeachSync();});sync->start();
        // ---- remember what is typed, per tool
        connect(t.expected,&QLineEdit::textChanged,this,[this,id](const QString&s){ocrTeachMemory_[id].expected=s;});
        connect(t.placement,&QLineEdit::textChanged,this,[this,id](const QString&s){ocrTeachMemory_[id].placement=s;});
        connect(t.session,&QLineEdit::textChanged,this,[this,id](const QString&s){ocrTeachMemory_[id].session=s;});
        connect(t.fromFailure,&QCheckBox::toggled,this,[this,id](bool on){ocrTeachMemory_[id].fromFailure=on;});
        connect(t.single,&QCheckBox::toggled,this,[this,id](bool on){ocrTeachMemory_[id].single=on;if(!ocrTeach_.preview.isEmpty())ocrTeachCut();});
        // ---- the library folder is the tool's own setting
        connect(t.library,&QLineEdit::editingFinished,this,[this,i]{
            if(i<windows_[active_].detections.size()){auto&tp=windows_[active_].detections[i].textParams;
                if(sv_ocr_tool::kFontLibrarySlot<tp.size())tp[sv_ocr_tool::kFontLibrarySlot]=ocrTeach_.library->text().trimmed();}
            refreshOcrCensus();});
        connect(cut,&QPushButton::clicked,this,[this,id]{const int before=ocrTeach_.cutSerial;ocrTeachCut();
            if(ocrTeach_.cutSerial!=before&&ocrTeach_.steps){ocrTeach_.steps->setCurrentIndex(1);ocrTeachMemory_[id].step=1;}ocrTeachSync();});
        connect(draw,&QPushButton::clicked,this,[this]{ocrDrawBoxes();});
        connect(t.autoCut,&QPushButton::clicked,this,[this,id]{auto&m=ocrTeachMemory_[id];m.manualBoxes.clear();m.manualPatch=QSize();updateOcrManualLine();ocrTeachCut();});
        connect(t.store,&QPushButton::clicked,this,[this]{ocrTeachStore();});
        connect(removeGlyph,&QPushButton::clicked,this,[this]{
            auto*item=ocrTeach_.glyphs->currentItem();if(!item){ocrTeach_.storeResult->setText("Select a crop in the font library first.");return;}
            QString error;const auto r=ocrTeacher_->remove(ocrTeach_.library->text().trimmed(),item->data(Qt::UserRole).toInt(),&error);
            if(!error.isEmpty()){ocrTeach_.storeResult->setText(error);return;}
            ocrTeach_.storeResult->setText(r.value("note").toString());renderOcrCensus(r.value("census").toObject());});
        refreshOcrCensus();ocrTeachSync();
        return w;
    }
    // Step bar, banner and Back / Next for the current state of the Teach tab.
    void ocrTeachSync(){
        auto&t=ocrTeach_;if(!t.steps||!t.banner||!t.store)return;
        const int step=t.steps->currentIndex();
        const bool cutDone=!t.preview.isEmpty()&&t.preview.value("ok").toBool();
        const bool checked=t.store->isEnabled();
        const bool stored=t.storeResult&&t.storeResult->text().startsWith("Stored");
        auto pending=[&](QLabel*l){return l&&l->isVisibleTo(t.sink)&&!l->text().trimmed().isEmpty()?l->text().trimmed():QString();};
        enum Tone{Info,Warn,Good};Tone tone=Info;QString msg;
        switch(step){
        case 0:
            if(!pending(t.blocker).isEmpty()&&!cutDone){tone=Warn;msg=pending(t.blocker);}
            else if(cutDone){tone=Good;msg="Cut done. Press Next to check the characters.";}
            else if(t.expected->text().trimmed().isEmpty())msg="Draw the box round ONE row on the image, type what the part says, then press Cut.";
            else msg="Press Cut into characters.";
            break;
        case 1:
            if(t.preview.isEmpty()){tone=Warn;msg="Nothing cut yet. Go back to step 1 and press Cut.";}
            else if(checked){tone=Good;msg="Every character is labelled. Press Next to store them.";}
            else{tone=Warn;msg=pending(t.blocker).isEmpty()?QString("Check every character."):pending(t.blocker);}
            break;
        case 2:
            if(!pending(t.storeWhy).isEmpty()){tone=Warn;msg=pending(t.storeWhy);}
            else if(stored){tone=Good;msg="Stored. Take the part out, put it back, and teach again for the next placement - or press Next to see the library.";}
            else msg="Check the font library folder, then press Store.";
            break;
        default:
            if(!pending(t.censusWarn).isEmpty()){tone=Warn;msg=pending(t.censusWarn);}
            else msg="Everything taught for this part. Select a crop and Remove it if it is wrong. Press Next to teach another placement.";
            break;
        }
        static const char* styles[]={"background:#e6f0fb;color:#0b3d75;border-radius:4px;","background:#fff1dc;color:#8a4500;border-radius:4px;","background:#e3f4e6;color:#14632b;border-radius:4px;"};
        const QString prefix=tone==Warn?QString("⚠ "):tone==Good?QString("✓ "):QString();
        if(t.banner->text()!=prefix+msg)t.banner->setText(prefix+msg);
        if(t.banner->styleSheet()!=styles[tone])t.banner->setStyleSheet(styles[tone]);
        const QVector<bool> done={cutDone,checked,stored,false};
        const QStringList names={"Cut","Check","Store","Library"};
        for(int k=0;k<t.stepButtons.size();++k){auto*b=t.stepButtons[k];
            const QString text=QString("%1 %2").arg(done.value(k)?QString("✓"):QString::number(k+1)).arg(names.value(k));
            if(b->text()!=text)b->setText(text);b->setChecked(k==step);
            if(b->property("done").toBool()!=done.value(k)){b->setProperty("done",done.value(k));b->style()->unpolish(b);b->style()->polish(b);}
            b->setEnabled(k==0||k>=3||!t.preview.isEmpty());}   // Check / Store need a cut; Library never does
        const int last=t.steps->count()-1;
        t.back->setEnabled(step>0);
        // On the last step Next starts the next placement (back to Cut) instead of going grey.
        const QString nextText=step==last?QString("↻ Teach again"):QString("Next ▶");if(t.next->text()!=nextText){t.next->setText(nextText);
            t.next->setToolTip(step==last?QString("Teach the next placement: take the part out, put it back, and start again at Cut."):QString());}
        t.next->setEnabled(step==last||(step==0?!t.preview.isEmpty():step==1?checked:true));
        if(t.stepOf)t.stepOf->setText(QString("Step %1 of %2 · %3").arg(step+1).arg(last+1).arg(names.value(step)));
    }
    void ocrTeachCut(){
        auto&t=ocrTeach_;const int i=t.featureIndex;if(!t.expected||i<0||i>=windows_[active_].detections.size())return;
        const auto&f=windows_[active_].detections[i];
        const cv::Mat patch=sv_ocr_tool::regionPatch(processedCropFor(f),f.ocrRect,f.extraParams);
        if(patch.empty()){t.blocker->setText("The OCR region is empty or outside the image. Draw the box round ONE row of text.");t.blocker->show();return;}
        ocrTeacher_->setPatch(patch);
        auto&memory=ocrTeachMemory_[f.instanceId];
        if(!memory.manualBoxes.isEmpty()&&memory.manualPatch!=QSize(patch.cols,patch.rows)){
            // Drawn on a region of another size: the boxes no longer mean these pixels.
            memory.manualBoxes.clear();memory.manualPatch=QSize();updateOcrManualLine();
            t.manualLine->setText("The OCR region changed size, so the boxes drawn by hand were cleared. Draw them again, or use the automatic cut.");}
        QString error;const QJsonObject p=ocrTeacher_->preview(t.expected->text().trimmed(),t.single->isChecked(),&error,ocrManualBoxes(memory));
        if(!error.isEmpty()){t.blocker->setText(error);t.blocker->show();return;}
        // Every cut re-seeds the labels and drops the look-alike confirmations (vizbot):
        // a confirmation made about the previous character cannot stand for this one.
        t.preview=p;t.labels.clear();t.confirmed.clear();++t.cutSerial;
        for(const auto&c:p.value("cells").toArray())t.labels<<c.toObject().value("suggested").toString();
        renderOcrCells();
        const int n=p.value("cells").toArray().size();
        t.cellCount->setText(p.value("ok").toBool()?QString("%1 character cell(s)").arg(n):"no cut: "+p.value("why").toString());
        t.measured->setText(p.value("ok").toBool()?sv_ocr_tool::cutSummary(p):p.value("detail").toString());
        const QString img=p.value("preview").toString();
        QPixmap pm(img.isEmpty()?QString():ocrTeacher_->previewImagePath(img));
        t.previewImage->setVisible(!pm.isNull());
        if(!pm.isNull())t.previewImage->setPixmap(pm.scaledToWidth(std::min(pm.width(),300),Qt::SmoothTransformation));
        refreshOcrStorable();
    }
    static QJsonArray ocrManualBoxes(const OcrTeachMemory&m){
        QJsonArray a;for(const QRect&r:m.manualBoxes)a.append(QJsonArray{r.x(),r.y(),r.width(),r.height()});return a;}
    void updateOcrManualLine(){
        auto&t=ocrTeach_;const int i=t.featureIndex;if(!t.manualLine||i<0||i>=windows_[active_].detections.size())return;
        const auto&m=ocrTeachMemory_[windows_[active_].detections[i].instanceId];
        t.manualLine->setText(m.manualBoxes.isEmpty()?"Character boxes: automatic cut."
            :QString("Character boxes: %1 drawn by hand. Cut and Store use these boxes, on every image, until you go back to the automatic cut.").arg(m.manualBoxes.size()));
        t.autoCut->setVisible(!m.manualBoxes.isEmpty());
    }
    // The straightened row in a large window, to draw one box per character on it.
    void ocrDrawBoxes(){
        auto&t=ocrTeach_;const int i=t.featureIndex;if(!t.expected||i<0||i>=windows_[active_].detections.size())return;
        const auto&f=windows_[active_].detections[i];const int id=f.instanceId;
        const cv::Mat patch=sv_ocr_tool::regionPatch(processedCropFor(f),f.ocrRect,f.extraParams);
        if(patch.empty()){t.blocker->setText("The OCR region is empty or outside the image. Draw the box round ONE row of text.");t.blocker->show();return;}
        const QSize patchSize(patch.cols,patch.rows);
        const int typed=t.expected->text().remove(QRegularExpression("\\s")).size();
        // Starting point: the boxes drawn before, else the automatic cut to correct.
        auto automatic=[&]{QVector<QRect> b;ocrTeacher_->setPatch(patch);QString e;
            const auto p=ocrTeacher_->preview(t.expected->text().trimmed(),false,&e);
            for(const auto&v:p.value("cells").toArray()){const auto c=v.toObject();b<<QRect(c.value("x").toInt(),c.value("y").toInt(),c.value("w").toInt(),c.value("h").toInt());}
            return b;};
        const auto&memory=ocrTeachMemory_[id];
        QDialog dlg(this);dlg.setWindowTitle("Draw character boxes");
        auto*v=new QVBoxLayout(&dlg);
        v->addWidget(wrapped("Draw one box round EACH character: drag on empty space to draw, drag a box to move it, drag its edges or corners to resize. "
                             "Delete (or right-click) removes the selected box. Spaces need no box. Boxes are numbered left to right, as the cut table is, "
                             "and each is trimmed to the ink inside it."));
        auto*editor=new CharBoxEditor(qimage(patch));v->addWidget(editor,1);
        auto*count=new QLabel;v->addWidget(count);
        auto*row=new QHBoxLayout;v->addLayout(row);
        auto*seed=btn("Start from the automatic cut");auto*clear=btn("Clear all");auto*cancel=btn("Cancel");auto*use=btn("Use these boxes",true);
        row->addWidget(seed);row->addWidget(clear);row->addStretch();row->addWidget(cancel);row->addWidget(use);
        editor->changed=[editor,count,typed]{const int n=editor->boxes().size();
            QStringList tiny;for(int k:editor->tinyBoxes())tiny<<QString::number(k);
            count->setText((typed?QString("%1 box(es) - you typed %2 character(s)%3").arg(n).arg(typed).arg(n==typed?"":"  (these must match before anything is stored)")
                                 :QString("%1 box(es)").arg(n))
                +(tiny.isEmpty()?QString():QString("\nBox %1 is much smaller than the others (red) - probably a slip of the mouse. Select it and press Delete.").arg(tiny.join(", "))));
            count->setStyleSheet((typed&&n!=typed)||!tiny.isEmpty()?"color:#b35c00;font-weight:bold;":"color:#1b7a36;font-weight:bold;");};
        editor->setBoxes(!memory.manualBoxes.isEmpty()&&memory.manualPatch==patchSize?memory.manualBoxes:automatic());
        connect(seed,&QPushButton::clicked,&dlg,[&]{editor->setBoxes(automatic());});
        connect(clear,&QPushButton::clicked,&dlg,[editor]{editor->setBoxes({});});
        connect(cancel,&QPushButton::clicked,&dlg,&QDialog::reject);
        connect(use,&QPushButton::clicked,&dlg,&QDialog::accept);
        if(const QScreen*scr=QGuiApplication::primaryScreen()){const QRect a=scr->availableGeometry();dlg.resize(int(a.width()*0.85),int(a.height()*0.6));}
        if(dlg.exec()!=QDialog::Accepted)return;
        auto&m=ocrTeachMemory_[id];m.manualBoxes=editor->boxes();m.manualPatch=m.manualBoxes.isEmpty()?QSize():patchSize;
        updateOcrManualLine();ocrTeachCut();
    }
    void renderOcrCells(){
        auto&t=ocrTeach_;const auto cells=t.preview.value("cells").toArray();
        t.cells->setRowCount(cells.size());
        for(int k=0;k<cells.size();++k){
            const auto c=cells[k].toObject();
            t.cells->setItem(k,0,new QTableWidgetItem(QString::number(k+1)));
            auto*edit=new QLineEdit(t.labels.value(k));edit->setMaxLength(4);edit->setFixedWidth(S(42));t.cells->setCellWidget(k,1,edit);
            connect(edit,&QLineEdit::textEdited,this,[this,k](const QString&s){
                while(ocrTeach_.labels.size()<=k)ocrTeach_.labels<<QString();
                ocrTeach_.labels[k]=s;ocrTeach_.confirmed.remove(k);   // a corrected label needs its own confirmation
                updateOcrConfirmCell(k);refreshOcrStorable();});
            const int parts=c.value("parts").toInt();
            t.cells->setItem(k,2,new QTableWidgetItem(c.value("origin").toString()+(parts>1?QString(" (%1)").arg(parts):QString())));
            t.cells->setItem(k,3,new QTableWidgetItem(QString::number(c.value("widthOverCell").toDouble(),'f',2)));
            t.cells->setItem(k,4,new QTableWidgetItem(QString::number(c.value("inkFraction").toDouble(),'f',2)));
            updateOcrConfirmCell(k);
        }
    }
    // The look-alike question for one position: shown per character, because the
    // operator has to look at THAT character on the part, and the press is the record.
    void updateOcrConfirmCell(int k){
        auto&t=ocrTeach_;if(!t.cells||k>=t.cells->rowCount())return;
        const QString label=t.labels.value(k).trimmed();
        t.cells->removeCellWidget(k,5);t.cells->setItem(k,5,new QTableWidgetItem);
        if(label.isEmpty()||!sv_ocr_tool::isConfusable(label))return;
        if(t.confirmed.contains(k)){t.cells->item(k,5)->setText("confirmed");return;}
        auto*ask=new QPushButton(QString("is it %1, not %2?").arg(label,sv_ocr_tool::confusedWith(label)));
        ask->setToolTip("Look at THIS character on the part, then confirm it.");t.cells->setCellWidget(k,5,ask);
        connect(ask,&QPushButton::clicked,this,[this,k]{ocrTeach_.confirmed.insert(k);
            QTimer::singleShot(0,this,[this,k]{updateOcrConfirmCell(k);refreshOcrStorable();});});   // not inside the button's own click
    }
    // vizbot storeGate(): everything that has to be true before a crop is stored.
    void refreshOcrStorable(){
        auto&t=ocrTeach_;if(!t.store)return;QString blocker;bool allowed=false;
        const auto cells=t.preview.value("cells").toArray();
        if(t.preview.isEmpty()){}
        else if(!t.preview.value("storable").toBool())blocker=t.preview.value("blocker").toString();
        else{
            bool missing=false;for(int k=0;k<cells.size();++k)if(t.labels.value(k).trimmed().isEmpty())missing=true;
            QStringList unconfirmed;for(int k=0;k<cells.size();++k){const QString l=t.labels.value(k).trimmed();if(!l.isEmpty()&&sv_ocr_tool::isConfusable(l)&&!t.confirmed.contains(k))unconfirmed<<QString::number(k+1);}
            if(missing)blocker="Every cell needs a label before anything is stored.";
            else if(!unconfirmed.isEmpty())blocker=QString("Store is held until you confirm the look-alike character(s) at position %1: press the question in the last column of the cut table. These are the pairs stamped metal actually confuses, and a pre-filled field is exactly what an operator skims past.").arg(unconfirmed.join(", "));
            else allowed=true;
        }
        if(t.preview.isEmpty())blocker.clear();
        t.store->setEnabled(allowed);t.blocker->setText(blocker);t.blocker->setVisible(!blocker.isEmpty());
        if(t.storeWhy){const QString why=t.preview.isEmpty()?QString("Press Cut into characters first.")
                                         :blocker.isEmpty()?QString():"Store is not available: "+blocker;
            t.storeWhy->setText(why);t.storeWhy->setVisible(!allowed&&!why.isEmpty());}
    }
    void ocrTeachStore(){
        auto&t=ocrTeach_;if(t.preview.isEmpty())return;
        QJsonObject r;r["singleCharacter"]=t.single->isChecked();r["confirmed"]=t.expected->text().trimmed();
        if(t.featureIndex>=0&&t.featureIndex<windows_[active_].detections.size()){   // store re-cuts from the same boxes
            const QJsonArray manual=ocrManualBoxes(ocrTeachMemory_[windows_[active_].detections[t.featureIndex].instanceId]);
            if(!manual.isEmpty())r["manualBoxes"]=manual;}
        QJsonArray labels;for(int k=0;k<t.preview.value("cells").toArray().size();++k)labels.append(t.labels.value(k).trimmed());r["labels"]=labels;
        QJsonArray conf;for(int k:t.confirmed)conf.append(k);r["confusablesConfirmed"]=conf;
        r["library"]=t.library->text().trimmed();r["operatorName"]=t.operatorName->text().trimmed();r["presentation"]=t.placement->text().trimmed();
        r["session"]=t.session->text().trimmed();r["fromFailure"]=t.fromFailure->isChecked();
        // Collect the per-character measurements while storing, so calibration has evidence.
        r["collectMeasurements"]=true;
        QString error;const auto res=ocrTeacher_->store(r,&error);
        if(!error.isEmpty()){t.storeResult->setStyleSheet("color:#b35c00;");t.storeResult->setText("Nothing was stored: "+error);return;}
        t.storeResult->setStyleSheet("");
        QStringList refused;for(const auto&x:res.value("refusals").toArray()){const auto o=x.toObject();
            refused<<QString("position %1 '%2' %3 - %4").arg(o.value("position").toInt()).arg(o.value("label").toString(),o.value("result").toString(),o.value("why").toString());}
        t.storeResult->setText(QString("Stored %1 of %2 character(s).").arg(res.value("stored").toInt()).arg(res.value("offered").toInt())
            +(refused.isEmpty()?QString():QString("  %1 refused: %2").arg(refused.size()).arg(refused.join("; ")))
            +(res.value("measurementsStored").toInt()?QString("  Measurements recorded for %1 character(s).").arg(res.value("measurementsStored").toInt())
                :QString("  NO measurements were recorded, so calibration cannot use this placement."))
            +(res.value("census").toObject().value("path").toString().isEmpty()?QString()
                :QString("  Font library: %1").arg(res.value("census").toObject().value("path").toString())));
        renderOcrCensus(res.value("census").toObject());
        // Move the counter on, so the next thing done is to re-present the part.
        t.placement->setText(sv_ocr_tool::nextPresentationId(t.placement->text()));
        t.confirmed.clear();renderOcrCells();refreshOcrStorable();
        // Calibrate is no longer a step: the limits are re-measured after every Store.
        if(res.value("stored").toInt()>0){QApplication::setOverrideCursor(Qt::WaitCursor);ocrTeachCalibrate(false);QApplication::restoreOverrideCursor();
            if(t.calibrateResult&&!t.calibrateResult->text().isEmpty())t.storeResult->setText(t.storeResult->text()+"\n"+t.calibrateResult->text());}
    }
    void ocrTeachCalibrate(bool experiment){
        auto&t=ocrTeach_;const int i=t.featureIndex;if(i<0||i>=windows_[active_].detections.size())return;
        if(experiment&&QMessageBox::question(this,"Calibrate in EXPERIMENT mode","EXPERIMENT mode calibrates below the minimum number of placements.\n\nEvery result from this recipe will be labelled EXPERIMENT and is NOT a production verdict. The limits will rest on too few placements to stand behind.\n\nContinue?")!=QMessageBox::Yes)return;
        const int minimum=int(windows_[active_].detections[i].extraParams.value(11,30));
        QString error;const auto r=ocrTeacher_->calibrate(t.library->text().trimmed(),t.operatorName->text().trimmed(),minimum,experiment,&error);
        QStringList lines;
        if(!error.isEmpty())lines<<error;
        else if(r.value("calibrated").toBool()){lines<<QString("%1Calibrated from %2 placement(s).").arg(experiment?"EXPERIMENT: ":"").arg(r.value("presentations").toInt());
            if(!r.value("limits").toString().isEmpty())lines<<r.value("limits").toString();}
        else{const int have=r.value("presentations").toInt();
            lines<<(have>0&&have<minimum?QString("Limits: %1 of %2 placements taught - the pass/fail limits are set by themselves once %2 are stored.").arg(have).arg(minimum)
                                       :r.value("why").toString("Limits not set yet."));}
        QStringList missing;for(const auto&x:r.value("withoutClassReference").toArray())missing<<x.toString();
        if(!missing.isEmpty())lines<<QString("%1 character(s) can be judged on their own. These %2 cannot, because each has measured crops from only one placement: %3. Inspected alone they are REFUSED, not passed. Teach each of them again after taking the part out of the fixture and putting it back.")
            .arg(r.value("classReferences").toInt()).arg(missing.size()).arg(missing.join(" "));
        if(!r.value("selfTest").toString().isEmpty())lines<<r.value("selfTest").toString();
        t.calibrateResult->setText(lines.join("  "));t.calibrateResult->show();refreshOcrCensus();
    }
    void refreshOcrCensus(){
        auto&t=ocrTeach_;if(!t.library||!ocrTeacher_)return;const QString lib=t.library->text().trimmed();
        if(lib.isEmpty()){t.censusLine->setText("Choose a font library folder (one per part) to store taught characters in.");return;}
        QString error;const auto c=ocrTeacher_->census(lib,&error);
        if(!error.isEmpty()){t.censusLine->setText(error);return;}
        renderOcrCensus(c);
    }
    void renderOcrCensus(const QJsonObject&c){
        auto&t=ocrTeach_;if(!t.censusLine)return;const int i=t.featureIndex;
        const int minimum=(i>=0&&i<windows_[active_].detections.size())?int(windows_[active_].detections[i].extraParams.value(11,30)):30;
        t.censusLine->setText(c.value("exists").toBool()
            ?QString("%1 crop(s), %2 character(s), %3 placement(s), %4 session(s)").arg(c.value("glyphs").toInt()).arg(c.value("labels").toInt()).arg(c.value("presentations").toInt()).arg(c.value("sessions").toInt())
              +(c.value("nearDuplicatesRejected").toInt()?QString("  ·  %1 near-duplicate(s) refused").arg(c.value("nearDuplicatesRejected").toInt()):QString())
            :c.value("note").toString("No font library yet."));
        QStringList warn;const QStringList thin=sv_ocr_tool::thinCharacters(c);
        for(const QString&s:{sv_ocr_tool::regionAdvice(c),sv_ocr_tool::degenerateAdvice(c),sv_ocr_tool::presentationAdvice(c,minimum),c.value("warning").toString()})if(!s.isEmpty())warn<<s;
        if(!thin.isEmpty())warn<<QString("Taught from one placement only: %1 - one photograph each, so no spread can be measured. They can still be READ; it is the calibrated per-character verdict that treats them as uncalibrated.").arg(thin.join(" "));
        t.censusWarn->setText(warn.join("  "));t.censusWarn->setVisible(!warn.isEmpty());
        t.classifierLine->setText(sv_ocr_tool::classifierSummary(c));
        const auto per=c.value("perLabel").toArray();t.perLabel->setRowCount(per.size());
        for(int k=0;k<per.size();++k){const auto o=per[k].toObject();const QStringList cellsText={o.value("label").toString(),QString::number(o.value("glyphs").toInt()),QString::number(o.value("presentations").toInt())};
            for(int col=0;col<3;++col){auto*it=new QTableWidgetItem(cellsText[col]);if(o.value("presentations").toInt()<=1)it->setForeground(QColor("#c02020"));t.perLabel->setItem(k,col,it);}}
        t.glyphs->clear();const QString lib=t.library->text().trimmed();
        for(const auto&x:c.value("glyphList").toArray()){const auto g=x.toObject();
            auto*item=new QListWidgetItem(QIcon(ocrTeacher_->glyphImagePath(lib,g.value("index").toInt())),g.value("label").toString()+"  ·  "+g.value("presentation").toString());
            item->setData(Qt::UserRole,g.value("index").toInt());
            item->setToolTip(QString("%1 on %2, from %3 position %4 of \"%5\"%6").arg(g.value("operator").toString(),g.value("timestamp").toString(),g.value("sourceFrame").toString())
                .arg(g.value("position").toInt()+1).arg(g.value("rowText").toString()).arg(g.value("fromFailure").toBool()?"  (taught from a REJECTED frame)":""));
            t.glyphs->addItem(item);}
    }
    QLineEdit* featureScaleEdit_{};
    int scaleEditorFeatureId_=-1;

    DetectionFeature* selectedScaleFeature(){
        const int row=detAdded_?detAdded_->currentRow():-1;
        auto& features=windows_[active_].detections;
        return row>=0&&row<features.size()&&!isCalibration(features[row])?&features[row]:nullptr;
    }

    void syncFeatureScaleEditor(){
        if(!featureScaleEdit_)return;
        const auto* feature=selectedScaleFeature();
        const int id=feature?feature->instanceId:-1;
        if(id==scaleEditorFeatureId_&&featureScaleEdit_->hasFocus())return;
        scaleEditorFeatureId_=id;
        featureScaleEdit_->setEnabled(feature!=nullptr);
        const double scale=feature?featureScale(*feature,calibrationScale(windows_[active_])):0.0;
        featureScaleEdit_->setText(scale>0?QString::number(scale,'g',15):QString());
    }

    void populateMeasurementRows(const std::vector<vision_measure::Entry>& values){
        if(!measurementTable_)return;
        const QSignalBlocker blocker(measurementTable_);
        measurementTable_->setRowCount(int(values.size()));
        int selected=detAdded_?detAdded_->currentRow():-1;
        const bool valid=selected>=0 && selected<windows_[active_].detections.size();
        const auto* enabled=valid?&windows_[active_].detections[selected].visibleMeasurements:nullptr;
        const bool thread = valid && windows_[active_].detections[selected].name == "Thread Points";
        for (int column : {4, 5}) measurementTable_->setColumnHidden(column, !thread);
        measurementTable_->setSelectionMode(thread ? QAbstractItemView::SingleSelection
                                                   : QAbstractItemView::NoSelection);
        measurementTable_->setEditTriggers(thread ? QAbstractItemView::DoubleClicked
                                                  : QAbstractItemView::NoEditTriggers);
        const double legacyScale=calibrationScale(windows_[active_]);
        const double scale=valid?featureScale(windows_[active_].detections[selected],legacyScale):legacyScale;
        for(int i=0;i<int(values.size());++i){
            const auto &v=values[i];QString id=QString::fromStdString(v.id);
            auto* check=new QTableWidgetItem;
            check->setFlags(Qt::ItemIsEnabled|Qt::ItemIsUserCheckable);
            check->setData(Qt::UserRole,id);
            check->setCheckState(enabled&&enabled->contains(id)?Qt::Checked:Qt::Unchecked);
            measurementTable_->setItem(i,0,check);
            auto* label=new QTableWidgetItem(QString::fromStdString(v.label));
            label->setToolTip(QString::fromStdString(v.label));measurementTable_->setItem(i,1,label);
            auto* value=new QTableWidgetItem(measurementText(v.value,label->text(),0));
            auto* converted=new QTableWidgetItem(physicalMeasurementText(v.value,pixelPower(label->text()),scale));
            converted->setTextAlignment(Qt::AlignRight|Qt::AlignVCenter);
            converted->setFlags(Qt::ItemIsEnabled);
            measurementTable_->setItem(i,3,converted);
            if(std::isfinite(v.value)&&pixelPower(label->text()))value->setData(Qt::UserRole,v.value);
            value->setTextAlignment(Qt::AlignRight|Qt::AlignVCenter);
            measurementTable_->setItem(i,2,value);
            label->setFlags(Qt::ItemIsEnabled);
            value->setFlags(Qt::ItemIsEnabled);
            if (thread) {
                const auto& feature = windows_[active_].detections[selected];
                const bool pass = threadMeasurementPass(feature, v);
                if (!pass) value->setForeground(QBrush(QColor("#c02020")));
                for (int column : {4, 5}) {
                    const QString key = id + (column == 4 ? "_min" : "_max");
                    const auto bound = feature.threadLimits.value(key);
                    auto* cell = new QTableWidgetItem(bound.isDouble()
                        ? QString::number(bound.toDouble(), 'g', 15) : QString());
                    cell->setFlags(Qt::ItemIsEnabled | Qt::ItemIsSelectable | Qt::ItemIsEditable);
                    cell->setData(Qt::UserRole, key);
                    cell->setToolTip(id == "thread_angle"
                        ? "Degrees. Leave blank to disable this limit."
                        : "Pixels. Leave blank to disable this limit.");
                    measurementTable_->setItem(i, column, cell);
                }
            }
        }
    }
    void updateMeasurementRows(){
        if(!measurementTable_)return;
        int i=detAdded_?detAdded_->currentRow():-1;
        const bool haveFeature=i>=0&&i<windows_[active_].detections.size();
        const auto&fixtureTicked=windows_[active_].fixture.visibleInfo;
        const double legacyScale=calibrationScale(windows_[active_]);
        const double scale=haveFeature?featureScale(windows_[active_].detections[i],legacyScale):legacyScale;
        const QSignalBlocker guard(measurementTable_);
        for(int k=0;k<measurementTable_->rowCount();++k){
            auto* a=measurementTable_->item(k,0);auto* b=measurementTable_->item(k,2);
            if(!a||!b)continue;
            const QString id=a->data(Qt::UserRole).toString();
            const bool on=id.startsWith("fixture_")?fixtureTicked.contains(id)
                          :haveFeature&&windows_[active_].detections[i].visibleMeasurements.contains(id);
            const auto raw=b->data(Qt::UserRole);
            auto* label=measurementTable_->item(k,1);
            const QBrush color(on?QColor("#087e54"):QColor("#8693a5"));
            if(auto* converted=measurementTable_->item(k,3)){
                if(raw.isValid()&&label)
                    converted->setText(physicalMeasurementText(raw.toDouble(),pixelPower(label->text()),scale));
                converted->setForeground(color);
            }
            b->setForeground(color);
        }
    }

    // ---------------- Fixture info rows ----------------
    // What the fixture knows about the part's pose, for the Available Info /
    // Measurements table and (when ticked) for every Run Mode image.
    // Labels are kept short: they sit under a "FIXTURE" heading in a narrow
    // panel, and in Run Mode they read "Fixture / <label>". The full meaning is
    // in the tooltip.
    struct FixtureInfoRow{QString id,label,value,tip;};
    QVector<FixtureInfoRow> fixtureInfo(const InspectWindow&w,const sv_fixture::LocateResult*res)const{
        const auto&fx=w.fixture;QVector<FixtureInfoRow> rows;const QString na="N/A";
        auto num=[](double v,int d){return QString::number(v,'f',d);};
        const bool taught=fx.taught(),located=taught&&res&&res->found;
        const auto&t=res?res->t:FixtureTransform();
        rows.push_back({"fixture_status","Status",!taught?"Not taught":!res?"Not run":located?"Located":"Not found",
                        "Whether the fixture located the part in this image."});
        rows.push_back({"fixture_method","Method",located?QString::fromStdString(t.method_used):na,
                        "Which locating method succeeded: AKAZE (texture), CONTOUR (outline), GRADIENT or PATCH."});
        rows.push_back({"fixture_score","Score (%)",res&&taught&&res->score>0?num(res->score,1):na,
                        "Match score, compared with Min score. A wider search margin lowers it without the position getting worse."});
        rows.push_back({"fixture_angle","Angle (°)",located?num(t.angle_deg,2):na,
                        "How far the part has rotated since the fixture was taught."});
        const cv::Point2f c0(fx.roi.x+fx.roi.width/2.f,fx.roi.y+fx.roi.height/2.f);
        const cv::Point2f c1=located?FixtureLocator::transformPoint(t,c0):c0;
        rows.push_back({"fixture_dx","Shift X (px)",located?num(c1.x-c0.x,1):na,"How far the fixture box centre moved horizontally."});
        rows.push_back({"fixture_dy","Shift Y (px)",located?num(c1.y-c0.y,1):na,"How far the fixture box centre moved vertically."});
        rows.push_back({"fixture_cx","Centre X (px)",located?num(c1.x,1):na,"Where the fixture box centre is now (image X)."});
        rows.push_back({"fixture_cy","Centre Y (px)",located?num(c1.y,1):na,"Where the fixture box centre is now (image Y)."});
        rows.push_back({"fixture_scale","Scale",located?num(t.scale,3):na,"Size of the part relative to the teach image (1.000 = same)."});
        const FixtureLocator*loc=fx.model.locator.get();
        rows.push_back({"fixture_keypoints","Keypoints",loc?QString::number(loc->debugRefKeypointCount()):na,
                        "Reference keypoints AKAZE learned from the fixture box. Under about 40, AKAZE matches unreliably - draw the box round the whole part."});
        rows.push_back({"fixture_symmetric","Symmetric",loc?(loc->debugRefContourSymmetric()?"Yes":"No"):na,
                        "Whether the part's outline looks the same when rotated. Yes means CONTOUR cannot tell the rotation and is disabled; AKAZE must find the part."});
        rows.push_back({"fixture_angle_range","Range (±°)",num(fx.settings.angleRangeDeg,0),"Angle search range setting. 180 = any rotation."});
        rows.push_back({"fixture_min_score","Min score",num(fx.settings.minMatchScore,0),"Below this score the fixture reports the part as not found."});
        rows.push_back({"fixture_search","Search",res&&res->search.area()>0?QString("%1×%2").arg(res->search.width).arg(res->search.height):na,
                        "Size of the area searched for the part (width×height, pixels)."});
        int aligned=0;for(const auto&d:w.detections)if(d.enabled&&d.roiAlignment)++aligned;
        rows.push_back({"fixture_aligned","Aligned features",QString::number(aligned),"How many enabled features have ROI Alignment on."});
        return rows;
    }
    // Appends the fixture rows under the selected feature's measurements. On
    // this page the fixture is located on the working (teach) image, so the
    // pose reads as unmoved; Run Mode reports each image's own values.
    void appendFixtureRows(){
        if(!measurementTable_||original_.empty())return;
        auto&w=windows_[active_];auto&fx=w.fixture;if(!fx.defined)return;
        const sv_fixture::LocateResult*res=nullptr;
        if(fx.taught()){
            const auto&s=fx.settings,&k=fx.infoSettings;
            const bool sameSettings=s.minMatchScore==k.minMatchScore&&s.angleRangeDeg==k.angleRangeDeg&&s.thresholdVal==k.thresholdVal&&
                s.searchMarginPct==k.searchMarginPct&&s.morphKernel==k.morphKernel&&s.useGradient==k.useGradient&&s.usePatch==k.usePatch&&s.contourSymmetric==k.contourSymmetric&&s.method==k.method;
            if(!fx.infoValid||!sameSettings||fx.infoImage!=original_.data||fx.infoRoi!=fx.model.roi||fx.infoRef!=fx.model.reference.data){
                QApplication::setOverrideCursor(Qt::WaitCursor);
                fx.infoResult=sv_fixture::locate(original_,s,fx.model,orientationJudge(w,original_));
                QApplication::restoreOverrideCursor();
                fx.infoValid=true;fx.infoSettings=s;fx.infoImage=original_.data;fx.infoRoi=fx.model.roi;fx.infoRef=fx.model.reference.data;
            }
            res=&fx.infoResult;
        }
        const auto rows=fixtureInfo(w,res);
        const QSignalBlocker blocker(measurementTable_);
        int r=measurementTable_->rowCount();measurementTable_->setRowCount(r+1+rows.size());
        // Heading spans the whole row so it is never cut off by the narrow column.
        auto*head=new QTableWidgetItem("FIXTURE (part pose)");head->setFlags(Qt::ItemIsEnabled);QFont f=head->font();f.setBold(true);head->setFont(f);
        head->setToolTip("Tick a row to report it for every image in Run Mode.");
        measurementTable_->setItem(r,0,head);measurementTable_->setSpan(r,0,1,6);++r;
        for(const auto&row:rows){
            auto*check=new QTableWidgetItem;check->setFlags(Qt::ItemIsEnabled|Qt::ItemIsUserCheckable);check->setData(Qt::UserRole,row.id);
            check->setCheckState(fx.visibleInfo.contains(row.id)?Qt::Checked:Qt::Unchecked);check->setToolTip("Tick to report this for every image in Run Mode");
            measurementTable_->setItem(r,0,check);
            auto*label=new QTableWidgetItem(row.label);label->setToolTip(row.tip);measurementTable_->setItem(r,1,label);
            label->setFlags(Qt::ItemIsEnabled);
            auto*value=new QTableWidgetItem(row.value);value->setFlags(Qt::ItemIsEnabled);value->setTextAlignment(Qt::AlignRight|Qt::AlignVCenter);value->setToolTip(row.tip);measurementTable_->setItem(r,2,value);++r;
        }
        updateMeasurementRows();
    }
    void refreshDetectionPreview(bool teachGray=false){
        syncFeatureScaleEditor();
        if(dlLoading_){detLineTimer_->start();return;}   // a model is loading; preview again afterwards
        if(detLineResult_)detLineResult_->setToolTip(QString());   // a feature sets its own
        refreshDetectionPreviewBody(teachGray);
        appendFixtureRows();
        applyDetectionLock();
    }
    // The selected feature's "Fix ROI": every box and shape it put on the image
    // stays put; trying to drag one says why.
    void applyDetectionLock(){
        if(!detLineView_||!detAdded_)return;const int i=detAdded_->currentRow();const auto&d=windows_[active_].detections;
        if(i<0||i>=d.size()||!d[i].roiLocked)return;
        for(auto*item:detLineView_->scene()->items()){
            if(auto*r=dynamic_cast<ROIItem*>(item)){r->locked=true;r->lockedPoke=[this]{lockedRoiPoke();};r->update();}
            else if(item->flags()&QGraphicsItem::ItemIsMovable){item->setFlag(QGraphicsItem::ItemIsMovable,false);item->setAcceptedMouseButtons(Qt::NoButton);}
        }
    }
    // Info panel icons: 0 minimize (fold to the edge), 1 maximize, 2 show again,
    // 3 restore.
    static QIcon panelIcon(int kind){
        const int n=32;QPixmap pm(n,n);pm.fill(Qt::transparent);QPainter p(&pm);p.setRenderHint(QPainter::Antialiasing);
        const QColor c("#33475b");p.setPen(QPen(c,3,Qt::SolidLine,Qt::RoundCap,Qt::RoundJoin));p.setBrush(Qt::NoBrush);
        auto chevrons=[&](bool right){for(int k=0;k<2;++k){const double x=right?9+k*9:23-k*9;const double d=right?6:-6;
            QPainterPath a;a.moveTo(x,8);a.lineTo(x+d,16);a.lineTo(x,24);p.drawPath(a);}};
        if(kind==0)chevrons(true);
        else if(kind==2)chevrons(false);
        else if(kind==1){p.drawRect(QRectF(6,6,20,20));p.setPen(QPen(c,5));p.drawLine(QPointF(7,8),QPointF(25,8));}
        else{p.drawRect(QRectF(5,11,15,15));p.drawPolyline(QPolygonF({QPointF(11,11),QPointF(11,5),QPointF(27,5),QPointF(27,20),QPointF(20,20)}));}
        return QIcon(pm);}
    // The "Fix ROI" icon: an ROI square with a tick. Grey = free, green = fixed.
    static QIcon roiFixIcon(bool on){
        const int n=48;QPixmap pm(n,n);pm.fill(Qt::transparent);QPainter p(&pm);p.setRenderHint(QPainter::Antialiasing);
        const QColor c=on?QColor("#1e9e4a"):QColor("#7a8794");
        p.setPen(QPen(c,4,on?Qt::SolidLine:Qt::DashLine));p.setBrush(on?QColor(30,158,74,45):QColor(Qt::transparent));p.drawRoundedRect(QRectF(5,5,n-10,n-10),4,4);
        for(QPointF q:{QPointF(5,5),QPointF(n-5,5),QPointF(5,n-5),QPointF(n-5,n-5)}){p.setPen(Qt::NoPen);p.setBrush(c);p.drawRect(QRectF(q.x()-4,q.y()-4,8,8));}
        QPainterPath tick;tick.moveTo(14,25);tick.lineTo(21,33);tick.lineTo(35,16);p.setBrush(Qt::NoBrush);p.setPen(QPen(c,5,Qt::SolidLine,Qt::RoundCap,Qt::RoundJoin));p.drawPath(tick);
        return QIcon(pm);}
    void lockedRoiPoke(){
        const QString msg="This ROI is fixed. Click the ROI icon next to ROI (feature parameters) to release it.";
        if(detStatus_)detStatus_->setText(msg);QToolTip::showText(QCursor::pos(),msg);
    }
    // After "+ Add Selected Feature" with several ROIs: which ROI should the
    // feature look in? Each ROI is shown as a picture. -1 = cancelled.
    int chooseRoiForFeature(const QString&feature,int current){
        const auto&rois=windows_[active_].rois;
        QDialog dlg(this);dlg.setWindowTitle("Select the ROI");auto*v=new QVBoxLayout(&dlg);
        auto*head=new QLabel(QString("<b>Select the ROI</b> that <b>%1</b> should look in:").arg(feature.toHtmlEscaped()));head->setWordWrap(true);v->addWidget(head);
        auto*list=new QListWidget;list->setViewMode(QListView::IconMode);list->setIconSize(QSize(S(170),S(130)));list->setResizeMode(QListView::Adjust);
        list->setMovement(QListView::Static);list->setSpacing(S(8));list->setMinimumSize(S(620),S(330));v->addWidget(list,1);
        for(const auto&r:rois){auto*it=new QListWidgetItem(QString("ROI %1").arg(r.id));
            if(!original_.empty()){const cv::Mat crop=roiImage(original_,r);if(!crop.empty())it->setIcon(QPixmap::fromImage(qimage(crop)).scaled(S(170),S(130),Qt::KeepAspectRatio,Qt::SmoothTransformation));}
            list->addItem(it);}
        list->setCurrentRow(qBound(0,current,rois.size()-1));
        v->addWidget(new QLabel("You can change it later in the feature's parameters."));
        QDialogButtonBox buttons(QDialogButtonBox::Ok|QDialogButtonBox::Cancel);v->addWidget(&buttons);
        connect(&buttons,&QDialogButtonBox::accepted,&dlg,&QDialog::accept);connect(&buttons,&QDialogButtonBox::rejected,&dlg,&QDialog::reject);
        connect(list,&QListWidget::itemDoubleClicked,&dlg,&QDialog::accept);
        return dlg.exec()==QDialog::Accepted?list->currentRow():-1;
    }
    // The selected feature in its own big window: its parameters (for the OCR
    // Tool: Settings and Teach) beside the image and the info table, with
    // "Back to Detection". The page's own widgets move into the window and back,
    // so everything works there exactly as on the page.
    void openToolWindow(){
        if(toolWindowOpen_||!detParamBox_||!detRightPanel_||!detAdded_)return;
        const int i=detAdded_->currentRow();const auto&d=windows_[active_].detections;if(i<0||i>=d.size())return;
        toolWindowOpen_=true;
        const QList<int> bodySizes=detBody_->sizes();const int rightAt=detBody_->indexOf(detRightPanel_);const int paramAt=detMiddleLayout_->indexOf(detParamBox_);
        QDialog dlg(this);dlg.setWindowTitle(detectionDisplayName(d[i])+"  -  "+windows_[active_].name);
        auto*v=new QVBoxLayout(&dlg);auto*top=new QHBoxLayout;v->addLayout(top);
        auto*back=btn(QString::fromUtf8("\u2190  Back to Detection"),true);back->setToolTip("Close this window and return to the Detection page (Esc)");top->addWidget(back);
        auto*title=new QLabel(QString("<b>%1</b> &nbsp;·&nbsp; %2").arg(detectionDisplayName(d[i]).toHtmlEscaped(),windows_[active_].name.toHtmlEscaped()));
        title->setStyleSheet("font-size:13pt;");top->addSpacing(S(12));top->addWidget(title,1);
        auto*split=new QSplitter(Qt::Horizontal);split->setChildrenCollapsible(false);v->addWidget(split,1);
        split->addWidget(detParamBox_);split->addWidget(detRightPanel_);detParamBox_->show();detRightPanel_->show();
        split->setStretchFactor(0,0);split->setStretchFactor(1,1);split->setSizes({S(480),S(1100)});
        connect(back,&QPushButton::clicked,&dlg,&QDialog::accept);
        const QRect screen=QGuiApplication::primaryScreen()?QGuiApplication::primaryScreen()->availableGeometry():QRect(0,0,1600,900);
        dlg.resize(int(screen.width()*0.94),int(screen.height()*0.9));
        QTimer::singleShot(200,&dlg,[this,split]{const int w=split->width();split->setSizes({std::max(S(440),w*36/100),std::max(S(500),w*64/100)});if(detLineView_)detLineView_->fitImage();});
        dlg.exec();
        detMiddleLayout_->insertWidget(paramAt<0?detMiddleLayout_->count():paramAt,detParamBox_,4);
        detBody_->insertWidget(rightAt<0?detBody_->count():rightAt,detRightPanel_);detBody_->setSizes(bodySizes);
        toolWindowOpen_=false;
        QTimer::singleShot(0,this,[this]{if(detLineView_)detLineView_->fitImage();});
    }
    void refreshDetectionPreviewBody(bool teachGray){
        if(!detLineView_)return;if(original_.empty()){detLineView_->showImage(cv::Mat());if(detStatus_)detStatus_->setText("Assigned image source is missing");if(measurementTable_)measurementTable_->setRowCount(0);return;}
        if(measurementTable_){
            measurementTable_->clearSpans();
            measurementTable_->setRowCount(0);
            measurementTable_->hideColumn(4);
            measurementTable_->hideColumn(5);
            measurementTable_->setEditTriggers(QAbstractItemView::NoEditTriggers);
            measurementTable_->setSelectionMode(QAbstractItemView::NoSelection);
        }
        int selected=detAdded_->currentRow();auto&features=windows_[active_].detections;
        if(selected>=0&&selected<features.size()&&isCalibration(features[selected])){
            double k=calibrationScale(windows_[active_]);detLineView_->setFitRegion();detLineView_->showImage(original_,true);detLineResult_->setVisible(true);
            QString info=k>0?QString("Calibration active: 1 px = %1 mm").arg(k,0,'g',12):"Calibration inactive: enter positive reference lengths and enable the feature";
            detLineResult_->setText(info);detStatus_->setText(info);return;
        }
        int roiIndex=-1;
        if(selected>=0 && selected<features.size()){
            for(int k=0;k<windows_[active_].rois.size();++k)
                if(windows_[active_].rois[k].id==features[selected].roiId){roiIndex=k;break;}
        } else roiIndex=detRoi_->currentIndex();
        if(roiIndex<0||roiIndex>=windows_[active_].rois.size()){
            detLineView_->setFitRegion();
            detLineView_->showImage(original_,true);
            detLineResult_->clear();
            detStatus_->setText(windows_[active_].rois.isEmpty()?"No ROI configured. Add an ROI on the ROI Selection page.":"Select a valid ROI for this detection feature.");
            return;
        }
        const auto& roi=windows_[active_].rois[roiIndex];
        const cv::Rect crop=roiCropBox(roi,original_.size());
        if(crop.empty()){detLineView_->showImage(cv::Mat());detStatus_->setText("ROI outside image");return;}
        const cv::Mat mask=roiMask(original_.size(),roi);
        const cv::Rect visible=cv::boundingRect(mask(crop));
        cv::Mat region=cv::Mat::zeros(crop.size(),original_.type());
        original_(crop).copyTo(region,mask(crop));
        const QRectF roiBounds(visible.x,visible.y,visible.width,visible.height);
        cv::Mat out;std::string err;
        const auto& steps=windows_[active_].steps;
        if(!run_pipeline(region,steps,out,err)){
            detStatus_->setText("Preprocessing failed: "+QString::fromStdString(err));
            detLineView_->setFitRegion(roiBounds);
            detLineView_->showImage(region,true);
            return;
        }
        const bool sameFrame=out.size()==region.size()&&std::none_of(steps.begin(),steps.end(),[](const sv_preprocessing_step& step){
            return step.enabled&&(step.op==Op::Mirror||step.op==Op::Rotate||step.op==Op::CropROI||
                                  step.op==Op::Affine||step.op==Op::Perspective);
        });
        // Fit visually without changing the scene coordinates used by ROI handles.
        detLineView_->setFitRegion(sameFrame?roiBounds:QRectF());
        bool isLine=selected>=0&&selected<features.size()&&features[selected].name=="Line Existence";
        bool isCircle=selected>=0&&selected<features.size()&&features[selected].name=="Circle Existence";
        detLineView_->setVisible(true);detLineResult_->setVisible(isLine||isCircle|| (selected>=0&&selected<features.size()&&(vizcat::supported(features[selected].name)||features[selected].name=="OCR Tool"||features[selected].name=="Code Detection"||sv_deep_learning::modelOf(features[selected].name,nullptr))));
        if(selected>=0&&selected<features.size()&&features[selected].name=="OCR Tool"){
            auto&f=features[selected];
            if(f.ocrRect.size.width<=0||f.ocrRect.size.height<=0)
                f.ocrRect=cv::RotatedRect(cv::Point2f(out.cols/2.f,out.rows/2.f),cv::Size2f(std::max(16.f,out.cols*.5f),std::max(16.f,out.rows*.2f)),0);
            cv::Mat overlay=vizalg::bgr(out);
            if(ocrTeachActive_){
                detLineResult_->setText(QString("Teaching from <b>%1</b>. Keep the box on one row; change the image on the Import page.").arg(QFileInfo(blockImagePath(active_)).fileName().toHtmlEscaped()));
                detStatus_->clear();
            }else{
                QApplication::setOverrideCursor(Qt::WaitCursor);
                const auto r=sv_ocr_tool::run(f.instanceId,out,f.ocrRect,f.extraParams,f.textParams,f.roiAlignment,double(original_.total()),overlay,[](const cv::Point2f&p){return p;});
                QApplication::restoreOverrideCursor();
                // The engine's own explanation goes with the verdict: it is what says
                // what to change (e.g. use Bypass, tighten the box).
                // One short line under the image; the engine's full explanation
                // (what to change, which engine ran) is its tooltip.
                detLineResult_->setText(ocrResultLine(r));detLineResult_->setToolTip(ocrMessage(r));
                detStatus_->clear();
                populateMeasurementRows(ocrEntries(r));updateMeasurementRows();
            }
            detLineView_->showImage(overlay,true);
            ROI box;box.id=992;box.type=1;box.center=QPointF(f.ocrRect.center.x,f.ocrRect.center.y);
            box.width=f.ocrRect.size.width;box.height=f.ocrRect.size.height;box.angle=f.ocrRect.angle;
            auto*item=detLineView_->addROI(box);item->notifyOnReleaseOnly=true;item->setSelected(true);
            item->setToolTip("OCR region: put it round ONE row of text; the red handle points at the TOP of the text.");
            item->changed=[this,item,selected]{
                if(selected<0||selected>=windows_[active_].detections.size()||detAdded_->currentRow()!=selected)return;
                auto&f=windows_[active_].detections[selected];
                f.ocrRect=cv::RotatedRect(cv::Point2f(item->roi.center.x(),item->roi.center.y()),cv::Size2f(item->roi.width,item->roi.height),item->roi.angle);
                detLineTimer_->start();
            };
        }else if(selected>=0&&selected<features.size()&&features[selected].name=="Code Detection"){
            auto&f=features[selected];
            if(f.codeRect.size.width<=0||f.codeRect.size.height<=0)
                f.codeRect=cv::RotatedRect(cv::Point2f(out.cols/2.f,out.rows/2.f),cv::Size2f(std::max(16.f,out.cols*.8f),std::max(16.f,out.rows*.8f)),0);
            cv::Mat overlay=vizalg::bgr(out);
            QApplication::setOverrideCursor(Qt::WaitCursor);
            const auto r=sv_code_detection::run(f.instanceId,out,f.codeRect,f.extraParams,f.textParams,overlay,[](const cv::Point2f&p){return p;});
            QApplication::restoreOverrideCursor();
            detLineResult_->setText(codeMessage(r));
            detStatus_->setText("Code Detection: "+r.summary);
            populateMeasurementRows(codeEntries(r));updateMeasurementRows();
            detLineView_->showImage(overlay,true);
            ROI box;box.id=993;box.type=1;box.center=QPointF(f.codeRect.center.x,f.codeRect.center.y);
            box.width=f.codeRect.size.width;box.height=f.codeRect.size.height;box.angle=f.codeRect.angle;
            auto*item=detLineView_->addROI(box);item->notifyOnReleaseOnly=true;item->setSelected(true);
            item->setToolTip("Detection area: keep it a little larger than the code, including its quiet zone.");
            item->changed=[this,item,selected]{
                if(selected<0||selected>=windows_[active_].detections.size()||detAdded_->currentRow()!=selected)return;
                auto&f=windows_[active_].detections[selected];
                f.codeRect=cv::RotatedRect(cv::Point2f(item->roi.center.x(),item->roi.center.y()),cv::Size2f(item->roi.width,item->roi.height),item->roi.angle);
                detLineTimer_->start();
            };
        }else if(sv_deep_learning::Model dm;selected>=0&&selected<features.size()&&sv_deep_learning::modelOf(features[selected].name,&dm)){
            // The model runs on the whole ROI; the first run after choosing a model loads it.
            auto&f=features[selected];
            cv::Mat overlay=vizalg::bgr(out);
            QApplication::setOverrideCursor(Qt::WaitCursor);
            // First run of this model/engine: say so and let the screen repaint
            // (the file dialog closes) before the multi-second load blocks it.
            const QString modelFile=f.textParams.value(sv_deep_learning::kModelText);
            const QString loadKey=QString("%1|%2|%3").arg(QString::number(f.instanceId),modelFile,QString::number(f.extraParams.value(sv_deep_learning::kEngineSlot)));
            if(!modelFile.trimmed().isEmpty()&&!dlLoaded_.contains(loadKey)){
                detStatus_->setText(f.name+": loading "+QFileInfo(modelFile).fileName()+" - the first load takes a few seconds...");
                detLineResult_->setText("Loading the model into the inference engine(s)...");
                dlLoading_=true;qApp->processEvents(QEventLoop::ExcludeUserInputEvents);dlLoading_=false;
            }
            const auto r=sv_deep_learning::run(dm,f.instanceId,out,f.extraParams,f.textParams,overlay,[](const cv::Point2f&p){return p;});
            if(r.ran)dlLoaded_.insert(loadKey);
            QApplication::restoreOverrideCursor();
            detLineResult_->setText(dlMessage(r,f.extraParams));
            detStatus_->setText(f.name+": "+r.summary);
            populateMeasurementRows(dlEntries(dm,r));updateMeasurementRows();
            detLineView_->showImage(overlay,true);
        }else if(selected>=0&&selected<features.size()&&features[selected].name=="Color Patch Count"){
            auto& f=features[selected];f.colorSamples.resize(f.patchMaster.colors.size());
            if(f.colorRect.empty()){int w=std::max(1,out.cols*3/4),h=std::max(1,out.rows*3/4);f.colorRect=cv::Rect((out.cols-w)/2,(out.rows-h)/2,w,h);}
            for(size_t k=0;k<f.colorSamples.size();++k)if(f.colorSamples[k].empty()){int w=std::max(1,out.cols/9),h=std::max(1,out.rows/9);f.colorSamples[k]=cv::Rect(std::min(out.cols-w,int(k%4)*out.cols/4),std::min(out.rows-h,int(k/4)*out.rows/4),w,h);}
            for(size_t k=0;k<f.patchMaster.shields.size();++k)if(f.patchMaster.shields[k].empty()){
                int x=f.colorRect.x+int(k)*f.colorRect.width/5,y=f.colorRect.y,w=std::max(1,f.colorRect.width/6),h=std::max(1,f.colorRect.height/6);f.patchMaster.shields[k]={{x,y},{x+w,y},{x+w,y+h},{x,y+h}};
            }
            QString teachStatus;
            if(teachGray){int k=f.colorEdit-1;if(k>=0&&k<int(f.colorSamples.size())&&sv_color_patch_count::teach(out,f.colorSamples[k],f.patchMaster.colors[k]))teachStatus="Taught "+patchName(f,k)+" | ";else teachStatus="Select a usable sample ROI first | ";}
            auto r=runPatchCount(out,f);detLineView_->showImage(r.overlay.empty()?out:r.overlay,true);
            detLineResult_->setText(teachStatus+QString::fromStdString(r.message));detStatus_->setText("Color Patch Count: "+teachStatus+QString::fromStdString(r.message));populateMeasurementRows(r.measurements);
            for(int index=0;index<=int(f.colorSamples.size());++index){
                auto rect=index==0?f.colorRect:f.colorSamples[index-1];ROI box;box.id=992+index;box.type=0;box.center=QPointF(rect.x+rect.width/2.,rect.y+rect.height/2.);box.width=rect.width;box.height=rect.height;
                auto* item=detLineView_->addROI(box);item->notifyOnReleaseOnly=true;item->preciseRectHit=true;item->outlineColor=index==0?QColor("#ffa500"):QColor("#ff00ff");item->roiLabel=index==0?"Detection area":patchName(f,index-1);item->setZValue(index==f.colorEdit?6:index==0?4:5);item->setSelected(index==f.colorEdit);
                item->pressed=[this,item,selected,index]{if(detAdded_->currentRow()!=selected)return;detLineTimer_->stop();auto&f=windows_[active_].detections[selected];f.colorEdit=index;if(auto* cb=findChild<QComboBox*>("patchRoiEditor")){QSignalBlocker b(cb);cb->setCurrentIndex(index);}item->scene()->clearSelection();item->setSelected(true);for(auto* other:detLineView_->items)other->setZValue(other==item?6:other->roi.id==992?4:5);};
                item->changed=[this,item,selected,index]{if(detAdded_->currentRow()!=selected)return;auto& f=windows_[active_].detections[selected];int w=std::max(1,int(std::round(item->roi.width))),h=std::max(1,int(std::round(item->roi.height)));cv::Rect r(int(std::round(item->roi.center.x()-w/2.)),int(std::round(item->roi.center.y()-h/2.)),w,h);if(index==0)f.colorRect=r;else f.colorSamples[index-1]=r;detLineTimer_->start();};
            }
            for(int k=0;k<int(f.patchMaster.shields.size());++k){
                QPolygonF p;for(auto q:f.patchMaster.shields[k])p<<QPointF(q.x,q.y);
                auto* item=new ShieldItem(p);detLineView_->scene()->addItem(item);
                item->pressed=[this]{detLineTimer_->stop();};
                item->changed=[this,item,selected,k]{if(detAdded_->currentRow()!=selected)return;auto& points=windows_[active_].detections[selected].patchMaster.shields[k];points.clear();for(auto q:item->polygon()){auto s=item->mapToScene(q);points.emplace_back(int(std::round(s.x())),int(std::round(s.y())));}detLineTimer_->start();};
            }
        }else if(selected>=0&&selected<features.size()&&features[selected].name=="Color Measurement"){
            auto&f=features[selected];
            if(f.colorRect.empty()){int w=std::max(1,out.cols/3),h=std::max(1,out.rows/3);f.colorRect=cv::Rect((out.cols-w)/2,(out.rows-h)/2,w,h);}
            auto r=runColorMeasurement(out,f,false);
            detLineView_->showImage(r.overlay.empty()?out:r.overlay,true);
            detLineResult_->setText(QString::fromStdString(r.message));
            detStatus_->setText("Color Measurement: "+QString::fromStdString(r.message));
            populateMeasurementRows(r.measurements);
            ROI box;box.id=992;box.type=0;box.center=QPointF(f.colorRect.x+f.colorRect.width/2.,f.colorRect.y+f.colorRect.height/2.);box.width=f.colorRect.width;box.height=f.colorRect.height;
            auto*item=detLineView_->addROI(box);item->notifyOnReleaseOnly=true;item->preciseRectHit=true;item->outlineColor=QColor("#ffa500");item->roiLabel="Detection area";item->setSelected(true);
            item->changed=[this,item,selected]{
                if(selected<0||selected>=windows_[active_].detections.size()||detAdded_->currentRow()!=selected)return;
                auto&f=windows_[active_].detections[selected];
                int w=std::max(1,int(std::round(item->roi.width))),h=std::max(1,int(std::round(item->roi.height)));
                f.colorRect=cv::Rect(int(std::round(item->roi.center.x()-w/2.)),int(std::round(item->roi.center.y()-h/2.)),w,h);
                detLineTimer_->start();
            };
        }else if(selected>=0&&selected<features.size()&&(features[selected].name=="Color Count"||features[selected].name=="Color Contrast"||features[selected].name=="Color Recognition")){
            auto&f=features[selected];
            const bool contrast=f.name=="Color Contrast";
            const bool recognition=f.name=="Color Recognition";
            if(contrast&&f.colorSamples.size()!=1)f.colorSamples.resize(1);
            if(f.colorRect.empty()){int w=std::max(1,out.cols*3/4),h=std::max(1,out.rows*3/4);f.colorRect=cv::Rect((out.cols-w)/2,(out.rows-h)/2,w,h);}
            for(size_t j=0;j<f.colorSamples.size();++j)if(f.colorSamples[j].empty()){
                int w=std::max(1,out.cols/8),h=std::max(1,out.rows/8);
                int x=std::min(out.cols-w,int(j%4)*out.cols/4+out.cols/16),y=std::min(out.rows-h,int(j/4)*out.rows/4+out.rows/16);
                f.colorSamples[j]=cv::Rect(x,y,w,h);
            }
            auto r=recognition?runColorRecognition(out,f,teachGray,false):contrast?runColorContrast(out,f,teachGray,false):runColorCount(out,f,teachGray,false);
            cv::Mat display=r.overlay.empty()?vizalg::bgr(out):r.overlay;
            detLineView_->showImage(display,true);
            detLineResult_->setText(QString::fromStdString(r.message));
            detStatus_->setText(recognition?QString("Color Recognition: %1").arg(QString::fromStdString(r.message)):contrast?QString("Color Contrast: %1").arg(QString::fromStdString(r.message)):QString("Color Count: %1 | %2 taught").arg(QString::fromStdString(r.message)).arg(int(f.colorMaster.colors.size())));
            if(contrast)if(auto*label=findChild<QLabel*>("contrastMasterScore"))label->setText(f.contrastMaster.score<0?"Not taught":QString::number(f.contrastMaster.score,'f',2));
            int editing=qBound(0,f.colorEdit,int(f.colorSamples.size()));
            // Every rectangle is a real graphics item, rather than a painted
            // outline. The detection area stays below all colour samples.
            for(int index=0;index<=int(f.colorSamples.size());++index){
            const cv::Rect rect=index==0?f.colorRect:f.colorSamples[index-1];
            ROI box;box.id=992+index;box.type=0;box.center=QPointF(rect.x+rect.width/2.,rect.y+rect.height/2.);box.width=rect.width;box.height=rect.height;
            auto*item=detLineView_->addROI(box);item->notifyOnReleaseOnly=true;
            item->preciseRectHit=true;
            item->outlineColor=index==0?QColor("#ffa500"):QColor("#ff00ff");
            item->roiLabel=index==0?QString("Detection area"):(recognition?f.recognitionNames.value(index-1):contrast?QString("Reference colour"):QString("Color%1").arg(index));
            item->setZValue(contrast?(index==editing?6:5):(index==0?4:(index==editing?6:5)));
            item->setSelected(index==editing);
            item->pressed=[this,item,selected,index,contrast,recognition]{
                if(selected<0||selected>=windows_[active_].detections.size()||detAdded_->currentRow()!=selected)return;
                detLineTimer_->stop();
                auto&f=windows_[active_].detections[selected];f.colorEdit=index;
                if(auto*combo=findChild<QComboBox*>("colorCountRoiEditor")){
                    QSignalBlocker blocker(combo);combo->setCurrentIndex(index);
                }
                if(recognition)if(auto*name=findChild<QLineEdit*>("recognitionName")){name->setEnabled(index>0);name->setText(index>0?f.recognitionNames.value(index-1):QString());}
                if(item->scene())item->scene()->clearSelection();
                item->setSelected(true);
                // Samples sit above the detection rectangle even when the
                // detection rectangle is selected; active sample is topmost.
                for(auto*other:detLineView_->items)other->setZValue(contrast?(other==item?6:5):(other->roi.id==992?4:(other==item?6:5)));
            };
            item->changed=[this,item,selected,index]{
                if(selected<0||selected>=windows_[active_].detections.size()||detAdded_->currentRow()!=selected)return;
                auto&f=windows_[active_].detections[selected];
                int w=std::max(1,int(std::round(item->roi.width))),h=std::max(1,int(std::round(item->roi.height)));
                cv::Rect next(int(std::round(item->roi.center.x()-w/2.)),int(std::round(item->roi.center.y()-h/2.)),w,h);
                if(index==0){if(f.colorRect!=next&&f.name=="Color Contrast")f.contrastMaster.score=-1;f.colorRect=next;}
                else if(index<=int(f.colorSamples.size())&&f.colorSamples[index-1]!=next){f.colorSamples[index-1]=next;f.colorMaster.colors.clear();f.contrastMaster.patch.release();f.contrastMaster.score=-1;if(index<=int(f.recognitionMaster.labels.size()))f.recognitionMaster.labels[index-1].valid=false;}
                detLineTimer_->start();
            };
            }

        }else if(selected>=0&&selected<features.size()&&features[selected].name=="Scratch Detection"){
            auto&f=features[selected];
            if(f.contourRect.empty())f.contourRect=cv::Rect(0,0,out.cols,out.rows);
            vizalg::Config cfg;for(double v:f.extraParams)cfg.p.push_back(v);
            bool safe=region.size()==out.size();
            for(const auto&step:windows_[active_].steps)if(step.enabled&&(step.op==Op::Mirror||step.op==Op::Rotate||step.op==Op::Affine||step.op==Op::Perspective||step.op==Op::CropROI))safe=false;
            auto r=safe?sv_scratch_detection::run(out,region,f.contourRect,cfg):sv_scratch_detection::Result();
            if(!safe)r.message="Scratch detection requires geometry-preserving preprocessing";
            detLineView_->showImage(r.overlay.empty()?out:r.overlay,true);
            detLineResult_->setText(QString::fromStdString(r.message));
            detStatus_->setText("Scratch Detection: "+QString::fromStdString(r.message));
            populateMeasurementRows(r.measurements);
            ROI box;box.id=993;box.type=0;box.center=QPointF(f.contourRect.x+f.contourRect.width/2.,f.contourRect.y+f.contourRect.height/2.);
            box.width=f.contourRect.width;box.height=f.contourRect.height;
            auto*item=detLineView_->addROI(box);item->notifyOnReleaseOnly=true;item->setSelected(true);
            item->changed=[this,item,selected]{
                if(selected<0||selected>=windows_[active_].detections.size()||detAdded_->currentRow()!=selected)return;
                auto&f=windows_[active_].detections[selected];
                int w=std::max(1,int(std::round(item->roi.width))),h=std::max(1,int(std::round(item->roi.height)));
                f.contourRect=cv::Rect(int(std::round(item->roi.center.x()-w/2.)),int(std::round(item->roi.center.y()-h/2.)),w,h);
                detLineTimer_->start();
            };
        }else if(selected>=0&&selected<features.size()&&features[selected].name=="Thread Points"){
            auto& feature = features[selected];
            if (feature.threadRect.empty()) feature.threadRect = cv::Rect(0, 0, out.cols, out.rows);
            auto result = runThreadPoints(out, feature);
            for (const auto& guide : result.guides) {
                if (threadGuideVisible(feature, guide.kind))
                    sv_thread_points::drawGuide(result.overlay, guide);
            }
            detLineView_->showImage(result.overlay.empty() ? out : result.overlay, true);
            QString status = QString::fromStdString(result.message);
            for (const auto& measurement : result.measurements)
                if (!threadMeasurementPass(feature, measurement)) status += " | NG " + QString::fromStdString(measurement.label);
            detLineResult_->setText(status);
            detStatus_->setText("Thread Points: " + status);
            populateMeasurementRows(result.measurements);
            updateMeasurementRows();

            const auto& rect = feature.threadRect;
            ROI box;
            box.id=993;box.type=0;box.center=QPointF(rect.x+rect.width/2.,rect.y+rect.height/2.);
            box.width=rect.width;box.height=rect.height;
            auto* item = detLineView_->addROI(box);
            item->notifyOnReleaseOnly = true;
            item->setSelected(true);
            item->changed = [this,item,selected] {
                auto& detections = windows_[active_].detections;
                if (selected >= detections.size() || detAdded_->currentRow() != selected) return;
                const auto& roi = item->roi;
                detections[selected].threadRect = cv::Rect(
                    qRound(roi.center.x() - roi.width / 2), qRound(roi.center.y() - roi.height / 2),
                    std::max(1, qRound(roi.width)), std::max(1, qRound(roi.height)));
                detLineTimer_->start();
            };
        }else if(selected>=0&&selected<features.size()&&features[selected].name=="Contour Existence"){
            auto&f=features[selected];
            if(f.contourRect.empty())f.contourRect=cv::Rect(0,0,out.cols,out.rows);
            vizalg::Config cfg;for(double v:f.extraParams)cfg.p.push_back(v);
            auto r=sv_contour_existence::run(out,f.contourRect,cfg,f.contourMaster,
                                                teachGray ? &f.contourMaster : nullptr);
            detLineView_->showImage(r.overlay.empty()?out:r.overlay,true);
            detLineResult_->setText(QString::fromStdString(r.message));
            detStatus_->setText("Contour Existence: "+QString::fromStdString(r.message));
            populateMeasurementRows(r.measurements);
            updateMeasurementRows();
            ROI box;box.id=993;box.type=0;box.center=QPointF(f.contourRect.x+f.contourRect.width/2.,f.contourRect.y+f.contourRect.height/2.);
            box.width=f.contourRect.width;box.height=f.contourRect.height;
            auto*item=detLineView_->addROI(box);item->notifyOnReleaseOnly=true;item->setSelected(true);
            item->changed=[this,item,selected]{
                if(selected<0||selected>=windows_[active_].detections.size()||detAdded_->currentRow()!=selected)return;
                auto&f=windows_[active_].detections[selected];
                int w=std::max(1,int(std::round(item->roi.width))),h=std::max(1,int(std::round(item->roi.height)));
                const cv::Rect next(int(std::round(item->roi.center.x()-w/2.)),
                                    int(std::round(item->roi.center.y()-h/2.)),w,h);
                if (next != f.contourRect) {
                    f.contourRect = next;
                    f.contourMaster.points.clear();
                }
                detLineTimer_->start();
            };
        }else if(selected>=0&&selected<features.size()&&features[selected].name=="Contour Match"){
            auto&f=features[selected];
            if(f.contourRect.empty()){
                int w=std::max(1,out.cols*3/4),h=std::max(1,out.rows*3/4);
                f.contourRect=cv::Rect((out.cols-w)/2,(out.rows-h)/2,w,h);
            }
            const int rank = int(f.extraParams.value(1, 1));
            auto r = sv_contour_match::run(out, f.contourRect, f.contourMaster,
                                           teachGray, contourMatchLimits(f), rank);
            detLineView_->showImage(r.overlay.empty()?out:r.overlay,true);
            detLineResult_->setText(QString::fromStdString(r.message));
            detStatus_->setText(QString("Contour Match: %1").arg(QString::fromStdString(r.message)));
            ROI box;box.id=993;box.type=0;box.center=QPointF(f.contourRect.x+f.contourRect.width/2.,f.contourRect.y+f.contourRect.height/2.);
            box.width=f.contourRect.width;box.height=f.contourRect.height;
            auto*item=detLineView_->addROI(box);item->notifyOnReleaseOnly=true;item->setSelected(true);
            item->changed=[this,item,selected]{
                if(selected<0||selected>=windows_[active_].detections.size()||detAdded_->currentRow()!=selected)return;
                auto&f=windows_[active_].detections[selected];
                int w=std::max(1,int(std::round(item->roi.width))),h=std::max(1,int(std::round(item->roi.height)));
                cv::Rect next(int(std::round(item->roi.center.x()-w/2.)),int(std::round(item->roi.center.y()-h/2.)),w,h);
                if(next!=f.contourRect){f.contourRect=next;f.contourMaster.points.clear();}
                detLineTimer_->start();
            };
        }else if(selected>=0&&selected<features.size()&&features[selected].name=="Template Match"){
            auto&f=features[selected];
            if(f.templateRect.size.width<=0||f.templateRect.size.height<=0)
                f.templateRect=cv::RotatedRect(cv::Point2f(out.cols/2.f,out.rows/2.f),cv::Size2f(out.cols*.5f,out.rows*.5f),0);
            int margin=f.extraParams.isEmpty()?12:int(f.extraParams[0]);
            auto r=sv_template_match::run(out,f.templateRect,f.templateMaster,teachGray,margin,f.minValue,f.maxValue);
            detLineView_->showImage(r.overlay.empty()?out:r.overlay,true);
            detLineResult_->setText(QString::fromStdString(r.message));
            detStatus_->setText(QString("Template Match: %1").arg(QString::fromStdString(r.message)));
            ROI box;box.id=994;box.type=1;box.center=QPointF(f.templateRect.center.x,f.templateRect.center.y);
            box.width=f.templateRect.size.width;box.height=f.templateRect.size.height;box.angle=f.templateRect.angle;
            auto*item=detLineView_->addROI(box);item->notifyOnReleaseOnly=true;item->setSelected(true);
            item->changed=[this,item,selected]{
                if(selected<0||selected>=windows_[active_].detections.size()||detAdded_->currentRow()!=selected)return;
                auto&f=windows_[active_].detections[selected];
                cv::RotatedRect next(cv::Point2f(item->roi.center.x(),item->roi.center.y()),cv::Size2f(item->roi.width,item->roi.height),item->roi.angle);
                if(cv::norm(next.center-f.templateRect.center)>.001||std::abs(next.size.width-f.templateRect.size.width)>.001||
                   std::abs(next.size.height-f.templateRect.size.height)>.001||std::abs(next.angle-f.templateRect.angle)>.001){
                    f.templateRect=next;f.templateMaster=sv_template_match::Master();
                }
                detLineTimer_->start();
            };
        }else if(selected>=0&&selected<features.size()&&features[selected].name=="Gray Area"){
            auto&f=features[selected];
            if(f.grayRect.empty()){
                int w=std::max(1,out.cols/2),h=std::max(1,out.rows/2);
                f.grayRect=cv::Rect((out.cols-w)/2,(out.rows-h)/2,w,h);
            }
            vizalg::Config cfg;for(double v:f.extraParams)cfg.p.push_back(v);
            auto r=sv_gray_area::run(out,cfg,f.grayRect,f.grayMasterArea,teachGray,f.minValue,f.maxValue);
            detLineView_->showImage(r.overlay.empty()?out:r.overlay,true);
            detLineResult_->setText(QString::fromStdString(r.message)+QString(" | Master: %1 px | %2").arg(f.grayMasterArea).arg(r.pass?"OK":"NG"));
            detStatus_->setText("Gray Area: "+QString::fromStdString(r.message));
            ROI rect;rect.id=995;rect.type=0;
            rect.center=QPointF(f.grayRect.x+f.grayRect.width/2.,f.grayRect.y+f.grayRect.height/2.);
            rect.width=f.grayRect.width;rect.height=f.grayRect.height;
            auto*item=detLineView_->addROI(rect);item->notifyOnReleaseOnly=true;item->setSelected(true);
            item->changed=[this,item,selected]{
                if(selected<0||selected>=windows_[active_].detections.size()||detAdded_->currentRow()!=selected)return;
                auto&f=windows_[active_].detections[selected];
                int w=std::max(1,int(std::round(item->roi.width))),h=std::max(1,int(std::round(item->roi.height)));
                f.grayRect=cv::Rect(int(std::round(item->roi.center.x()-w/2.)),int(std::round(item->roi.center.y()-h/2.)),w,h);
                detLineTimer_->start();
            };
        }else if(selected>=0&&selected<features.size()&&features[selected].name=="Spot Existence"){
            auto &f=features[selected];
            if(f.spotRect.area()<=0 || (f.spotRect & cv::Rect(0,0,out.cols,out.rows)).area()<=0){
                int side=std::max(12,std::min(out.cols,out.rows)/2);
                f.spotRect=cv::Rect(std::max(0,(out.cols-side)/2),std::max(0,(out.rows-side)/2),side,side);
            }
            sv_spot::Args a;a.roi=f.spotRect;
            if(f.extraParams.size()>0)a.minArea=int(f.extraParams[0]);
            if(f.extraParams.size()>1)a.maxArea=int(f.extraParams[1]);
            if(f.extraParams.size()>2)a.countThreshold=int(f.extraParams[2]);
            if(f.extraParams.size()>3)a.existOK=f.extraParams[3]!=0;
            auto r=sv_spot::run(out,a);
            detLineView_->showImage(r.overlay.empty()?vizalg::bgr(out):r.overlay,true);
            detLineResult_->setText(QString::fromStdString(r.message));
            detStatus_->setText(QString("Spot Existence: %1").arg(QString::fromStdString(r.message)));
            ROI sq;sq.id=996;sq.type=0;sq.center=QPointF(f.spotRect.x+f.spotRect.width/2.0,f.spotRect.y+f.spotRect.height/2.0);
            sq.width=f.spotRect.width;sq.height=f.spotRect.height;
            auto*item=detLineView_->addROI(sq);item->notifyOnReleaseOnly=true;item->setSelected(true);
            item->changed=[this,item,selected]{
                if(selected<0||selected>=windows_[active_].detections.size()||detAdded_->currentRow()!=selected)return;
                auto&feature=windows_[active_].detections[selected];
                const int side=std::max(8,int(std::round(std::max(item->roi.width,item->roi.height))));
                feature.spotRect=cv::Rect(int(std::round(item->roi.center.x()-side/2.0)),int(std::round(item->roi.center.y()-side/2.0)),side,side);
                detLineTimer_->start();
            };
        }else if(selected>=0&&selected<features.size()&&vizcat::supported(features[selected].name)){
            auto &f=features[selected];vizalg::Config cfg;for(double v:f.extraParams)cfg.p.push_back(v);
            vizalg::Result r;auto&model=trainedModels_[f.instanceId];
            if(f.edgeCenter.x<0 || f.edgeCenter.y<0 || f.edgeCenter.x>=out.cols || f.edgeCenter.y>=out.rows){
                f.edgeCenter=cv::Point2f(out.cols/2.f,out.rows/2.f);
                const double m=std::min(out.cols,out.rows);
                f.edgeInner=m*0.23; f.edgeOuter=m*0.46;
            }
            cfg.center=f.edgeCenter;cfg.innerRadius=f.edgeInner;cfg.outerRadius=f.edgeOuter;
            r=vizalg::edge_count(out,cfg,model,false);
            detLineView_->showImage(r.overlay,true);detLineResult_->setText(QString::fromStdString(r.message));
            ROI ring;ring.id=997;ring.type=3;ring.center=QPointF(f.edgeCenter.x,f.edgeCenter.y);
            ring.width=ring.height=2*f.edgeOuter;ring.inner=f.edgeInner;
            auto* item=detLineView_->addROI(ring);item->notifyOnReleaseOnly=true;item->setSelected(true);
            item->changed=[this,item,selected]{
                if(selected<0||selected>=windows_[active_].detections.size()||detAdded_->currentRow()!=selected)return;
                auto&edge=windows_[active_].detections[selected];
                edge.edgeCenter=cv::Point2f(item->roi.center.x(),item->roi.center.y());
                edge.edgeInner=item->roi.inner;edge.edgeOuter=item->roi.width/2.0;
                detLineTimer_->start();
            };
            detStatus_->setText(QString("%1: %2").arg(f.name,QString::fromStdString(r.message)));
        }else if(isLine){
            auto &feature=features[selected];
            // Geometry is stored by the ROI changed callback for THIS instance.
            if(feature.line.search.size.width<=0 || feature.line.search.size.height<=0 ||
               feature.line.search.center.x<0 || feature.line.search.center.y<0 ||
               feature.line.search.center.x>=out.cols || feature.line.search.center.y>=out.rows){
                feature.line.search=cv::RotatedRect(cv::Point2f(out.cols/2.f,out.rows/2.f),cv::Size2f(std::max(25.f,out.cols*0.35f),std::max(25.f,out.rows*0.30f)),0);
            }
            auto res=ns_sv_line_detection::run(out,feature.line);
            vision_measure::LineGeometry geo;
            geo.valid=res.edge_points.size()>=2;
            geo.a=res.a;geo.b=res.b;geo.points=res.edge_points;geo.rate=res.rate;
            populateMeasurementRows(vision_measure::lineMeasurements(geo));
            updateMeasurementRows();
            detLineResult_->setText(QString::fromStdString(res.message));
            detLineView_->showImage(res.overlay,true);
            ROI tool;tool.id=999;tool.type=1;tool.center=QPointF(feature.line.search.center.x,feature.line.search.center.y);tool.width=feature.line.search.size.width;tool.height=feature.line.search.size.height;tool.angle=feature.line.search.angle;
            ROIItem*item=detLineView_->addROI(tool);
            item->notifyOnReleaseOnly=true; // keep item alive throughout drag; rerun detector only on release
            item->setSelected(true);
            item->changed=[this,item,selected]{
                if(selected<0||selected>=windows_[active_].detections.size() || detAdded_->currentRow()!=selected)return;
                auto &a=windows_[active_].detections[selected].line;
                a.search=cv::RotatedRect(cv::Point2f(item->roi.center.x(),item->roi.center.y()),cv::Size2f(item->roi.width,item->roi.height),item->roi.angle);
                detLineTimer_->start();
            };
            detStatus_->setText(QString("Line %1 | Rate %2% | %3 samples | Window %4 / ROI %5")
                .arg(res.decision==1?"OK":"NG").arg(res.rate,0,'f',1).arg(res.scans)
                .arg(windows_[active_].name).arg(windows_[active_].rois[roiIndex].id));
        }else if(isCircle){
            auto& feature=features[selected];
            // Never copy a previous instance's displayed ROI into this feature.
            if(feature.circle.center.x<0||feature.circle.center.y<0||feature.circle.center.x>=out.cols||feature.circle.center.y>=out.rows){
                feature.circle.center=cv::Point2f(out.cols/2.f,out.rows/2.f);
                double m=std::min(out.cols,out.rows);feature.circle.c1_rad=m*.15;feature.circle.c2_rad=m*.43;
            }
            auto result=ns_circle_pa::run(out,feature.circle);
            vision_measure::CircleGeometry geo;
            geo.valid=result.fitted_radius>0&&result.used_points>=3;
            geo.center=result.fitted_center;geo.radius=result.fitted_radius;
            geo.points=result.edge_points;geo.rate=result.rate;
            populateMeasurementRows(vision_measure::circleMeasurements(geo));
            updateMeasurementRows();
            detLineResult_->setText(QString::fromStdString(result.message));
            detLineView_->showImage(result.overlay,true);
            ROI ring;ring.id=998;ring.type=3;ring.center=QPointF(feature.circle.center.x,feature.circle.center.y);
            ring.width=ring.height=feature.circle.c2_rad*2;ring.inner=feature.circle.c1_rad;
            auto* item=detLineView_->addROI(ring);item->notifyOnReleaseOnly=true;item->setSelected(true);
            item->changed=[this,item,selected]{
                if(selected<0||selected>=windows_[active_].detections.size() || detAdded_->currentRow()!=selected)return;
                auto& a=windows_[active_].detections[selected].circle;
                a.center=cv::Point2f(item->roi.center.x(),item->roi.center.y());
                a.c1_rad=item->roi.inner;a.c2_rad=item->roi.width/2.;
                detLineTimer_->start();
            };
            detStatus_->setText(QString("Circle %1 | Diameter %2 px | Rate %3% | %4/%5 scans")
              .arg(result.decision==1?"OK":"NG").arg(result.diameter,0,'f',2).arg(result.rate,0,'f',1)
              .arg(result.used_points).arg(feature.circle.scan_count));
        }else{
            detLineView_->showImage(out,true);
            detStatus_->setText(QString("Window: %1 | ROI %2 | %3 × %4 | Select Line Existence to run line detection.")
                .arg(windows_[active_].name).arg(windows_[active_].rois[roiIndex].id).arg(out.cols).arg(out.rows));
        }
    }

    // Relationships are stored per window, referencing immutable detection instance IDs.
    const DetectionFeature* relationshipFeature(int id)const{
        for(const auto&d:windows_[active_].detections)if(d.instanceId==id)return &d;
        return nullptr;
    }
    QString geometryType(const DetectionFeature*d)const{
        if(!d)return {};
        if(d->name=="Line Existence")return "line";
        if(d->name=="Circle Existence")return "circle";
        if(d->name=="Contour Existence")return "contour";
        return {};
    }
    QString relationGroup(const DetectionFeature*a,const DetectionFeature*b)const{
        QString x=geometryType(a),y=geometryType(b);
        if(x=="line"&&y=="line")return "line_line";
        if(x=="circle"&&y=="circle")return "circle_circle";
        if((x=="line"&&y=="circle")||(x=="circle"&&y=="line"))return "line_circle";
        if(x=="contour"&&y=="contour")return "contour_contour";
        if((x=="contour"&&y=="circle")||(x=="circle"&&y=="contour"))return "contour_circle";
        if((x=="contour"&&y=="line")||(x=="line"&&y=="contour"))return "contour_line";
        return {};
    }
    int nextRelationshipId(const InspectWindow&){return nextRelationshipId_++;}
    static QString relKey(int id,const QString&metric){return QString::number(id)+":"+metric;}
    struct RelNumber {double value=vision_rel::nan();QString unit;double scale=0;};
    static RelNumber derivedNumber(const RelationshipPair&p,const QHash<QString,RelNumber>&values){
        if(!values.contains(p.sourceA)||!values.contains(p.sourceB))return {};
        auto a=values.value(p.sourceA),b=values.value(p.sourceB);RelNumber r;
        if(!std::isfinite(a.value)||!std::isfinite(b.value)||a.unit!=b.unit)return r;
        r.unit=a.unit;
        r.scale=sharedPositiveScale(a.scale,b.scale);
        if(p.operation=="Difference")r.value=a.value-b.value;
        else if(p.operation=="Absolute difference")r.value=std::abs(a.value-b.value);
        else if(p.operation=="Sum")r.value=a.value+b.value;
        else if(p.operation=="Average")r.value=(a.value+b.value)/2.0;
        else if(p.operation=="Minimum")r.value=std::min(a.value,b.value);
        else if(p.operation=="Maximum")r.value=std::max(a.value,b.value);
        else if(p.operation=="Ratio"&&std::abs(b.value)>1e-12){r.value=a.value/b.value;r.unit="ratio";}
        return r;
    }
    void editDerivedRelationship(int index){
        auto&w=windows_[active_];RelationshipPair p;if(index>=0)p=w.relationships[index];
        QDialog dlg(this);dlg.setWindowTitle("Derived relationship from earlier measurements");QFormLayout form(&dlg);
        QLineEdit name(p.name);QComboBox a,b,op;op.addItems({"Difference","Absolute difference","Sum","Average","Minimum","Maximum","Ratio"});
        int stop=index<0?w.relationships.size():index;
        for(int i=0;i<stop;++i){const auto&prior=w.relationships[i];if(!prior.active)continue;
            auto append=[&](QString key,QString label){QString text=QString("R%1 / %2").arg(prior.id).arg(label);a.addItem(text,relKey(prior.id,key));b.addItem(text,relKey(prior.id,key));};
            if(!prior.operation.isEmpty())append("value",prior.name.isEmpty()?prior.operation:prior.name);
            else for(const auto&e:vision_rel::catalog())if(prior.enabled.contains(QString::fromStdString(e.id)))append(QString::fromStdString(e.id),QString::fromStdString(e.label)+" ("+QString::fromStdString(e.unit)+")");
        }
        if(a.count()<2){QMessageBox::information(this,"Derived relationship","Enable at least two earlier relationship measurements first.");return;}
        a.setCurrentIndex(qMax(0,a.findData(p.sourceA)));b.setCurrentIndex(p.sourceB.isEmpty()?1:qMax(0,b.findData(p.sourceB)));op.setCurrentIndex(qMax(0,op.findText(p.operation)));
        form.addRow("Name",&name);form.addRow("Earlier measurement A",&a);form.addRow("Operation",&op);form.addRow("Earlier measurement B",&b);
        auto*hint=new QLabel("Both inputs must have matching units. Set optional limits in the measurement table after saving.");hint->setWordWrap(true);form.addRow(hint);
        QDialogButtonBox buttons(QDialogButtonBox::Ok|QDialogButtonBox::Cancel);form.addRow(&buttons);connect(&buttons,&QDialogButtonBox::accepted,&dlg,&QDialog::accept);connect(&buttons,&QDialogButtonBox::rejected,&dlg,&QDialog::reject);
        if(dlg.exec()!=QDialog::Accepted)return;if(a.currentData()==b.currentData()){QMessageBox::warning(this,"Inputs","Choose two different measurements.");return;}
        p.name=name.text();p.operation=op.currentText();p.sourceA=a.currentData().toString();p.sourceB=b.currentData().toString();p.enabled.insert("value");
        if(index<0){p.id=nextRelationshipId(w);w.relationships.append(p);index=w.relationships.size()-1;}else w.relationships[index]=p;refreshRelationshipPairs(index);
    }
    QHash<QString,RelNumber> previewRelationshipNumbers(int stop){
        QHash<QString,RelNumber> values;QHash<int,vision_rel::Geometry> cache;const auto&w=windows_[active_];
        const double legacyScale=calibrationScale(w);
        for(int i=0;i<stop;++i){const auto&p=w.relationships[i];if(!p.active||p.enabled.isEmpty())continue;
            if(!p.operation.isEmpty()){if(p.enabled.contains("value"))values.insert(relKey(p.id,"value"),derivedNumber(p,values));continue;}
            auto*a=relationshipFeature(p.aId),*b=relationshipFeature(p.bId);if(!a||!b||!a->enabled||!b->enabled)continue;
            const double scale=relationshipScale(*a,*b,legacyScale);
            QString error;if(!cache.contains(p.aId))cache.insert(p.aId,getRelationshipGeometry(*a,error));if(!cache.contains(p.bId))cache.insert(p.bId,getRelationshipGeometry(*b,error));
            auto ga=cache.value(p.aId),gb=cache.value(p.bId);vision_rel::contour_rel::select(ga,p.rankA);vision_rel::contour_rel::select(gb,p.rankB);vision_rel::contour_rel::order(ga,gb);if(!ga.valid||!gb.valid)continue;
            for(const auto&e:vision_rel::catalog()){QString key=QString::fromStdString(e.id);if(QString::fromStdString(e.group)!=relationGroup(a,b)||!p.enabled.contains(key))continue;auto v=e.fn(ga,gb);if(v.valid())values.insert(relKey(p.id,key),RelNumber{v.v,QString::fromStdString(e.unit),scale});}
        }return values;
    }
    void makeRelationships(QVBoxLayout*v){
        auto*head=new QLabel("Geometrical Relationships");head->setObjectName("PageTitle");v->addWidget(head);
        auto*top=new QHBoxLayout;v->addLayout(top);
        top->addWidget(new QLabel("Current block:"));relWindow_=new QComboBox;relWindow_->setEnabled(false);top->addWidget(relWindow_);
        top->addWidget(new QLabel("Feature A:"));relA_=new QComboBox;top->addWidget(relA_,1);
        top->addWidget(new QLabel("Feature B:"));relB_=new QComboBox;top->addWidget(relB_,1);
        auto*add=btn("+ Add Pair",true);top->addWidget(add);
        auto*rankRow=new QHBoxLayout;v->addLayout(rankRow);
        rankRow->addWidget(new QLabel("Contour A rank:"));auto*rankA=new QSpinBox;rankA->setObjectName("relRankA");rankA->setRange(1,10000);rankRow->addWidget(rankA);
        rankRow->addWidget(new QLabel("Contour B rank:"));auto*rankB=new QSpinBox;rankB->setObjectName("relRankB");rankB->setRange(1,10000);rankRow->addWidget(rankB);rankRow->addStretch();
        rankA->setToolTip("Rank within retained contours, largest first. Use Area rank 0 in Detection to select multiple boundaries.");rankB->setToolTip(rankA->toolTip());
        auto*row=new QHBoxLayout;v->addLayout(row,1);
        auto*left=new QVBoxLayout;auto*lp=panel(left);lp->setMinimumWidth(S(270));lp->setMaximumWidth(S(345));row->addWidget(lp);
        left->addWidget(new QLabel("Saved relationship pairs"));relPairs_=new QListWidget;left->addWidget(relPairs_,1);
        auto*remove=btn("Delete selected pair");left->addWidget(remove);
        auto* testAll = btn("Test all relationships");
        left->addWidget(testAll);
        connect(testAll, &QPushButton::clicked, this, [this] {
            if (original_.empty()) return;
            const auto& w = windows_[active_];
            const auto vals = previewRelationshipNumbers(w.relationships.size());
            QStringList lines;
            int passed = 0, total = 0;
            for (const auto& p : w.relationships) {
                if (!p.active) continue;
                for (const auto& key : p.enabled) {
                    ++total;
                    const auto v = vals.value(relKey(p.id, key));
                    const bool ok = std::isfinite(v.value)
                        && (!p.minimum.contains(key) || v.value >= p.minimum.value(key))
                        && (!p.maximum.contains(key) || v.value <= p.maximum.value(key));
                    if (ok) ++passed;
                    QString label = key;
                    for (const auto& e : vision_rel::catalog()) {
                        if (QString::fromStdString(e.id) == key) {
                            label = QString::fromStdString(e.label);
                            break;
                        }
                    }
                    lines << QString("R%1 / %2: %3 %4 — %5")
                        .arg(p.id)
                        .arg(label)
                        .arg(measurementText(v.value, v.unit, v.scale))
                        .arg(pixelPower(v.unit) ? QString() : v.unit)
                        .arg(ok ? "OK" : "NG");
                }
            }
            QMessageBox box(this);
            box.setWindowTitle("Relationship preview");
            box.setText(QString("%1 of %2 enabled measurements passed. Use Run Mode for final inspection.")
                .arg(passed).arg(total));
            box.setDetailedText(lines.join("\n"));
            box.exec();
        });
        auto*derived=btn("+ Derived relationship",true);left->addWidget(derived);connect(derived,&QPushButton::clicked,this,[this]{editDerivedRelationship(-1);});
        auto*edit=btn("Edit name / derived inputs");left->addWidget(edit);connect(edit,&QPushButton::clicked,this,[this]{int k=relPairs_->currentRow();auto&w=windows_[active_];if(k<0||k>=w.relationships.size())return;auto&p=w.relationships[k];if(!p.operation.isEmpty()){editDerivedRelationship(k);return;}bool ok=false;QString n=QInputDialog::getText(this,"Relationship name","Name",QLineEdit::Normal,p.name,&ok);if(ok){p.name=n;refreshRelationshipPairs(k);}});
        auto*dup=btn("Duplicate selected");left->addWidget(dup);connect(dup,&QPushButton::clicked,this,[this]{int k=relPairs_->currentRow();auto&w=windows_[active_];if(k<0||k>=w.relationships.size())return;auto p=w.relationships[k];p.id=nextRelationshipId(w);p.name+= " copy";w.relationships.append(p);refreshRelationshipPairs(w.relationships.size()-1);});
        auto*hint=new QLabel("Select features in Detection or use A/B above. Tick measurements to enable them. Derived relationships reuse earlier enabled measurements. Untick a saved pair to disable it.");hint->setWordWrap(true);left->addWidget(hint);
        auto* split=new QSplitter(Qt::Horizontal);
        split->setChildrenCollapsible(false);
        row->addWidget(split,1);
        auto* previewLayout=new QVBoxLayout;
        split->addWidget(panel(previewLayout));
        relImage_=new ImageView;
        addInspectionPreviewToolbar(previewLayout,relImage_,"Relationship Preview");
        previewLayout->addWidget(relImage_,1);
        relStatus_=new QLabel("Select a saved pair to preview its measurements.");
        relStatus_->setWordWrap(true);
        previewLayout->addWidget(relStatus_);

        auto* tableLayout=new QVBoxLayout;
        auto* measurementsPanel=panel(tableLayout);
        measurementsPanel->setMinimumWidth(S(380));
        split->addWidget(measurementsPanel);
        auto* tableTitle=new QLabel("Relationship Measurements");
        tableTitle->setStyleSheet("font-weight: 600;");
        tableLayout->addWidget(tableTitle);
        auto* tableHint=new QLabel("Tick to display and include in Run Mode. Double-click Min or Max to set a limit.");
        tableHint->setWordWrap(true);
        tableLayout->addWidget(tableHint);
        relTable_=new QTableWidget(0,6);
        relTable_->setHorizontalHeaderLabels({"Use","Relationship","Value","Unit","Min","Max"});
        relTable_->horizontalHeader()->setSectionResizeMode(0,QHeaderView::Fixed);
        relTable_->setColumnWidth(0,S(42));
        relTable_->horizontalHeader()->setSectionResizeMode(1,QHeaderView::Stretch);
        relTable_->horizontalHeader()->setSectionResizeMode(2,QHeaderView::ResizeToContents);
        relTable_->horizontalHeader()->setSectionResizeMode(3,QHeaderView::ResizeToContents);
        for(int column:{4,5}){
            relTable_->setColumnWidth(column,S(65));
            relTable_->horizontalHeaderItem(column)->setToolTip("Limit in the unit shown for this measurement.");
        }
        relTable_->verticalHeader()->hide();relTable_->setEditTriggers(QAbstractItemView::DoubleClicked|QAbstractItemView::EditKeyPressed);
        relTable_->setMinimumHeight(S(110));
        relTable_->setAlternatingRowColors(true);
        tableLayout->addWidget(relTable_,1);
        split->setStretchFactor(0,1);
        split->setStretchFactor(1,0);
        split->setSizes({S(900),S(510)});
        connect(relWindow_,QOverload<int>::of(&QComboBox::currentIndexChanged),this,[this](int i){if(i<0||i>=windows_.size())return;active_=i;refreshRelationshipPage();});
        connect(add,&QPushButton::clicked,this,[this]{int a=relA_->currentData().toInt(),b=relB_->currentData().toInt();
            if(a<=0||b<=0||(a==b&&geometryType(relationshipFeature(a))!="contour")){QMessageBox::information(this,"Pair","Select two different features, or two contour ranks from one Contour Existence feature.");return;}
            if(relationGroup(relationshipFeature(a),relationshipFeature(b)).isEmpty()){QMessageBox::information(this,"Unsupported","Select two supported geometries (Line, Circle or Contour).");return;}
            RelationshipPair pair;pair.id=nextRelationshipId(windows_[active_]);pair.aId=a;pair.bId=b;if(a==b)pair.rankB=2;windows_[active_].relationships.push_back(pair);refreshRelationshipPairs(windows_[active_].relationships.size()-1);
        });
        connect(remove,&QPushButton::clicked,this,[this]{int k=relPairs_->currentRow();auto&ps=windows_[active_].relationships;if(k>=0&&k<ps.size())ps.removeAt(k);refreshRelationshipPairs(std::max(0,k-1));});
        connect(relPairs_,&QListWidget::itemChanged,this,[this](QListWidgetItem*it){if(refreshingRel_)return;int k=relPairs_->row(it);auto&ps=windows_[active_].relationships;if(k>=0&&k<ps.size()){ps[k].active=it->checkState()==Qt::Checked;refreshRelationshipResults();}});
        connect(relPairs_,&QListWidget::currentRowChanged,this,[this](int){refreshRelationshipResults();});
        auto onRank=[this](bool first,int n){if(refreshingRel_)return;int k=relPairs_->currentRow();auto&ps=windows_[active_].relationships;if(k<0||k>=ps.size())return;if(first)ps[k].rankA=n;else ps[k].rankB=n;refreshRelationshipResults();};
        connect(rankA,QOverload<int>::of(&QSpinBox::valueChanged),this,[onRank](int n){onRank(true,n);});
        connect(rankB,QOverload<int>::of(&QSpinBox::valueChanged),this,[onRank](int n){onRank(false,n);});
        connect(relTable_,&QTableWidget::itemChanged,this,[this](QTableWidgetItem*it){if(refreshingRel_||!it||(it->column()!=0&&it->column()!=4&&it->column()!=5))return;
            int k=relPairs_->currentRow();auto&ps=windows_[active_].relationships;if(k<0||k>=ps.size())return;
            auto key=it->data(Qt::UserRole).toString();
            if(it->column()==0){if(it->checkState()==Qt::Checked)ps[k].enabled.insert(key);else ps[k].enabled.remove(key);}
            else {auto&limits=it->column()==4?ps[k].minimum:ps[k].maximum;bool ok=false;double x=it->text().toDouble(&ok);if(it->text().trimmed().isEmpty())limits.remove(key);else if(ok&&std::isfinite(x))limits.insert(key,x);else QMessageBox::warning(this,"Invalid limit","Enter a finite number or leave blank.");}
            refreshRelationshipResults();
        });
    }
    void refreshRelationshipPage(){
        if(!relWindow_)return;useBlockImage();
        {QSignalBlocker b(relWindow_);relWindow_->clear();for(auto&w:windows_)relWindow_->addItem(w.name);relWindow_->setCurrentIndex(active_);}
        {QSignalBlocker a(relA_),b(relB_);relA_->clear();relB_->clear();for(const auto&d:windows_[active_].detections){
            if(!d.enabled||geometryType(&d).isEmpty())continue;
            QString label=QString("%1 #%2 / ROI %3").arg(d.name).arg(d.instanceId).arg(d.roiId);
            relA_->addItem(label,d.instanceId);relB_->addItem(label,d.instanceId);
        }if(relB_->count()>1)relB_->setCurrentIndex(1);}
        refreshRelationshipPairs();
    }
    void refreshRelationshipPairs(int row=0){
        if(!relPairs_)return;QSignalBlocker block(relPairs_);relPairs_->clear();
        for(const auto&p:windows_[active_].relationships){
            auto*a=relationshipFeature(p.aId),*b=relationshipFeature(p.bId);
            QString label=QString("R%1: ").arg(p.id)+ (p.name.isEmpty()?(p.operation.isEmpty()?QString("#%1 + #%2 (%3 selected)").arg(p.aId).arg(p.bId).arg(p.enabled.size()):p.operation):p.name);
            if(p.operation.isEmpty()&&(!a||!b))label+="  [Missing detection]";
            auto*item=new QListWidgetItem(label);item->setFlags(item->flags()|Qt::ItemIsUserCheckable);item->setCheckState(p.active?Qt::Checked:Qt::Unchecked);relPairs_->addItem(item);
        }
        if(relPairs_->count())relPairs_->setCurrentRow(qBound(0,row,relPairs_->count()-1));
        refreshRelationshipResults();
    }
    // Same roiImage() crop as the detection page. Its coordinate origin is the
    // bounding rectangle (center +/- width/height), clamped to image bounds.
    cv::Point2f relationshipCropOrigin(const ROI&r)const{
        cv::Rect bounds(0,0,original_.cols,original_.rows);
        cv::Rect box=cv::boundingRect(std::vector<cv::Point>{{int(r.center.x()-r.width),int(r.center.y()-r.height)},
            {int(r.center.x()+r.width),int(r.center.y()+r.height)}})&bounds;
        return cv::Point2f(float(box.x),float(box.y));
    }
    // `fix` is the window's fixture result for this image when a fixture is in
    // play (Run Mode); null on the Relationships page, which runs on the teach
    // image where every transform is the identity.
    vision_rel::Geometry getRelationshipGeometry(const DetectionFeature&f,QString&error,const sv_fixture::LocateResult*fix=nullptr){
        vision_rel::Geometry g;
        int idx=-1;for(int k=0;k<windows_[active_].rois.size();++k)if(windows_[active_].rois[k].id==f.roiId){idx=k;break;}
        if(idx<0){error="Missing source ROI";return g;}
        const bool aligned=f.roiAlignment&&fix;
        if(aligned&&!fix->found){error="Fixture not located for detection #"+QString::number(f.instanceId);return g;}
        auto&r=windows_[active_].rois[idx];const AlignedCrop crop=extractRoi(original_,r,aligned?&fix->t:nullptr);cv::Mat region=crop.image,processed;std::string err;
        if(region.empty()||!run_pipeline(region,windows_[active_].steps,processed,err)||processed.empty()){
            error="Preprocessing failed for detection #"+QString::number(f.instanceId);return g;
        }
        // Cropping/rotation in preprocessing changes coordinate frames; reject
        // incompatible shapes instead of displaying a wrong distance.
        if(processed.size()!=region.size()){
            error="Relationship measurements require matching image coordinates; disable preprocessing crop/resize for this window.";return g;
        }
        // Existing geometry detection returns image-local points. Any geometric
        // preprocessing that changes coordinates requires its inverse transform.
        for(const auto&step:windows_[active_].steps){
            if(!step.enabled)continue;
            if(step.op==Op::Mirror||step.op==Op::Rotate||step.op==Op::Affine||step.op==Op::Perspective||step.op==Op::CropROI){
                error="Geometric preprocessing changes coordinates; relationship measurement requires an inverse transform (disable that step for now).";return g;
            }
        }
        // crop.toFrame(p) = A*(p + crop origin); with no fixture A is the
        // identity and this is the former `p + relationshipCropOrigin(r)`.
        if(f.name=="Line Existence"){
            auto res=ns_sv_line_detection::run(processed,f.line);
            g.kind=vision_rel::Geometry::Line;g.valid=res.edge_points.size()>=2&&cv::norm(res.b-res.a)>1e-5;
            g.a=crop.toFrame(res.a);g.b=crop.toFrame(res.b);
        }else if(f.name=="Circle Existence"){
            auto res=ns_circle_pa::run(processed,f.circle);
            g.kind=vision_rel::Geometry::Circle;g.valid=res.fitted_radius>0&&res.used_points>=3;
            g.center=crop.toFrame(res.fitted_center);g.radius=float(res.fitted_radius*crop.scale());
        }else if(f.name=="Contour Existence"){
            vizalg::Config cfg;for(double v:f.extraParams)cfg.p.push_back(v);
            auto rect=f.contourRect.empty()?cv::Rect(0,0,processed.cols,processed.rows):f.contourRect;
            auto res=sv_contour_existence::run(processed,rect,cfg,f.contourMaster);
            g.kind=vision_rel::Geometry::Contour;for(const auto&c:res.contours){std::vector<cv::Point2f> points;for(auto p:c.points)points.push_back(crop.toFrame(cv::Point2f(p)));g.contours.push_back(std::move(points));}
            g.valid=res.valid&&!g.contours.empty();
        }
        if(!g.valid)error="Detection failed for feature #"+QString::number(f.instanceId);
        return g;
    }
    void refreshRelationshipResults(){
        if(!relTable_||!relImage_)return;
        refreshingRel_=true;{QSignalBlocker block(relTable_);relTable_->setRowCount(0);}
        int k=relPairs_->currentRow();if(original_.empty()){relImage_->showImage(cv::Mat());relStatus_->setText("Import an image first.");refreshingRel_=false;return;}
        cv::Mat overlay;if(original_.channels()==1)cv::cvtColor(original_,overlay,cv::COLOR_GRAY2BGR);else if(original_.channels()==4)cv::cvtColor(original_,overlay,cv::COLOR_BGRA2BGR);else overlay=original_.clone();
        const auto&ps=windows_[active_].relationships;
        if(k<0||k>=ps.size()){relImage_->showImage(overlay,true);relStatus_->setText("Select or add a relationship pair.");refreshingRel_=false;return;}
        const auto&p=ps[k];
        if(!p.operation.isEmpty()){
            auto val=derivedNumber(p,previewRelationshipNumbers(k));QSignalBlocker block(relTable_);relTable_->setRowCount(1);
            auto*check=new QTableWidgetItem;check->setFlags(Qt::ItemIsEnabled|Qt::ItemIsUserCheckable);check->setData(Qt::UserRole,"value");check->setCheckState(p.enabled.contains("value")?Qt::Checked:Qt::Unchecked);relTable_->setItem(0,0,check);
            QStringList cells={p.operation,measurementText(val.value,val.unit,val.scale),val.unit};for(int i=0;i<cells.size();++i){auto*item=new QTableWidgetItem(cells[i]);item->setFlags(Qt::ItemIsEnabled|Qt::ItemIsSelectable);relTable_->setItem(0,i+1,item);}
            for(int c=4;c<=5;++c){const auto&lim=c==4?p.minimum:p.maximum;auto*item=new QTableWidgetItem(lim.contains("value")?QString::number(lim.value("value"),'g',12):QString());item->setData(Qt::UserRole,"value");relTable_->setItem(0,c,item);}
            bool pass=std::isfinite(val.value)&&(!p.minimum.contains("value")||val.value>=p.minimum.value("value"))&&(!p.maximum.contains("value")||val.value<=p.maximum.value("value"));relTable_->item(0,2)->setForeground(QBrush(pass?QColor("#00864c"):QColor("#c02020")));
            for(auto key:{"relRankA","relRankB"})if(auto*rank=findChild<QSpinBox*>(key))rank->setEnabled(false);
            relImage_->showImage(overlay,true);relStatus_->setText(std::isfinite(val.value)?QString("Derived R%1: %2").arg(p.id).arg(pass?"OK":"NG"):"Unavailable: missing source, incompatible units or invalid arithmetic.");refreshingRel_=false;return;
        }
        auto*a=relationshipFeature(p.aId),*b=relationshipFeature(p.bId);QString group=relationGroup(a,b);
        if(!a||!b||!a->enabled||!b->enabled||group.isEmpty()){relImage_->showImage(overlay,true);relStatus_->setText("Source detection missing, disabled or unsupported.");refreshingRel_=false;return;}
        const double scale=relationshipScale(*a,*b,calibrationScale(windows_[active_]));
        const bool conflictingScale=a->mmPerPixel>0&&b->mmPerPixel>0&&scale==0;
        auto*ra=findChild<QSpinBox*>("relRankA");auto*rb=findChild<QSpinBox*>("relRankB");
        if(ra&&rb){QSignalBlocker ba(ra),bb(rb);ra->setEnabled(geometryType(a)=="contour");rb->setEnabled(geometryType(b)=="contour");ra->setValue(p.rankA);rb->setValue(p.rankB);}
        QString error;auto ga=getRelationshipGeometry(*a,error);auto gb=p.aId==p.bId?ga:getRelationshipGeometry(*b,error);
        if(!vision_rel::contour_rel::select(ga,p.rankA)||!vision_rel::contour_rel::select(gb,p.rankB)){if(error.isEmpty())error="Selected contour rank unavailable or geometry invalid.";}
        vision_rel::contour_rel::order(ga,gb);
        bool ok=ga.valid&&gb.valid;
        if(ok){
            auto draw=[&](const vision_rel::Geometry&g,cv::Scalar color){if(g.kind==vision_rel::Geometry::Line)cv::line(overlay,g.a,g.b,color,3,cv::LINE_AA);else if(g.kind==vision_rel::Geometry::Circle)cv::circle(overlay,g.center,cvRound(g.radius),color,3,cv::LINE_AA);else {std::vector<cv::Point> path;for(auto p:g.points)path.emplace_back(cvRound(p.x),cvRound(p.y));cv::polylines(overlay,std::vector<std::vector<cv::Point>>{path},true,color,2,cv::LINE_AA);}};
            draw(ga,cv::Scalar(255,255,0));draw(gb,cv::Scalar(0,165,255));
        }
        {QSignalBlocker blocker(relTable_);
          for(const auto&entry:vision_rel::catalog()){
            if(QString::fromStdString(entry.group)!=group)continue;
            QString id=QString::fromStdString(entry.id);auto val=ok?entry.fn(ga,gb):vision_rel::Value{};
            int row=relTable_->rowCount();relTable_->insertRow(row);
            auto*check=new QTableWidgetItem;check->setFlags(Qt::ItemIsEnabled|Qt::ItemIsUserCheckable);check->setData(Qt::UserRole,id);
            bool show=p.enabled.contains(id);check->setCheckState(show?Qt::Checked:Qt::Unchecked);relTable_->setItem(row,0,check);
            auto*label=new QTableWidgetItem(QString::fromStdString(entry.label));label->setToolTip(label->text());relTable_->setItem(row,1,label);
            auto*value=new QTableWidgetItem(val.valid()?measurementText(val.v,QString::fromStdString(entry.unit),scale):"N/A");relTable_->setItem(row,2,value);
            relTable_->setItem(row,3,new QTableWidgetItem(QString::fromStdString(entry.unit)));
            for(int col=1;col<=3;++col)relTable_->item(row,col)->setFlags(Qt::ItemIsEnabled|Qt::ItemIsSelectable);
            for(int col=4;col<=5;++col){const auto&lim=col==4?p.minimum:p.maximum;auto*item=new QTableWidgetItem(lim.contains(id)?QString::number(lim.value(id),'g',12):QString());item->setData(Qt::UserRole,id);relTable_->setItem(row,col,item);}
            if(val.valid()&&(p.minimum.contains(id)||p.maximum.contains(id))){bool pass=(!p.minimum.contains(id)||val.v>=p.minimum.value(id))&&(!p.maximum.contains(id)||val.v<=p.maximum.value(id));value->setForeground(QBrush(pass?QColor("#00864c"):QColor("#c02020")));}
            if(show&&val.valid()&&ok&&group=="line_line"&&(id=="line_line_angle"||id=="line_line_parallelism"||id=="line_line_perpendicularity")){
                auto direction=ga.b-ga.a;double angleDeg=std::atan2(double(direction.y),double(direction.x))*180./CV_PI;
                cv::Point point(cvRound((ga.a.x+ga.b.x)/2),cvRound((ga.a.y+ga.b.y)/2));
                cv::ellipse(overlay,point,cv::Size(45,45),0,angleDeg,angleDeg+val.v,cv::Scalar(60,240,70),2,cv::LINE_AA);
                cv::putText(overlay,QString("%1 deg").arg(val.v,0,'f',2).toStdString(),
                    point+cv::Point(14,-48),cv::FONT_HERSHEY_SIMPLEX,.65,cv::Scalar(60,240,70),2,cv::LINE_AA);
            }
            else if(show&&val.valid()&&val.witness&&ok){
                cv::line(overlay,val.p,val.q,cv::Scalar(60,240,70),2,cv::LINE_AA);
                cv::circle(overlay,val.p,4,cv::Scalar(60,240,70),-1);cv::circle(overlay,val.q,4,cv::Scalar(60,240,70),-1);
                auto mid=(val.p+val.q)*.5f;cv::putText(overlay,entry.label+std::string(" ")+std::to_string(std::round(val.v*1000.)/1000.),
                    cv::Point(cvRound(mid.x)+7,cvRound(mid.y)-7),cv::FONT_HERSHEY_SIMPLEX,.48,cv::Scalar(60,240,70),2,cv::LINE_AA);
            }
          }
        }
        relImage_->showImage(overlay,true);
        relStatus_->setText(ok?QString("Geometry pair #%1 + #%2 | %3 | %4 selected relationships").arg(p.aId).arg(p.bId).arg(group).arg(p.enabled.size()):error);
        if(ok&&conflictingScale)relStatus_->setText(relStatus_->text()+" | Different mm/px ratios. Showing pixels.");
        refreshingRel_=false;
    }
    void dragEnterEvent(QDragEnterEvent* e)override{if(page_==1&&e->mimeData()->hasUrls())e->acceptProposedAction();}
    void dropEvent(QDropEvent* e)override{if(!e->mimeData()->hasUrls())return;QString p=e->mimeData()->urls().first().toLocalFile();if(!p.isEmpty()&&!flowRun_&&page_==1){loadImage(p);e->acceptProposedAction();}}
    void makeRunMode(){
        QVBoxLayout*v;pageWidget(v);auto*row=new QHBoxLayout;v->addLayout(row);
        auto*title=new QLabel("Run Mode — All configured inspection features");title->setObjectName("PageTitle");row->addWidget(title,1);
        row->addWidget(new QLabel("Execution:"));runWindow_=new QComboBox;row->addWidget(runWindow_);
        runRelations_=new QCheckBox("Include enabled relationships (required)");runRelations_->setChecked(true);runRelations_->setEnabled(false);row->addWidget(runRelations_);
        auto*single=btn("▶ Run Image",true);row->addWidget(single);connect(single,&QPushButton::clicked,this,[this]{runFiles_.clear();runOneImage(false);});auto*run=btn("▶ Run Folder",true);row->addWidget(run);
        auto*prevImg=btn("◀ Previous Image");row->addWidget(prevImg);
        auto*nextImg=btn("Next Image ▶");row->addWidget(nextImg);
        auto*step=btn("Step Run");row->addWidget(step);connect(step,&QPushButton::clicked,this,[this]{runFiles_.clear();{QSignalBlocker block(runWindow_);runWindow_->setCurrentIndex(0);}stepFlow_=true;runOneImage(false);stepFlow_=false;});
        auto*resetTrace=btn("Reset Trace");row->addWidget(resetTrace);connect(resetTrace,&QPushButton::clicked,this,[this]{flowStates_.clear();flowValues_.clear();flowGeometry_.clear();flowOverlays_.clear();flowReview_->clear();runTable_->setRowCount(0);runStatus_->setText("Trace cleared");runImage_->showImage(original_,true);});
        auto*body=new QHBoxLayout;v->addLayout(body,1);
        runImage_=new ImageView;runImage_->setMinimumWidth(S(360));body->addWidget(runImage_,3);
        runTable_=new QTableWidget(0,5);runTable_->setHorizontalHeaderLabels({"Image","Feature / Relationship","Output","Result","Block"});
        runTable_->horizontalHeader()->setSectionResizeMode(QHeaderView::Stretch);runTable_->verticalHeader()->hide();
        runTable_->setEditTriggers(QAbstractItemView::NoEditTriggers);body->addWidget(runTable_,2);
        flowReview_=new QComboBox;v->addWidget(flowReview_);connect(flowReview_,QOverload<int>::of(&QComboBox::activated),this,[this](int){int id=flowReview_->currentData().toInt();if(flowOverlays_.contains(id))runImage_->showImage(flowOverlays_[id],true);});
        runStatus_=new QLabel("Run Image uses the selected source images. Run Folder matches identical filenames in separate source folders. Each block uses its assigned source.");runStatus_->setWordWrap(true);v->addWidget(runStatus_);
        connect(runWindow_,QOverload<int>::of(&QComboBox::currentIndexChanged),this,[this](int){runFiles_.clear();runOneImage(false);});
        connect(run,&QPushButton::clicked,this,[this]{
            QDir dir;if(!buildRunFiles(&dir))return;
            if(runFiles_.isEmpty()){runStatus_->setText("No images in imported image folder.");return;}
            runIndex_=0;runTable_->setRowCount(0);
            for(int i=0;i<runFiles_.size();++i){runIndex_=i;runOneImage(true);QCoreApplication::processEvents(QEventLoop::ExcludeUserInputEvents);}
            runStatus_->setText(QString("Folder complete: %1 images, %2 result rows; folder %3").arg(runFiles_.size()).arg(runTable_->rowCount()).arg(dir.absolutePath()));
        });
        connect(nextImg,&QPushButton::clicked,this,[this]{stepRunImage(+1);});
        connect(prevImg,&QPushButton::clicked,this,[this]{stepRunImage(-1);});
    }
    // The image list Run Folder walks: the folder of the enabled blocks' images
    // (matching filenames across folders when blocks use different views).
    // false, with the reason in the status line, when there is nothing to run.
    bool buildRunFiles(QDir*dirOut){
        auto fail=[this](const QString&s){runStatus_->setText(s);return false;};
        QSet<int> used;int wi=runWindow_->currentIndex()-1;for(int i=0;i<windows_.size();++i)if((wi<0||wi==i)&&windows_[i].enabled)used.insert(windows_[i].imageSourceId);
        QSet<QString> dirs;QHash<QString,QString> dirTeach;int first=-1;for(int id:used){if(!sourceExists(id)||imageSources_[id].raw.empty()){runStatus_->setText("Missing image source; cannot run folder.");return false;}if(first<0||id<first)first=id;QString d=QFileInfo(imageSources_[id].path).absolutePath();if(dirs.contains(d)&&dirTeach.value(d)!=QFileInfo(imageSources_[id].path).fileName()){QMessageBox::warning(this,"Run Folder","Multi-source batch requires separate source folders with matching filenames for the same part. Use Run Image for manually selected views.");return false;}dirs.insert(d);dirTeach[d]=QFileInfo(imageSources_[id].path).fileName();}
        if(first<0)return fail("No enabled inspection block has an image.");QDir dir(QFileInfo(imageSources_[first].path).absolutePath());
        if(used.size()>1&&QMessageBox::question(this,"Run Folder","Match identical filenames across source folders. Confirm matching filenames represent the same physical part.")!=QMessageBox::Yes)return false;
        runFiles_=folderImages(dir.absolutePath());if(used.size()>1){QSet<QString> names;for(const auto&name:runFiles_)names.insert(name);for(const auto&d:dirs)for(const auto&name:folderImages(d))names.insert(name);runFiles_.clear();for(const auto&name:names)runFiles_<<name;runFiles_.sort();}
        if(runFiles_.isEmpty())return fail("No images in imported image folder.");
        if(dirOut)*dirOut=dir;return true;
    }
    // Next / Previous Image: works straight away, also after Run Image. When
    // no folder list exists yet it is built and starts from the image on show.
    void stepRunImage(int delta){
        if(runFiles_.isEmpty()){
            if(!buildRunFiles(nullptr))return;
            QString current;int wi=runWindow_->currentIndex()-1;
            for(int i=0;i<windows_.size()&&current.isEmpty();++i)if((wi<0||wi==i)&&windows_[i].enabled)current=QFileInfo(blockImagePath(i)).fileName();
            const int at=runFiles_.indexOf(current);runIndex_=at>=0?at:(delta>0?-1:0);
        }
        const int n=runFiles_.size();runIndex_=((runIndex_+delta)%n+n)%n;
        runOneImage(false);
        runStatus_->setText(QString("Image %1 of %2: %3    %4").arg(runIndex_+1).arg(n).arg(runFiles_[runIndex_],runStatus_->text()));
    }
    void refreshRunMode(){if(!runWindow_)return;QSignalBlocker blocker(runWindow_);runWindow_->clear();runWindow_->addItem("Full flowchart");for(const auto&w:windows_)runWindow_->addItem(w.name);runWindow_->setCurrentIndex(0);runFiles_.clear();useBlockImage();runImage_->showImage(original_,true);}
    // vizbot's 180-degree arbitration: the first enabled, aligned, taught
    // Template Match in the window scores its template on the crop aligned
    // under a candidate pose. No such feature -> no judge, and the fixture's
    // own answer stands (exactly vizbot's behaviour with no template consumer).
    sv_fixture::OrientationJudge orientationJudge(const InspectWindow&w,const cv::Mat&img)const{
        for(const auto&f:w.detections){
            if(!f.enabled||!f.roiAlignment||f.name!="Template Match"||f.templateMaster.patch.empty())continue;
            auto roi=std::find_if(w.rois.begin(),w.rois.end(),[&](const ROI&r){return r.id==f.roiId;});
            if(roi==w.rois.end())continue;
            const ROI source=*roi;const auto steps=w.steps;const DetectionFeature feature=f;
            const int margin=f.extraParams.isEmpty()?12:int(f.extraParams[0]);
            return [img,source,steps,feature,margin](const FixtureTransform&t){
                sv_fixture::Orientation o;
                const AlignedCrop crop=extractRoi(img,source,&t);cv::Mat processed;std::string err;
                if(crop.image.empty()||!run_pipeline(crop.image,steps,processed,err)||processed.empty())return o;
                auto master=feature.templateMaster;
                const auto r=sv_template_match::run(processed,feature.templateRect,master,false,margin,feature.minValue,feature.maxValue);
                if(r.message=="Template not taught")return o;
                o.available=true;o.found=r.valid;o.score=r.valid?r.value:0.0;o.okMin=feature.minValue;
                o.judge=QString("%1 #%2").arg(feature.name).arg(feature.instanceId).toStdString();
                return o;
            };
        }
        return {};
    }
    void runOneImage(bool append){
        if(!runImage_||flowRun_)return;QScopedValueRollback<bool> executing(flowRun_,true);
        int wi=runWindow_->currentIndex()-1;if(wi>=windows_.size())return;
        if(!append)runTable_->setRowCount(0);flowValues_.clear();flowGeometry_.clear();flowOverlays_.clear();flowStates_.clear();flowReview_->clear();runSourceImages_.clear();runSourcePaths_.clear();
        QSet<int> used;for(int i=0;i<windows_.size();++i)if((wi<0||wi==i)&&windows_[i].enabled)used.insert(windows_[i].imageSourceId);
        bool batch=!runFiles_.isEmpty()&&runIndex_<runFiles_.size();QString filename=batch?runFiles_[runIndex_]:QString("Selected image set");cv::Mat img;QString sizeNote;
        auto fail=[&](QString detail){int row=runTable_->rowCount();runTable_->insertRow(row);QStringList cells{filename,"FINAL INSPECTION",detail,"NG","Flowchart"};for(int k=0;k<5;++k)runTable_->setItem(row,k,new QTableWidgetItem(cells[k]));runStatus_->setText("NG: "+detail);runImage_->showImage(cv::Mat(),true);};
        for(int id:used){if(!sourceExists(id)){fail("Invalid image source ID");return;}const auto&src=imageSources_[id];QString path=batch?QDir(QFileInfo(src.path).absolutePath()).filePath(filename):src.path;cv::Mat raw=batch?decodeSource(path):src.raw;
            if(raw.empty()){fail("Missing image: "+src.name+" / "+path);return;}if(batch&&!src.raw.empty()&&raw.size()!=src.raw.size())sizeNote=QString("  (note: %1x%2 differs from the taught %3x%4 image of %5 - ROIs stay at their taught pixel positions)").arg(raw.cols).arg(raw.rows).arg(src.raw.cols).arg(src.raw.rows).arg(src.name);runSourceImages_[id]=cropSource(raw,src.crop);runSourcePaths_[id]=path;if(img.empty())img=runSourceImages_[id];}
        if(img.empty()){fail("No enabled inspection image");return;}
        if(wi>=0){int id=windows_[wi].imageSourceId;img=runSourceImages_.value(id);if(img.empty()){fail("Inspection disabled or missing source");return;}filename=QFileInfo(runSourcePaths_.value(id)).fileName();}
        else if(used.size()==1&&!batch)filename=QFileInfo(runSourcePaths_.value(*used.begin())).fileName();
        if(wi>=0){cv::Mat overlay=vizalg::bgr(img);bool ok=false;try{ok=windows_[wi].enabled&&executeInspection(wi,img,filename,overlay)&&!flowInspectionFault_;}catch(const std::exception&e){runStatus_->setText(QString("Block error: ")+e.what());return;}runImage_->showImage(overlay,true);runStatus_->setText(QString(ok?"Block OK":"Block NG")+sizeNote);return;}
        executeFlow(img,filename);
        if(!sizeNote.isEmpty())runStatus_->setText(runStatus_->text()+sizeNote);
    }
    QString validateFlowConfiguration() const {
        QString e=flow_.validate(windows_.size());if(!e.isEmpty())return e;
        QHash<int,int> owners;for(const auto&n:flow_.nodes)if(n.type=="Inspection")for(const auto&f:windows_[n.window].detections)if(f.enabled)owners[f.instanceId]=n.id;
        for(const auto&n:flow_.nodes){QSet<int> parents;QVector<int> todo{n.id};for(int i=0;i<todo.size();++i)for(const auto&edge:flow_.edges)if(edge.to==todo[i]&&!parents.contains(edge.from)){parents.insert(edge.from);todo<<edge.from;}
            auto valid=[&](int f){return f<0?parents.contains(-f):f>0&&owners.contains(f)&&parents.contains(owners.value(f));};
            bool needA=n.type=="Calculation"||n.type=="Comparison"||n.type=="Data Transfer"||n.type=="Relationship"||(n.type=="Switch"&&n.feature!=0);
            bool needB=n.type=="Relationship"||(n.type=="Calculation"&&n.featureB!=0);
            if((needA&&!valid(n.feature))||(needB&&!valid(n.featureB)))return flowName(n)+": select a connected upstream output";
            auto featureSource=[&](int f){auto*p=flow_.node(owners.value(f,-1));return p&&p->type=="Inspection"?windows_[p->window].imageSourceId:-1;};
            if(n.type=="Inspection"&&!sourceExists(windows_[n.window].imageSourceId))return flowName(n)+": invalid image source";
            if(n.type=="Relationship"&&(featureSource(n.feature)<0||!sameImageFrame(featureSource(n.feature),featureSource(n.featureB))))return flowName(n)+": geometry requires the same image source";
            if((n.type=="Comparison"||n.type=="Relationship"||(n.type=="Switch"&&n.feature))&&n.low>n.high)return flowName(n)+": minimum exceeds maximum";
        }return {};
    }
    void executeFlow(const cv::Mat& img,const QString& filename){
        QString error=validateFlowConfiguration();QVector<int> order;
        auto report=[&](QString name,QString detail,QString state){int row=runTable_->rowCount();runTable_->insertRow(row);QStringList cells{filename,name,detail,state,"Flowchart"};for(int i=0;i<5;++i)runTable_->setItem(row,i,new QTableWidgetItem(cells[i]));runTable_->item(row,3)->setForeground(QBrush(QColor(state=="OK"?"#00864c":state=="SKIPPED"?"#788491":"#c02020")));};
        if(!error.isEmpty()||!flow_.order(order)){runStatus_->setText("Invalid flowchart: "+error);report("Final Result",error,"NG");return;}
        // State: 0 NG, 1 OK, 2 skipped, 3 execution error. Errors cannot be inverted into OK.
        QHash<int,bool> activeEdge;int finalState=3;bool fault=false;cv::Mat last=vizalg::bgr(img);
        flowReview_->clear();flowReview_->addItem("Select block overlay",0);
        bool stepping=stepFlow_;bool stopped=false;for(int id:order){const auto*n=flow_.node(id);QElapsedTimer blockTimer;blockTimer.start();QVector<int> inputs;bool inputFault=false;
            for(int i=0;i<flow_.edges.size();++i){const auto&e=flow_.edges[i];if(e.to!=id||!activeEdge.value(i,false))continue;int state=flowStates_.value(e.from,3);if(state==3)inputFault=true;else if(state!=2)inputs<<state;}
            QSet<int> ancestors;QVector<int> pending;for(int i=0;i<flow_.edges.size();++i)if(flow_.edges[i].to==id&&activeEdge.value(i,false))pending<<flow_.edges[i].from;for(int i=0;i<pending.size();++i){int parent=pending[i];if(ancestors.contains(parent))continue;ancestors.insert(parent);for(int j=0;j<flow_.edges.size();++j)if(flow_.edges[j].to==parent&&activeEdge.value(j,false))pending<<flow_.edges[j].from;}auto available=[&](int feature){if(feature<0)return ancestors.contains(-feature);for(int parent:ancestors){auto*p=flow_.node(parent);if(p&&p->type=="Inspection")for(const auto&f:windows_[p->window].detections)if(f.instanceId==feature)return true;}return false;};
            int state=2;QString detail;
            if(n->type=="Start")state=1;
            else if(inputFault){state=3;detail="Upstream execution error";}
            else if(inputs.isEmpty()){state=2;detail="No active input";}
            else if(n->type=="Inspection"){
                if(!windows_[n->window].enabled){state=2;detail="Disabled";}
                else{QElapsedTimer timer;timer.start();int sourceId=windows_[n->window].imageSourceId;const cv::Mat blockImg=runSourceImages_.value(sourceId);QString blockFile=QFileInfo(runSourcePaths_.value(sourceId)).fileName();cv::Mat overlay=vizalg::bgr(blockImg);try{state=executeInspection(n->window,blockImg,blockFile,overlay)?1:0;if(flowInspectionFault_)state=3;}catch(const std::exception&e){state=3;detail=QString::fromUtf8(e.what());}catch(...){state=3;detail="Unknown inspection exception";}flowOverlays_[id]=overlay;last=overlay;flowReview_->addItem(flowName(*n),id);detail+=QString(" | %1 / %2 [%3 ms]").arg(sourceLabel(sourceId)).arg(blockFile).arg(timer.elapsed());}
            }else if(n->type=="Calculation"||n->type=="Data Transfer"||n->type=="Comparison"){
                state=3;detail="Missing upstream numeric output or invalid operation";
                if(n->feature&&available(n->feature)&&flowValues_.contains(n->feature)){
                    double a=flowValues_.value(n->feature),b=n->constant,v=a;bool valid=true;
                    if(n->type=="Calculation"){
                        if(n->featureB){valid=available(n->featureB)&&flowValues_.contains(n->featureB);b=flowValues_.value(n->featureB);}
                        if(n->operation=="Add")v=a+b;else if(n->operation=="Subtract")v=a-b;else if(n->operation=="Multiply")v=a*b;else if(n->operation=="Divide"){if(b==0)valid=false;else v=a/b;}else if(n->operation=="Minimum")v=qMin(a,b);else if(n->operation=="Maximum")v=qMax(a,b);else if(n->operation=="Absolute difference")v=std::abs(a-b);else valid=false;
                    }
                    if(n->type=="Comparison"&&n->low>n->high)valid=false;
                    if(valid&&std::isfinite(v)){flowValues_[-id]=v;state=n->type=="Comparison"?int(v>=n->low&&v<=n->high):1;detail=QString::number(v,'g',12);}
                }
            }else if(n->type=="Switch"){
                if(n->feature){if(!available(n->feature)||!flowValues_.contains(n->feature)||n->low>n->high){state=3;detail="Missing feature output or invalid limits";}else{double value=flowValues_.value(n->feature);state=value>=n->low&&value<=n->high;detail=QString::number(value,'g',10);}}
                else state=inputs.first();
            }else if(n->type=="Relationship"){
                state=3;detail="Missing or incompatible geometry / limits";
                if(available(n->feature)&&available(n->featureB)&&flowGeometry_.contains(n->feature)&&flowGeometry_.contains(n->featureB)&&n->low<=n->high){auto a=flowGeometry_.value(n->feature),b=flowGeometry_.value(n->featureB);for(const auto&e:vision_rel::catalog())if(QString::fromStdString(e.id)==n->relation){auto kind=[](const vision_rel::Geometry&g){return g.kind==vision_rel::Geometry::Line?QString("line"):g.kind==vision_rel::Geometry::Circle?QString("circle"):QString("contour");};QString x=kind(a),y=kind(b);QString group=x==y?x+"_"+y:(x=="contour"||y=="contour")?QString("contour_")+(x=="contour"?y:x):QString("line_circle");if(QString::fromStdString(e.group)!=group)break;vision_rel::contour_rel::select(a,1);vision_rel::contour_rel::select(b,1);vision_rel::contour_rel::order(a,b);auto value=e.fn(a,b);if(value.valid()){flowValues_[-id]=value.v;state=value.v>=n->low&&value.v<=n->high;const DetectionFeature* fa=nullptr;const DetectionFeature* fb=nullptr;double legacyA=0,legacyB=0;int sourceA=-1,sourceB=-1;
                    for(const auto& w:windows_)for(const auto& f:w.detections){if(f.instanceId==n->feature){fa=&f;legacyA=calibrationScale(w);sourceA=w.imageSourceId;}if(f.instanceId==n->featureB){fb=&f;legacyB=calibrationScale(w);sourceB=w.imageSourceId;}}
                    double k=fa&&fb&&sameImageFrame(sourceA,sourceB)?relationshipScale(*fa,*fb,sharedPositiveScale(legacyA,legacyB)):0.;
                    QString unit=QString::fromStdString(e.unit);detail=measurementText(value.v,unit,k)+(pixelPower(unit)?QString():" "+unit);}break;}}
            }else{
                int passes=std::count(inputs.begin(),inputs.end(),1);QString logic=(n->type=="Parallel"||n->type=="Sequential")?"AND":n->logic;
                if(logic=="AND")state=passes==inputs.size();else if(logic=="OR")state=passes>0;else if(logic=="NOT")state=inputs.size()==1?int(!passes):3;else if(logic=="XOR")state=passes==1;else if(logic=="N of M")state=passes>=n->threshold;else state=3;
                detail=QString("%1: %2/%3 active inputs passed").arg(logic).arg(passes).arg(inputs.size());
            }
            flowStates_[id]=state;if(state==3)fault=true;
            if(n->type=="Result")finalState=state;
            report(flowName(*n),detail+QString(" | %1 ms").arg(blockTimer.elapsed()),state==1?"OK":state==0?"NG":state==2?"SKIPPED":"ERROR");
            for(int i=0;i<flow_.edges.size();++i){const auto&e=flow_.edges[i];if(e.from!=id)continue;activeEdge[i]=state==3||(state!=2&&(e.port=="Always"||(e.port=="OK"&&state==1)||(e.port=="NG"&&state==0)));}
            if(stepping&&n->type!="Result"){runImage_->showImage(last,true);QMessageBox pause(QMessageBox::Information,"Step Run",flowName(*n)+" completed: "+(state==1?"OK":state==0?"NG":state==2?"SKIPPED":"ERROR")+"\n"+detail,QMessageBox::NoButton,this);auto*next=pause.addButton("Next block",QMessageBox::AcceptRole);auto*cont=pause.addButton("Continue all",QMessageBox::ActionRole);auto*stop=pause.addButton("Stop",QMessageBox::RejectRole);pause.setDefaultButton(next);pause.exec();if(pause.clickedButton()==cont)stepping=false;else if(pause.clickedButton()==stop||pause.clickedButton()!=next){stopped=true;break;}}
        }
        if(stopped){for(int id:order)if(!flowStates_.contains(id))flowStates_[id]=2;report("FINAL INSPECTION","Stopped by operator; no valid decision","NG");runStatus_->setText("STOPPED — inspection incomplete");runImage_->showImage(last,true);refreshWindows();return;}
        bool pass=finalState==1&&!fault;report("FINAL INSPECTION",fault?"Execution error":finalState==2?"No active result path":"Flowchart complete",pass?"OK":"NG");runStatus_->setText(filename+(pass?": FINAL OK":": FINAL NG"));runImage_->showImage(last,true);
        if(flowScene_)refreshWindows();
    }
    bool executeInspection(int wi,const cv::Mat& img,const QString& filename,cv::Mat& overlay){auto w=windows_[wi];int count=0,ng=0;flowInspectionFault_=false;
        QHash<int,vision_rel::Geometry> relationshipCache;
        auto addRow=[&](QString label,QString value,bool pass){int row=runTable_->rowCount();runTable_->insertRow(row);
            QStringList cells={filename,label,value,pass?"OK":"NG",w.name};for(int k=0;k<5;++k)runTable_->setItem(row,k,new QTableWidgetItem(cells[k]));
            runTable_->item(row,3)->setForeground(QBrush(pass?QColor("#00864c"):QColor("#c02020")));};
        // ---- Fixture: located ONCE per image, before any feature (vizbot's
        // fixture pass). It fails the image itself when the part is not found;
        // aligned features then report "not measured" without a second NG.
        const bool fixtureInPlay=w.fixture.taught()&&w.fixture.enabled;
        sv_fixture::LocateResult fix;
        if(fixtureInPlay){
            QElapsedTimer watch;watch.start();
            fix=sv_fixture::locate(img,w.fixture.settings,w.fixture.model,orientationJudge(w,img));
            count++;if(!fix.found)ng++;
            const auto&m=fix.t.matrix;
            QString detail=QString::fromStdString(fix.message);
            if(fix.found&&m.rows==2&&m.cols==3){
                // Where the fixture box's centre moved to, in pixels.
                const cv::Point2f c0(w.fixture.roi.x+w.fixture.roi.width/2.f,w.fixture.roi.y+w.fixture.roi.height/2.f);
                const cv::Point2f c1=FixtureLocator::transformPoint(fix.t,c0);
                detail+=QString("  dx=%1 dy=%2").arg(c1.x-c0.x,0,'f',1).arg(c1.y-c0.y,0,'f',1);
            }
            addRow("Fixture",detail+QString("  [%1 ms]").arg(watch.elapsed()),fix.found);
            // Info rows ticked in Available Info / Measurements, for this image.
            // Informational: they never add an NG of their own.
            for(const auto&row:fixtureInfo(w,&fix))
                if(w.fixture.visibleInfo.contains(row.id))addRow("Fixture / "+row.label,row.value,row.id=="fixture_status"?fix.found:true);
            sv_fixture::drawLocated(overlay,w.fixture.roi,fix);
        }
        const double mmScale=calibrationScale(w);
        for(auto&f:w.detections){if(!f.enabled)continue;
            const double detectionScale=featureScale(f,mmScale);
            if(isCalibration(f)){
                if(mmScale<=0){addRow("Calibration","Invalid reference lengths: enter positive px and mm",false);flowInspectionFault_=true;++ng;}
                else addRow("Calibration",QString("1 px = %1 mm").arg(mmScale,0,'g',12),true);
                continue; // A scale setting is not a detection verdict.
            }
            auto roi=std::find_if(w.rois.begin(),w.rois.end(),[&](const ROI&r){return r.id==f.roiId;});
            if(roi==w.rois.end()){addRow(f.name+QString(" #%1").arg(f.instanceId),"Missing ROI",false);flowInspectionFault_=true;++ng;continue;}
            // ROI Alignment with no fixture in this window behaves as OFF.
            const bool aligned=f.roiAlignment&&fixtureInPlay;
            if(aligned&&!fix.found){
                addRow(f.name+QString(" #%1 (ROI %2)").arg(f.instanceId).arg(f.roiId),"Not measured - fixture not located",false);
                const auto outline=roiOutlineInFrame(*roi,nullptr);
                cv::polylines(overlay,outline,true,cv::Scalar(0,0,220),1,cv::LINE_AA);
                continue;
            }
            const AlignedCrop crop=extractRoi(img,*roi,aligned?&fix.t:nullptr);
            // Crop-local geometry of this feature, drawn on the real part when aligned.
            std::vector<cv::RotatedRect> geomBoxes;std::vector<std::pair<cv::Point2f,cv::Point2f>> geomLines;std::vector<std::pair<cv::Point2f,float>> geomCircles;
            auto rectBox=[](const cv::Rect&r){return cv::RotatedRect(cv::Point2f(r.x+r.width/2.f,r.y+r.height/2.f),cv::Size2f(float(r.width),float(r.height)),0.f);};
            cv::Mat part=crop.image,processed;std::string error;
            if(part.empty()||!run_pipeline(part,w.steps,processed,error)||processed.empty()){addRow(f.name,"Preprocessing failed",false);flowInspectionFault_=true;++ng;continue;}
            bool valid=false,pass=false;double value=-1;QString message="Unsupported detection";
            bool coordinateSafe=processed.size()==part.size();
            for(const auto&step:w.steps)if(step.enabled&&(step.op==Op::Mirror||step.op==Op::Rotate||step.op==Op::Affine||step.op==Op::Perspective||step.op==Op::CropROI))coordinateSafe=false;
            auto&relationshipGeometry=relationshipCache[f.instanceId];
            if(f.name=="Line Existence"){
                auto r=ns_sv_line_detection::run(processed,f.line);valid=r.edge_points.size()>=2;pass=r.decision==1;value=r.rate;message=QString::fromStdString(r.message);
                geomBoxes.push_back(f.line.search);if(valid)geomLines.push_back({r.a,r.b});
                relationshipGeometry.kind=vision_rel::Geometry::Line;relationshipGeometry.valid=coordinateSafe&&valid&&cv::norm(r.b-r.a)>1e-5;relationshipGeometry.a=crop.toFrame(r.a);relationshipGeometry.b=crop.toFrame(r.b);
                vision_measure::LineGeometry g;g.valid=valid;g.a=r.a;g.b=r.b;g.points=r.edge_points;g.rate=r.rate;
                for(const auto&m:vision_measure::lineMeasurements(g))if(f.visibleMeasurements.contains(QString::fromStdString(m.id)))
                    addRow(f.name+" #"+QString::number(f.instanceId)+" / "+QString::fromStdString(m.label),measurementText(m.value,QString::fromStdString(m.label),detectionScale),std::isfinite(m.value));
            }else if(f.name=="Circle Existence"){
                auto r=ns_circle_pa::run(processed,f.circle);valid=r.fitted_radius>0;pass=r.decision==1;value=r.fitted_radius*2;message=QString::fromStdString(r.message);
                geomCircles.push_back({f.circle.center,-float(f.circle.c1_rad)});geomCircles.push_back({f.circle.center,-float(f.circle.c2_rad)});
                if(valid)geomCircles.push_back({r.fitted_center,r.fitted_radius});
                relationshipGeometry.kind=vision_rel::Geometry::Circle;relationshipGeometry.valid=coordinateSafe&&valid&&r.used_points>=3;relationshipGeometry.center=crop.toFrame(r.fitted_center);relationshipGeometry.radius=r.fitted_radius*crop.scale();
                vision_measure::CircleGeometry g;g.valid=valid;g.center=r.fitted_center;g.radius=r.fitted_radius;g.points=r.edge_points;g.rate=r.rate;
                for(const auto&m:vision_measure::circleMeasurements(g))if(f.visibleMeasurements.contains(QString::fromStdString(m.id)))
                    addRow(f.name+" #"+QString::number(f.instanceId)+" / "+QString::fromStdString(m.label),measurementText(m.value,QString::fromStdString(m.label),detectionScale),std::isfinite(m.value));
            }else if(f.name=="Color Patch Count"){
                auto r=runPatchCount(processed,f);valid=r.valid;pass=r.pass;value=r.value;message=QString::fromStdString(r.message);
                for(const auto&m:r.measurements)if(f.visibleMeasurements.contains(QString::fromStdString(m.id)))addRow(f.name+" #"+QString::number(f.instanceId)+" / "+QString::fromStdString(m.label),measurementText(m.value,QString::fromStdString(m.label),detectionScale),r.valid);
            }else if(f.name=="Color Measurement"){
                auto r=runColorMeasurement(processed,f);
                valid=r.valid;pass=r.pass;value=r.value;message=QString::fromStdString(r.message);
                for(const auto&m:r.measurements)if(f.visibleMeasurements.contains(QString::fromStdString(m.id)))
                    addRow(f.name+" #"+QString::number(f.instanceId)+" / "+QString::fromStdString(m.label),measurementText(m.value,QString::fromStdString(m.label),detectionScale),std::isfinite(m.value));
            }else if(f.name=="Color Recognition"){
                auto r=runColorRecognition(processed,f,false);
                valid=r.valid;pass=r.pass;value=r.value;message=QString::fromStdString(r.message);
            }else if(f.name=="Color Contrast"){
                auto r=runColorContrast(processed,f,false);
                valid=r.valid;pass=r.pass;value=r.value;message=QString::fromStdString(r.message);
            }else if(f.name=="Color Count"){
                auto r=runColorCount(processed,f,false);
                valid=r.valid;pass=r.pass;value=r.value;message=QString::fromStdString(r.message);
            }else if(f.name=="OCR Tool"){
                // Reads the preprocessed crop like every tool; draws on the frame
                // through the crop's own mapping (aligned or not).
                const auto r=sv_ocr_tool::run(f.instanceId,processed,f.ocrRect,f.extraParams,f.textParams,crop.aligned,double(img.total()),overlay,
                                              [&crop](const cv::Point2f&p){return crop.toFrame(p);});
                valid=r.ran;pass=r.pass;value=r.characters;message=ocrMessage(r);
                for(const auto&m:ocrEntries(r))if(f.visibleMeasurements.contains(QString::fromStdString(m.id)))
                    addRow(f.name+" #"+QString::number(f.instanceId)+" / "+QString::fromStdString(m.label),std::isfinite(m.value)?QString::number(m.value,'f',1):"Unavailable",std::isfinite(m.value));
                geomBoxes.push_back(f.ocrRect);
                // vizbot: keep the failing frame, with its overlay, when asked to.
                if(r.verdict&&!r.pass&&f.extraParams.value(32,1)!=0){
                    const QString dir=QDir(QFileInfo(runSourcePaths_.value(w.imageSourceId,blockImagePath(wi))).absolutePath()).filePath("ocr_tool_ng");QDir().mkpath(dir);
                    cv::imwrite(QFile::encodeName(QDir(dir).filePath(QString("ocr_tool_%1_%2_%3.png").arg(f.instanceId).arg(QFileInfo(filename).completeBaseName())
                        .arg(QDateTime::currentDateTimeUtc().toString("yyyyMMdd-hhmmsszzz")))).toStdString(),overlay);
                }
            }else if(f.name=="Code Detection"){
                const auto r=sv_code_detection::run(f.instanceId,processed,f.codeRect,f.extraParams,f.textParams,overlay,
                                                    [&crop](const cv::Point2f&p){return crop.toFrame(p);});
                valid=r.ran;pass=r.pass;value=r.count;message=codeMessage(r);
                for(const auto&m:codeEntries(r))if(f.visibleMeasurements.contains(QString::fromStdString(m.id)))
                    addRow(f.name+" #"+QString::number(f.instanceId)+" / "+QString::fromStdString(m.label),measurementText(m.value,QString::fromStdString(m.label),detectionScale),std::isfinite(m.value));
                geomBoxes.push_back(f.codeRect);
            }else if(sv_deep_learning::Model dm;sv_deep_learning::modelOf(f.name,&dm)){
                // The plugin's own drawing, carried from the crop onto the frame.
                const auto r=sv_deep_learning::run(dm,f.instanceId,processed,f.extraParams,f.textParams,overlay,
                                                   [&crop](const cv::Point2f&p){return crop.toFrame(p);});
                valid=r.ran;pass=r.pass;value=r.value;message=dlMessage(r,f.extraParams);if(!r.ran)flowInspectionFault_=true;
                for(const auto&m:dlEntries(dm,r))if(f.visibleMeasurements.contains(QString::fromStdString(m.id)))
                    addRow(f.name+" #"+QString::number(f.instanceId)+" / "+QString::fromStdString(m.label),measurementText(m.value,QString::fromStdString(m.label),detectionScale),std::isfinite(m.value));
            }else if(f.name=="Scratch Detection"){
                vizalg::Config cfg;for(double v:f.extraParams)cfg.p.push_back(v);
                auto rect=f.contourRect.empty()?cv::Rect(0,0,processed.cols,processed.rows):f.contourRect;
                auto r=coordinateSafe?sv_scratch_detection::run(processed,part,rect,cfg):sv_scratch_detection::Result();
                if(!coordinateSafe)r.message="Scratch detection requires geometry-preserving preprocessing";
                valid=r.valid;pass=r.pass;value=r.value;message=QString::fromStdString(r.message);
                auto drawPaths=[&](const std::vector<std::vector<cv::Point>>& paths,cv::Scalar color,int thickness){
                    for(const auto&path:paths){std::vector<cv::Point> mapped;for(auto p:path){auto q=crop.toFrame(cv::Point2f(p));mapped.emplace_back(cvRound(q.x),cvRound(q.y));}
                        if(!mapped.empty())cv::polylines(overlay,std::vector<std::vector<cv::Point>>{mapped},true,color,thickness,cv::LINE_AA);}
                };
                drawPaths(r.maskPaths,cv::Scalar(0,255,255),1);drawPaths(r.defects,cv::Scalar(0,0,255),2);
                for(const auto&m:r.measurements)if(f.visibleMeasurements.contains(QString::fromStdString(m.id)))
                    addRow(f.name+" #"+QString::number(f.instanceId)+" / "+QString::fromStdString(m.label),measurementText(m.value,QString::fromStdString(m.label),detectionScale),r.valid);
            }else if(f.name == "Thread Points"){
                const auto result = runThreadPoints(processed, f);
                valid = result.valid;
                pass = result.pass;
                value = result.value;
                message = QString::fromStdString(result.message);
                for (const auto& measurement : result.measurements) {
                    const bool withinLimits = threadMeasurementPass(f, measurement);
                    pass = pass && withinLimits;
                    const auto label = QString::fromStdString(measurement.label);
                    if (!withinLimits) message += " | NG " + label;
                    if (f.visibleMeasurements.contains(QString::fromStdString(measurement.id)))
                        addRow(f.name + " #" + QString::number(f.instanceId) + " / " + label,
                               measurementText(measurement.value, label, detectionScale, 2),
                               withinLimits && std::isfinite(measurement.value));
                }
                if (coordinateSafe) {
                    for (const auto& guide : result.guides) {
                        if (!threadGuideVisible(f, guide.kind)) continue;
                        sv_thread_points::drawGuide(overlay, {
                            crop.toFrame(guide.start), crop.toFrame(guide.end), guide.kind
                        });
                    }
                    for (const auto& marker : result.markers) {
                        const auto point = crop.toFrame(cv::Point2f(marker.point));
                        sv_thread_points::drawMarker(overlay, cv::Point(cvRound(point.x), cvRound(point.y)), marker.crest);
                    }
                    geomBoxes.push_back(rectBox(f.threadRect.empty()
                        ? cv::Rect(0, 0, processed.cols, processed.rows) : f.threadRect));
                } else {
                    message += " | Overlay requires geometry-preserving preprocessing";
                }
            }else if(f.name=="Contour Existence"){
                vizalg::Config cfg;for(double v:f.extraParams)cfg.p.push_back(v);
                auto roi=f.contourRect.empty()?cv::Rect(0,0,processed.cols,processed.rows):f.contourRect;
                auto r=sv_contour_existence::run(processed,roi,cfg,f.contourMaster);
                valid=r.valid;pass=r.pass;value=r.value;message=QString::fromStdString(r.message);
                for (const auto& measurement : r.measurements) {
                    const auto id = QString::fromStdString(measurement.id);
                    if (!f.visibleMeasurements.contains(id)) continue;
                    const auto label = QString::fromStdString(measurement.label);
                    addRow(f.name+" #"+QString::number(f.instanceId)+" / "+label,
                           measurementText(measurement.value,label,detectionScale,2),
                           std::isfinite(measurement.value) && r.pass);
                }
                geomBoxes.push_back(rectBox(roi));
                relationshipGeometry.kind=vision_rel::Geometry::Contour;relationshipGeometry.valid=coordinateSafe&&r.valid&&!r.contours.empty();
                for(const auto&c:r.contours){
                    std::vector<cv::Point> path;path.reserve(c.points.size());
                    std::vector<cv::Point2f> measured;measured.reserve(c.points.size());
                    for(const auto&p:c.points){auto q=crop.toFrame(cv::Point2f(p));path.emplace_back(cvRound(q.x),cvRound(q.y));measured.push_back(q);}
                    relationshipGeometry.contours.push_back(std::move(measured));
                    const cv::Scalar color = contourExistenceUsesShape(f) && std::isfinite(r.value) && !r.pass ? cv::Scalar(0,0,255)
                        : c.depth%2 ? cv::Scalar(255,180,0) : cv::Scalar(0,255,0);
                    if(path.size()>1)cv::polylines(overlay,std::vector<std::vector<cv::Point>>{path},true,color,std::max(1,std::min(10,int(vizalg::param(cfg,20,2)))),cv::LINE_AA);
                }
            }else if(f.name=="Contour Match"){
                const int rank = int(f.extraParams.value(1, 1));
                auto r = sv_contour_match::run(processed, f.contourRect, f.contourMaster,
                                               false, contourMatchLimits(f), rank);
                valid=r.valid;pass=r.pass;value=r.value;message=QString::fromStdString(r.message);
                geomBoxes.push_back(rectBox(f.contourRect));
                if (coordinateSafe && r.boundary.size() > 1) {
                    std::vector<cv::Point> path;
                    path.reserve(r.boundary.size());
                    for (const auto& point : r.boundary) {
                        const auto mapped = crop.toFrame(cv::Point2f(point));
                        path.emplace_back(cvRound(mapped.x), cvRound(mapped.y));
                    }
                    const cv::Scalar color = pass ? cv::Scalar(0,255,0) : cv::Scalar(0,0,255);
                    cv::polylines(overlay, std::vector<std::vector<cv::Point>>{path},
                                  true, color, 2, cv::LINE_AA);
                }
            }else if(f.name=="Template Match"){
                int margin=f.extraParams.isEmpty()?12:int(f.extraParams[0]);
                auto r=sv_template_match::run(processed,f.templateRect,f.templateMaster,false,margin,f.minValue,f.maxValue);
                valid=r.valid;pass=r.pass;value=r.value;message=QString::fromStdString(r.message);
                geomBoxes.push_back(f.templateRect);
            }else if(f.name=="Gray Area"){
                vizalg::Config cfg;for(double v:f.extraParams)cfg.p.push_back(v);
                auto r=sv_gray_area::run(processed,cfg,f.grayRect,f.grayMasterArea,false,f.minValue,f.maxValue);
                valid=r.valid;pass=r.pass;value=r.value;message=QString::fromStdString(r.message);
                geomBoxes.push_back(rectBox(f.grayRect));
            }else if(f.name=="Spot Existence"){
                geomBoxes.push_back(rectBox(f.spotRect));
                sv_spot::Args a;a.roi=f.spotRect;
                if(f.extraParams.size()>0)a.minArea=int(f.extraParams[0]);
                if(f.extraParams.size()>1)a.maxArea=int(f.extraParams[1]);
                if(f.extraParams.size()>2)a.countThreshold=int(f.extraParams[2]);
                if(f.extraParams.size()>3)a.existOK=f.extraParams[3]!=0;
                auto r=sv_spot::run(processed,a);
                valid=r.valid;pass=r.pass;value=r.count;message=QString::fromStdString(r.message);
            }else if(vizcat::supported(f.name)){
                vizalg::Config cfg;for(double x:f.extraParams)cfg.p.push_back(x);auto&model=trainedModels_[f.instanceId];vizalg::Result r;
                cfg.center=f.edgeCenter;cfg.innerRadius=f.edgeInner;cfg.outerRadius=f.edgeOuter;
                r=vizalg::edge_count(processed,cfg,model,false);
                valid=r.valid;pass=r.pass;value=r.value;message=QString::fromStdString(r.message);
                geomCircles.push_back({f.edgeCenter,-float(f.edgeInner)});geomCircles.push_back({f.edgeCenter,-float(f.edgeOuter)});
            }else {++ng;flowInspectionFault_=true;addRow(f.name,"Unsupported detection",false);continue;}
            if(valid&&std::isfinite(value))flowValues_[f.instanceId]=value;
            count++;if(!pass||!valid)ng++;pass=pass&&valid;
            const bool scoreInMessage = f.name == "Contour Existence" && contourExistenceUsesShape(f);
            addRow(f.name+QString(" #%1 (ROI %2)%3").arg(f.instanceId).arg(f.roiId).arg(crop.aligned?" [aligned]":""),valid&&!scoreInMessage?measurementText(value,f.name=="Circle Existence"?QString("px"):QString(),detectionScale,2)+" | "+message:message,pass);
            const cv::Scalar verdict=pass?cv::Scalar(0,200,0):cv::Scalar(0,0,220);
            if(crop.aligned){
                // The source ROI where it sits on the moved part, and the
                // feature's own search geometry carried with it.
                const auto outline=roiOutlineInFrame(*roi,&fix.t);
                cv::polylines(overlay,outline,true,verdict,2,cv::LINE_AA);
                const cv::Scalar tool(255,200,0);
                for(const auto&b:geomBoxes){if(b.size.width<=0||b.size.height<=0)continue;cv::Point2f p[4];crop.toFrame(b).points(p);for(int k=0;k<4;++k)cv::line(overlay,p[k],p[(k+1)%4],tool,1,cv::LINE_AA);}
                for(const auto&l:geomLines)cv::line(overlay,crop.toFrame(l.first),crop.toFrame(l.second),cv::Scalar(0,255,0),2,cv::LINE_AA);
                // Negative radius = a search ring (thin), positive = a fitted circle.
                for(const auto&c:geomCircles){const float rad=std::abs(c.second)*float(crop.scale());if(rad<=0)continue;
                    cv::circle(overlay,crop.toFrame(c.first),cvRound(rad),c.second<0?tool:cv::Scalar(0,255,0),c.second<0?1:2,cv::LINE_AA);}
                const cv::Rect b=cv::boundingRect(outline);
                cv::putText(overlay,std::to_string(f.instanceId)+(pass?" OK":" NG"),cv::Point(std::max(0,b.x),std::max(15,b.y-5)),cv::FONT_HERSHEY_SIMPLEX,.5,verdict,1);
            }else{
            auto box=cv::Rect(int(roi->center.x()-roi->width/2),int(roi->center.y()-roi->height/2),int(roi->width),int(roi->height))&cv::Rect(0,0,img.cols,img.rows);
            if(box.area()>0){cv::rectangle(overlay,box,pass?cv::Scalar(0,200,0):cv::Scalar(0,0,220),2);
                cv::putText(overlay,std::to_string(f.instanceId)+(pass?" OK":" NG"),cv::Point(box.x,std::max(15,box.y-5)),cv::FONT_HERSHEY_SIMPLEX,.5,pass?cv::Scalar(0,200,0):cv::Scalar(0,0,220),1);}
            }
        }
        {
            QHash<QString,RelNumber> relNumbers;
            // Reuse actual geometries from the detection pass, in frame coordinates.
            for(const auto&rel:w.relationships){
                if(!rel.active||rel.enabled.isEmpty())continue;
                QString prefix=QString("R%1 / ").arg(rel.id)+(rel.name.isEmpty()?QString():rel.name+" / ");
                if(!rel.operation.isEmpty()){
                    if(!rel.enabled.contains("value"))continue;++count;auto v=derivedNumber(rel,relNumbers);
                    bool valid=std::isfinite(v.value);bool pass=valid&&(!rel.minimum.contains("value")||v.value>=rel.minimum.value("value"))&&(!rel.maximum.contains("value")||v.value<=rel.maximum.value("value"));
                    if(valid)relNumbers.insert(relKey(rel.id,"value"),v);if(!pass)++ng;if(!valid)flowInspectionFault_=true;
                    addRow(prefix+rel.operation,valid?measurementText(v.value,v.unit,v.scale)+(pixelPower(v.unit)?QString():" "+v.unit):"Invalid or unavailable relationship input",pass);continue;
                }
                const DetectionFeature *fa=nullptr,*fb=nullptr;
                for(const auto&f:w.detections){if(f.instanceId==rel.aId&&f.enabled)fa=&f;if(f.instanceId==rel.bId&&f.enabled)fb=&f;}
                if(!fa||!fb){++count;++ng;flowInspectionFault_=true;addRow(prefix+"Relationship","Missing or disabled source detection",false);continue;}
                const double scale=relationshipScale(*fa,*fb,mmScale);
                QString group=relationGroup(fa,fb),err="Detection failed, rank unavailable or geometric preprocessing changed coordinates";
                auto ga=relationshipCache.value(rel.aId);auto gb=relationshipCache.value(rel.bId);
                vision_rel::contour_rel::select(ga,rel.rankA);vision_rel::contour_rel::select(gb,rel.rankB);
                vision_rel::contour_rel::order(ga,gb);
                int matched=0;
                for(const auto&entry:vision_rel::catalog()){
                    QString key=QString::fromStdString(entry.id);
                    if(QString::fromStdString(entry.group)!=group||!rel.enabled.contains(key))continue;
                    ++matched;++count; if(!ga.valid||!gb.valid){addRow(prefix+QString::fromStdString(entry.label),"Invalid source: "+err,false);++ng;flowInspectionFault_=true;continue;}
                    auto v=entry.fn(ga,gb);
                    if(!v.valid()){addRow(prefix+QString::fromStdString(entry.label),"Unavailable",false);++ng;flowInspectionFault_=true;continue;}
                    relNumbers.insert(relKey(rel.id,key),RelNumber{v.v,QString::fromStdString(entry.unit),scale});
                    bool pass=(!rel.minimum.contains(key)||v.v>=rel.minimum.value(key))&&(!rel.maximum.contains(key)||v.v<=rel.maximum.value(key));
                    if(!pass)++ng;
                    addRow(prefix+QString::fromStdString(entry.label),measurementText(v.v,QString::fromStdString(entry.unit),scale)+(pixelPower(QString::fromStdString(entry.unit))?QString():" "+QString::fromStdString(entry.unit)),pass);
                    if(v.witness){cv::line(overlay,v.p,v.q,cv::Scalar(90,255,100),2,cv::LINE_AA);
                        auto mid=(v.p+v.q)*.5f;cv::putText(overlay,std::to_string(v.v).substr(0,7),mid,cv::FONT_HERSHEY_SIMPLEX,.55,cv::Scalar(90,255,100),2);}
                }
                if(matched!=rel.enabled.size()){++count;++ng;flowInspectionFault_=true;addRow(prefix+"Relationship","Unknown or incompatible measurement",false);}
            }
        }
        for(auto it=relationshipCache.constBegin();it!=relationshipCache.constEnd();++it)if(it.value().valid)flowGeometry_[it.key()]=it.value();
        if(count==0)flowInspectionFault_=true;return count>0&&ng==0;
    }
    void loadProject(){
        QString path=QFileDialog::getOpenFileName(this,"Load Inspection Project",QString(),"Project JSON (*.json)");if(path.isEmpty())return;
        QFile f(path);if(!f.open(QIODevice::ReadOnly)){QMessageBox::warning(this,"Load","Could not open project.");return;}
        QJsonParseError err;QJsonDocument d=QJsonDocument::fromJson(f.readAll(),&err);if(err.error!=QJsonParseError::NoError||!d.isObject()){QMessageBox::warning(this,"Load","Invalid JSON.");return;}
        QJsonObject root=d.object();QVector<InspectWindow> restored;int maxROI=0;int maxDetectionId=0;int maxRelId=root.value("next_relationship_id").toInt(1)-1;
        for(auto v:root.value("windows").toArray()){QJsonObject j=v.toObject();InspectWindow w;w.name=j.value("name").toString();w.description=j.value("description").toString();w.enabled=j.value("enabled").toBool(true);w.imageSourceId=j.value("image_source_id").toInt(0);
            for(auto rv:j.value("rois").toArray()){auto jr=rv.toObject();ROI r;r.id=jr.value("id").toInt();maxROI=std::max(maxROI,r.id);r.type=jr.value("type").toInt();r.center=QPointF(jr.value("cx").toDouble(),jr.value("cy").toDouble());r.width=jr.value("width").toDouble(120);r.height=jr.value("height").toDouble(120);r.angle=jr.value("angle").toDouble();r.inner=jr.value("inner").toDouble(35);if(r.type>=0&&r.type<=3)w.rois.push_back(r);}
            for(auto sv:j.value("steps").toArray()){auto js=sv.toObject();sv_preprocessing_step st;st.op=Op(js.value("op").toInt(10));st.enabled=js.value("enabled").toBool(true);st.min_thresh=js.value("min_thresh").toInt(40);st.max_thresh=js.value("max_thresh").toInt(180);st.part_dark=js.value("part_dark").toBool(false);st.kernel_size=js.value("kernel_size").toInt(3);st.kernel_shape=js.value("kernel_shape").toInt();st.iterations=js.value("iterations").toInt(1);st.component_min_area=js.value("component_min_area").toInt(20);st.component_max_area=js.value("component_max_area").toInt(0);st.component_connectivity=js.value("component_connectivity").toInt(8);st.component_invert=js.value("component_invert").toBool(false);st.sigma=js.value("sigma").toDouble();st.strength=js.value("strength").toDouble(1);st.threshold1=js.value("threshold1").toDouble(50);st.threshold2=js.value("threshold2").toDouble(150);st.norm_low=js.value("norm_low").toDouble();st.norm_high=js.value("norm_high").toDouble(255);st.clip_limit=js.value("clip_limit").toDouble(2);st.tile_size=js.value("tile_size").toInt(8);st.stretch_low_percent=js.value("stretch_low_percent").toDouble(1);st.stretch_high_percent=js.value("stretch_high_percent").toDouble(99);st.color_space=js.value("color_space").toInt(1);st.color_channel=js.value("color_channel").toInt();st.flip_code=js.value("flip_code").toInt(1);st.angle_deg=js.value("angle_deg").toDouble();st.scale=js.value("scale").toDouble(1);auto cr=js.value("crop").toArray();if(cr.size()==4)st.crop=cv::Rect(cr[0].toInt(),cr[1].toInt(),cr[2].toInt(),cr[3].toInt());auto lo=js.value("color_min").toArray(),hi=js.value("color_max").toArray();for(int c=0;c<3;c++){if(lo.size()==3)st.color_min[c]=lo[c].toDouble();if(hi.size()==3)st.color_max[c]=hi[c].toDouble();}auto a=js.value("affine").toArray(),p=js.value("perspective").toArray();if(a.size()==6)for(int r=0;r<2;r++)for(int c=0;c<3;c++)st.affine(r,c)=a[r*3+c].toDouble();if(p.size()==9)for(int r=0;r<3;r++)for(int c=0;c<3;c++)st.perspective(r,c)=p[r*3+c].toDouble();w.steps.push_back(st);}
            w.pixelToMm=j.value("pixel_to_mm").toDouble(0.01);
            {const auto jf=j.value("fixture").toObject();
             if(!jf.isEmpty()){auto&fx=w.fixture;auto&s=fx.settings;fx.defined=true;fx.enabled=jf.value("enabled").toBool(true);
                auto fr=jf.value("roi").toArray();if(fr.size()==4)fx.roi=cv::Rect(fr[0].toInt(),fr[1].toInt(),fr[2].toInt(),fr[3].toInt());
                s.minMatchScore=jf.value("min_score").toDouble(s.minMatchScore);s.angleRangeDeg=jf.value("angle_range").toDouble(s.angleRangeDeg);
                s.thresholdVal=jf.value("threshold").toInt(s.thresholdVal);s.searchMarginPct=jf.value("search_margin").toDouble(s.searchMarginPct);
                s.morphKernel=jf.value("morph_kernel").toInt(s.morphKernel);s.useGradient=jf.value("gradient").toBool(false);s.usePatch=jf.value("patch").toBool(false);s.contourSymmetric=jf.value("contour_symmetric").toBool(false);
                for(auto id:jf.value("visible_info").toArray())fx.visibleInfo.insert(id.toString());
                s.method=jf.value("method").toString("AUTO").toStdString();
                for(auto m:jf.value("method_plan").toArray())fx.model.plan.push_back(m.toString().toStdString());
                fx.model.checkSummary=jf.value("method_check").toString().toStdString();
                const QString rel=jf.value("reference").toString();
                if(!rel.isEmpty()){
                    const QString abs=QDir(QFileInfo(path).absolutePath()).filePath(rel);
                    cv::Mat ref=cv::imread(QFile::encodeName(abs).toStdString(),cv::IMREAD_GRAYSCALE);
                    if(!ref.empty()&&fx.roi.area()>0){fx.model.reference=ref;fx.model.roi=fx.roi;fx.lastMessage="Loaded from "+rel+" (re-learned on first use).";}
                    else fx.lastMessage="Reference image missing ("+rel+") - teach the fixture again.";
                }else fx.lastMessage="Not taught.";
             }}
            for(auto dv:j.value("detections").toArray()){auto jd=dv.toObject();DetectionFeature d;d.instanceId=jd.value("instance_id").toInt(++maxDetectionId);
                maxDetectionId=std::max(maxDetectionId,d.instanceId);
                d.name=jd.value("name").toString();
                d.mmPerPixel=jd.value("mm_per_pixel").toDouble(-1.0);
                auto sr=jd.value("spot_roi").toArray();if(sr.size()==4)d.spotRect=cv::Rect(sr[0].toInt(),sr[1].toInt(),sr[2].toInt(),sr[3].toInt());if(d.name=="Edge Count")d.name="Edge Existence";d.category=jd.value("category").toString();d.roiId=jd.value("roi_id").toInt();d.enabled=jd.value("enabled").toBool(true);d.roiAlignment=jd.value("roi_alignment").toBool(false);d.roiLocked=jd.value("roi_locked").toBool(false);auto jl=jd.value("line").toObject();if(!jl.isEmpty()){
                d.line.direction=jl.value("direction").toInt();d.line.polarity=jl.value("polarity").toInt();d.line.sensitivity=jl.value("sensitivity").toInt(60);d.line.line_rate=jl.value("line_rate").toDouble(60);d.line.scan_count=jl.value("scan_count").toInt(30);d.line.max_fit_error=jl.value("max_fit_error").toDouble(3);auto c=jl.value("center").toArray(),z=jl.value("size").toArray();if(c.size()==2&&z.size()==2)d.line.search=cv::RotatedRect(cv::Point2f(c[0].toDouble(),c[1].toDouble()),cv::Size2f(z[0].toDouble(),z[1].toDouble()),jl.value("angle").toDouble());}
                auto jc=jd.value("circle").toObject();if(!jc.isEmpty()){
                    auto&a=d.circle;a.center=cv::Point2f(jc.value("cx").toDouble(-1),jc.value("cy").toDouble(-1));
                    a.c1_rad=jc.value("c1").toDouble(150);a.c2_rad=jc.value("c2").toDouble(500);
                    a.scan_direction=jc.value("scan_direction").toInt(0);a.edge_polarity=jc.value("edge_polarity").toInt(1);
                    a.edge_type=jc.value("edge_type").toInt(0);a.sensitivity=jc.value("sensitivity").toInt(90);
                    a.circle_rate=jc.value("circle_rate").toInt(25);a.scan_count=jc.value("scan_count").toInt(720);
                    a.outlier_tolerance=jc.value("outlier_tolerance").toDouble(8);
                    // "range_low"/"range_high" in older projects are ignored (diameter limits removed).
                }
                auto er=jd.value("edge_ring").toObject();if(!er.isEmpty()){
                    d.edgeCenter=cv::Point2f(er.value("cx").toDouble(-1),er.value("cy").toDouble(-1));
                    d.edgeInner=er.value("inner").toDouble();d.edgeOuter=er.value("outer").toDouble();
                }
                for(auto val:jd.value("extra_params").toArray())d.extraParams.append(val.toDouble());
                if(d.name=="Color Patch Count"){
                    auto rect=jd.value("patch_detection_roi").toArray();if(rect.size()==4)d.colorRect=cv::Rect(rect[0].toInt(),rect[1].toInt(),rect[2].toInt(),rect[3].toInt());
                    d.patchMaster.colors.clear();d.colorSamples.clear();
                    for(auto v:jd.value("patch_colors").toArray()){
                        if(d.patchMaster.colors.size()>=8)break;auto o=v.toObject();sv_color_patch_count::Color c;
                        c.name=o.value("name").toString().toStdString();auto hsv=o.value("hsv").toArray();
                        if(hsv.size()==6){c.hLow=qBound(0,hsv[0].toInt(),179);c.hHigh=qBound(0,hsv[1].toInt(),179);c.sLow=qBound(0,hsv[2].toInt(),255);c.sHigh=qBound(0,hsv[3].toInt(),255);c.vLow=qBound(0,hsv[4].toInt(),255);c.vHigh=qBound(0,hsv[5].toInt(),255);c.valid=o.value("valid").toBool();}
                        c.hole=qMax(0,o.value("hole").toInt());c.area=qMax(0,o.value("area").toInt(200));c.identify=qMax(0,o.value("identify").toInt());
                        d.patchMaster.colors.push_back(c);auto r=o.value("roi").toArray();d.colorSamples.push_back(r.size()==4?cv::Rect(r[0].toInt(),r[1].toInt(),r[2].toInt(),r[3].toInt()):cv::Rect());
                    }
                    if(d.patchMaster.colors.empty()){d.patchMaster.colors.emplace_back();d.colorSamples.emplace_back();}
                    for(auto v:jd.value("patch_shields").toArray()){
                        if(d.patchMaster.shields.size()>=4)break;std::vector<cv::Point> pts;
                        for(auto q:v.toArray()){auto a=q.toArray();if(a.size()==2&&pts.size()<12)pts.emplace_back(a[0].toInt(),a[1].toInt());}
                        if(pts.size()>=3)d.patchMaster.shields.push_back(pts);
                    }
                    d.recognitionCategory=qBound(0,jd.value("patch_category").toInt(),int(d.patchMaster.colors.size())-1);
                }
                if(d.name=="Color Measurement"){
                    auto a=jd.value("color_measurement_roi").toArray();
                    if(a.size()==4)d.colorRect=cv::Rect(a[0].toInt(),a[1].toInt(),a[2].toInt(),a[3].toInt());
                }
                if(d.name=="Color Recognition"){
                    auto a=jd.value("recognition_detection_roi").toArray();
                    if(a.size()==4)d.colorRect=cv::Rect(a[0].toInt(),a[1].toInt(),a[2].toInt(),a[3].toInt());
                    d.colorSamples.clear();d.recognitionNames.clear();
                    for(auto v:jd.value("recognition_samples").toArray()){
                        auto o=v.toObject();auto b=o.value("roi").toArray();
                        if(b.size()!=4||d.colorSamples.size()>=4)break;
                        d.colorSamples.emplace_back(b[0].toInt(),b[1].toInt(),b[2].toInt(),b[3].toInt());
                        d.recognitionNames.append(o.value("name").toString(QString("Label %1").arg(int(d.colorSamples.size()))));
                        sv_color_recognition::Model m;auto c=o.value("center").toArray(),s=o.value("spread").toArray();
                        if(c.size()==3&&s.size()==3){for(int k=0;k<3;++k){m.center[k]=float(c[k].toDouble());m.spread[k]=float(s[k].toDouble());}m.valid=o.value("valid").toBool();}
                        d.recognitionMaster.labels.push_back(m);
                    }
                    if(d.colorSamples.empty()){d.colorSamples.emplace_back();d.recognitionNames.append("Label 1");}
                    d.recognitionCategory=qBound(0,jd.value("recognition_category").toInt(),int(d.colorSamples.size())-1);
                }
                if(d.name=="Color Contrast"){
                    // Older projects used extra_params[1] for sensitivity, not maximum score.
                    if(jd.value("contrast_range_version").toInt()!=1&&d.extraParams.size()>1){
                        d.extraParams[0]=qMax(0.0,d.extraParams[0]-5.0*qBound(0.0,d.extraParams[1],2.0));
                        d.extraParams[1]=100;
                    }
                    d.contrastMaster.score=jd.value("contrast_master_score").toDouble(-1);
                    if(d.contrastMaster.score<0||d.contrastMaster.score>100)d.contrastMaster.score=-1;
                    auto a=jd.value("contrast_detection_roi").toArray(),b=jd.value("contrast_reference_roi").toArray();
                    if(a.size()==4)d.colorRect=cv::Rect(a[0].toInt(),a[1].toInt(),a[2].toInt(),a[3].toInt());
                    if(b.size()==4)d.colorSamples[0]=cv::Rect(b[0].toInt(),b[1].toInt(),b[2].toInt(),b[3].toInt());
                    QByteArray bytes=QByteArray::fromBase64(jd.value("contrast_master_png").toString().toLatin1());
                    if(!bytes.isEmpty()){
                        std::vector<uchar> encoded(bytes.begin(),bytes.end());
                        try{d.contrastMaster.patch=cv::imdecode(encoded,cv::IMREAD_COLOR);}catch(const cv::Exception&){d.contrastMaster.patch.release();}
                    }
                }
                if(d.name=="Color Count"){
                    auto cr=jd.value("color_detection_roi").toArray();
                    if(cr.size()==4)d.colorRect=cv::Rect(cr[0].toInt(),cr[1].toInt(),cr[2].toInt(),cr[3].toInt());
                    d.minValue=jd.value("color_min_count").toDouble(1);d.maxValue=jd.value("color_max_count").toDouble(999);
                    d.colorSamples.clear();
                    for(auto v:jd.value("color_samples").toArray()){
                        auto a=v.toArray();if(a.size()==4&&d.colorSamples.size()<16)d.colorSamples.emplace_back(a[0].toInt(),a[1].toInt(),a[2].toInt(),a[3].toInt());
                    }
                    if(d.colorSamples.empty())d.colorSamples.emplace_back();
                    for(auto v:jd.value("color_models").toArray()){
                        auto o=v.toObject();auto l=o.value("lower").toArray(),h=o.value("upper").toArray();
                        if(l.size()!=3||h.size()!=3||d.colorMaster.colors.size()>=16)break;
                        sv_color_count::Model m;
                        for(int c=0;c<3;++c){m.lower[c]=uchar(qBound(0,l[c].toInt(),c==0?179:255));m.upper[c]=uchar(qBound(0,h[c].toInt(),c==0?179:255));}
                        m.valid=o.value("valid").toBool();d.colorMaster.colors.push_back(m);
                    }
                    if(d.colorMaster.colors.size()!=d.colorSamples.size())d.colorMaster.colors.clear();
                }
                if(d.name=="OCR Tool"){
                    auto orr=jd.value("ocr_roi").toArray();
                    if(orr.size()==5)d.ocrRect=cv::RotatedRect(cv::Point2f(orr[0].toDouble(),orr[1].toDouble()),cv::Size2f(orr[2].toDouble(),orr[3].toDouble()),orr[4].toDouble());
                    for(auto t:jd.value("text_params").toArray())d.textParams<<t.toString();
                    // A project saved by an older build: fill what it did not have.
                    const auto nums=sv_ocr_tool::defaultNumbers();while(d.extraParams.size()<nums.size())d.extraParams<<nums[d.extraParams.size()];
                    while(d.textParams.size()<sv_ocr_tool::kTextSlots)d.textParams<<QString();
                }
                if(d.name=="Code Detection"){
                    auto crr=jd.value("code_roi").toArray();
                    if(crr.size()==5)d.codeRect=cv::RotatedRect(cv::Point2f(crr[0].toDouble(),crr[1].toDouble()),cv::Size2f(crr[2].toDouble(),crr[3].toDouble()),crr[4].toDouble());
                    for(auto t:jd.value("text_params").toArray())d.textParams<<t.toString();
                    const auto nums=sv_code_detection::defaultNumbers();while(d.extraParams.size()<nums.size())d.extraParams<<nums[d.extraParams.size()];
                    while(d.textParams.size()<sv_code_detection::kTextSlots)d.textParams<<QString();
                }
                if(sv_deep_learning::Model dm;sv_deep_learning::modelOf(d.name,&dm)){
                    for(auto t:jd.value("text_params").toArray())d.textParams<<t.toString();
                    const auto nums=sv_deep_learning::defaultNumbers(dm);while(d.extraParams.size()<nums.size())d.extraParams<<nums[d.extraParams.size()];
                    while(d.textParams.size()<sv_deep_learning::kTextSlots)d.textParams<<QString();
                }
                if (d.name == "Thread Points") {
                    const auto rect = jd.value("thread_roi").toArray();
                    if (rect.size() == 4)
                        d.threadRect = cv::Rect(rect[0].toInt(), rect[1].toInt(), rect[2].toInt(), rect[3].toInt());
                    d.threadLimits = jd.value("thread_limits").toObject();
                }
                if(d.name=="Contour Existence"||d.name=="Scratch Detection"){
                    auto cr=jd.value("contour_roi").toArray();
                    if(cr.size()==4)d.contourRect=cv::Rect(cr[0].toInt(),cr[1].toInt(),cr[2].toInt(),cr[3].toInt());
                }
                if(d.name=="Contour Match"){
                    auto cr=jd.value("contour_roi").toArray();
                    if(cr.size()==4)d.contourRect=cv::Rect(cr[0].toInt(),cr[1].toInt(),cr[2].toInt(),cr[3].toInt());
                }
                if(d.name=="Contour Match"||d.name=="Contour Existence"){
                    for(auto v:jd.value("contour_master").toArray()){
                        auto pt=v.toArray();if(pt.size()==2)d.contourMaster.points.emplace_back(pt[0].toInt(),pt[1].toInt());
                    }
                }
                if(d.name=="Template Match"){
                    auto tr=jd.value("template_roi").toArray();
                    if(tr.size()==5)d.templateRect=cv::RotatedRect(cv::Point2f(tr[0].toDouble(),tr[1].toDouble()),cv::Size2f(tr[2].toDouble(),tr[3].toDouble()),tr[4].toDouble());
                    d.minValue=jd.value("template_min_score").toDouble(70);
                    d.maxValue=jd.value("template_max_score").toDouble(100);
                    auto fs=jd.value("template_frame_size").toArray();
                    if(fs.size()==2)d.templateMaster.frameSize=cv::Size(fs[0].toInt(),fs[1].toInt());
                    QByteArray bytes=QByteArray::fromBase64(jd.value("template_master_png").toString().toLatin1());
                    if(!bytes.isEmpty()){
                        std::vector<uchar> encoded(bytes.begin(),bytes.end());
                        try{d.templateMaster.patch=cv::imdecode(encoded,cv::IMREAD_GRAYSCALE);}catch(const cv::Exception&){d.templateMaster.patch.release();}
                    }
                }
                if(d.name=="Gray Area"){
                    auto gr=jd.value("gray_roi").toArray();
                    if(gr.size()==4)d.grayRect=cv::Rect(gr[0].toInt(),gr[1].toInt(),gr[2].toInt(),gr[3].toInt());
                    d.grayMasterArea=jd.value("gray_master_area").toInt();
                    d.minValue=jd.value("gray_min_value").toDouble(0);
                    d.maxValue=jd.value("gray_max_value").toDouble(99999999);
                    // Older Gray Area projects stored 13 parameters including preprocessing.
                    // Keep the six measurement settings; shared preprocessing must be configured explicitly.
                    if(d.extraParams.size()==13){
                        const QVector<double> old=d.extraParams;
                        d.extraParams={old[0],old[1],old[2],old[8],old[9],old[10]};
                        d.grayMasterArea=0; // re-teach using the common binary pipeline
                    }
                }
                // Legacy Edge Existence projects stored eight parameters with
                // threshold and reverse-range fields. Migrate to the new six
                // parameters: quantity, expected, minimum length, direction,
                // polarity, and edge mode.
                if(d.name=="Edge Existence" && d.extraParams.size()==8){
                    const QVector<double> old=d.extraParams;
                    d.extraParams={old[2],old[3],old[4],0.0,0.0,old[7]};
                }
                for(auto id:jd.value("visible_measurements").toArray())d.visibleMeasurements.insert(id.toString());
                w.detections.push_back(d);}
            for(auto rv:j.value("relationships").toArray()){
                auto jr=rv.toObject();RelationshipPair pair;pair.id=jr.value("id").toInt();if(pair.id<=0)pair.id=++maxRelId;maxRelId=qMax(maxRelId,pair.id);pair.name=jr.value("name").toString();pair.operation=jr.value("operation").toString();pair.sourceA=jr.value("source_a").toString();pair.sourceB=jr.value("source_b").toString();pair.active=jr.value("active").toBool(true);pair.aId=jr.value("a_id").toInt();pair.bId=jr.value("b_id").toInt();
                for(auto key:jr.value("enabled").toArray())pair.enabled.insert(key.toString());
                pair.rankA=qBound(1,jr.value("rank_a").toInt(1),10000);pair.rankB=qBound(1,jr.value("rank_b").toInt(1),10000);
                for(auto field:{QString("minimum"),QString("maximum")}){auto obj=jr.value(field).toObject();auto&limits=field=="minimum"?pair.minimum:pair.maximum;for(auto it=obj.begin();it!=obj.end();++it)if(it.value().isDouble())limits.insert(it.key(),it.value().toDouble());}
                w.relationships.push_back(pair);
            }
            restored.push_back(w);
        }
        if(restored.isEmpty()){QMessageBox::warning(this,"Load","No inspection windows in project.");return;}
        flowHistory_.clear();windows_=restored;flow_.load(root.value("flowchart").toObject(),windows_.size());flowSelected_=0;flowStates_.clear();active_=0;nextRoiId_=maxROI+1;nextDetectionId_=maxDetectionId+1;nextRelationshipId_=maxRelId+1;userEdit_->setText(root.value("operator").toString());projectEdit_->setText(root.value("project_name").toString());imageSources_.clear();for(auto value:root.value("image_sources").toArray()){auto j=value.toObject();QString p=j.value("path").toString();if(QDir::isRelativePath(p)&&!p.isEmpty())p=QDir(QFileInfo(path).absolutePath()).filePath(p);imageSources_.push_back({j.value("name").toString(QString("Image %1").arg(imageSources_.size()+1)),p,qBound(0,j.value("crop").toInt(),2),decodeSource(p)});}if(imageSources_.isEmpty()){QString p=root.value("image_path").toString();imageSources_.push_back({"Image 1",p,qBound(0,root.value("import_crop_mode").toInt(),2),decodeSource(p)});}QVector<ImageSource> independent;for(auto &w:windows_){ImageSource src;if(sourceExists(w.imageSourceId))src=imageSources_[w.imageSourceId];src.name=w.name+" image";w.imageSourceId=independent.size();independent.push_back(src);}imageSources_=independent;importSource_=0;runFiles_.clear();showImportSource(0);QStringList missing;for(const auto&src:imageSources_)if(src.raw.empty())missing<<src.name;if(!missing.isEmpty())QMessageBox::warning(this,"Image missing","Reimport these sources before running: "+missing.join(", "));navigate(2);
    }
    void saveProject(){QString path=QFileDialog::getSaveFileName(this,"Save Inspection Project","inspection_project.json","Project JSON (*.json)");if(path.isEmpty())return;QJsonObject top;top["version"]=3;QJsonArray sources;for(const auto&src:imageSources_)sources.append(QJsonObject{{"name",src.name},{"path",src.path},{"crop",src.crop}});top["image_sources"]=sources;top["next_relationship_id"]=nextRelationshipId_;top["operator"]=userEdit_->text();top["project_name"]=projectEdit_->text();top["image_path"]=imageSources_[0].path;top["import_crop_mode"]=imageSources_[0].crop;QJsonArray wins;QStringList fixtureSaveErrors;
        for(const auto&w:windows_){QJsonObject jw;jw["name"]=w.name;jw["description"]=w.description;jw["enabled"]=w.enabled;jw["image_source_id"]=w.imageSourceId;QJsonArray rois,steps;for(const auto&r:w.rois){QJsonObject j;j["id"]=r.id;j["type"]=r.type;j["cx"]=r.center.x();j["cy"]=r.center.y();j["width"]=r.width;j["height"]=r.height;j["angle"]=r.angle;j["inner"]=r.inner;rois.append(j);}jw["rois"]=rois;for(const auto&s:w.steps){QJsonObject j;j["op"]=int(s.op);j["enabled"]=s.enabled;j["min_thresh"]=s.min_thresh;j["max_thresh"]=s.max_thresh;j["part_dark"]=s.part_dark;j["kernel_size"]=s.kernel_size;j["kernel_shape"]=s.kernel_shape;j["iterations"]=s.iterations;j["component_min_area"]=s.component_min_area;j["component_max_area"]=s.component_max_area;j["component_connectivity"]=s.component_connectivity;j["component_invert"]=s.component_invert;j["sigma"]=s.sigma;j["strength"]=s.strength;j["threshold1"]=s.threshold1;j["threshold2"]=s.threshold2;j["norm_low"]=s.norm_low;j["norm_high"]=s.norm_high;j["clip_limit"]=s.clip_limit;j["tile_size"]=s.tile_size;j["stretch_low_percent"]=s.stretch_low_percent;j["stretch_high_percent"]=s.stretch_high_percent;j["color_space"]=s.color_space;j["color_channel"]=s.color_channel;j["flip_code"]=s.flip_code;j["angle_deg"]=s.angle_deg;j["scale"]=s.scale;j["crop"]=QJsonArray{s.crop.x,s.crop.y,s.crop.width,s.crop.height};j["color_min"]=QJsonArray{s.color_min[0],s.color_min[1],s.color_min[2]};j["color_max"]=QJsonArray{s.color_max[0],s.color_max[1],s.color_max[2]};QJsonArray a,p;for(int r=0;r<2;r++)for(int c=0;c<3;c++)a.append(s.affine(r,c));for(int r=0;r<3;r++)for(int c=0;c<3;c++)p.append(s.perspective(r,c));j["affine"]=a;j["perspective"]=p;steps.append(j);}jw["steps"]=steps;jw["pixel_to_mm"]=w.pixelToMm;
            if(w.fixture.defined){
                // The reference image is the single source of truth: it is
                // re-learned on load, so settings changes always take effect.
                const auto&fx=w.fixture;const auto&s=fx.settings;QJsonObject jf;
                jf["enabled"]=fx.enabled;jf["roi"]=QJsonArray{fx.roi.x,fx.roi.y,fx.roi.width,fx.roi.height};
                jf["min_score"]=s.minMatchScore;jf["angle_range"]=s.angleRangeDeg;jf["threshold"]=s.thresholdVal;
                jf["search_margin"]=s.searchMarginPct;jf["morph_kernel"]=s.morphKernel;jf["gradient"]=s.useGradient;jf["patch"]=s.usePatch;jf["contour_symmetric"]=s.contourSymmetric;
                if(fx.model.taught()){
                    // PNG, never JPEG: ringing perturbs AKAZE descriptors.
                    const QFileInfo pj(path);const QString dirName=pj.completeBaseName()+"_fixtures";
                    QDir(pj.absolutePath()).mkpath(dirName);
                    const QString rel=dirName+QString("/window%1.png").arg(int(&w-windows_.constData())+1);
                    if(cv::imwrite(QFile::encodeName(QDir(pj.absolutePath()).filePath(rel)).toStdString(),fx.model.reference)){
                        jf["reference"]=rel;jf["ref_size"]=QJsonArray{fx.model.reference.cols,fx.model.reference.rows};
                    }else fixtureSaveErrors<<w.name;
                }
                QJsonArray info;for(const auto&id:fx.visibleInfo)info.append(id);jf["visible_info"]=info;
                jf["method"]=QString::fromStdString(s.method);
                {QJsonArray plan;for(const auto&m:fx.model.plan)plan.append(QString::fromStdString(m));jf["method_plan"]=plan;}
                jf["method_check"]=QString::fromStdString(fx.model.checkSummary);
                jw["fixture"]=jf;
            }
            QJsonArray detections;for(const auto&d:w.detections){QJsonObject obj;obj["instance_id"]=d.instanceId;obj["name"]=d.name;obj["category"]=d.category;obj["roi_id"]=d.roiId;obj["enabled"]=d.enabled;obj["roi_alignment"]=d.roiAlignment;obj["roi_locked"]=d.roiLocked;
                if(d.mmPerPixel>=0)obj["mm_per_pixel"]=d.mmPerPixel;
            QJsonArray ep;for(double v:d.extraParams)ep.append(v);obj["extra_params"]=ep;
            if(d.name=="Color Patch Count"){
                auto r=d.colorRect;obj["patch_detection_roi"]=QJsonArray{r.x,r.y,r.width,r.height};obj["patch_category"]=d.recognitionCategory;QJsonArray colors,shields;
                for(size_t k=0;k<d.patchMaster.colors.size();++k){const auto& c=d.patchMaster.colors[k];QJsonObject o;o["name"]=QString::fromStdString(c.name);o["valid"]=c.valid;o["hsv"]=QJsonArray{c.hLow,c.hHigh,c.sLow,c.sHigh,c.vLow,c.vHigh};o["hole"]=c.hole;o["area"]=c.area;o["identify"]=c.identify;auto s=k<d.colorSamples.size()?d.colorSamples[k]:cv::Rect();o["roi"]=QJsonArray{s.x,s.y,s.width,s.height};colors.append(o);}
                for(const auto& p:d.patchMaster.shields){QJsonArray points;for(auto q:p)points.append(QJsonArray{q.x,q.y});shields.append(points);}
                obj["patch_colors"]=colors;obj["patch_shields"]=shields;
            }
            if(d.name=="Color Measurement"){
                const auto& a=d.colorRect;obj["color_measurement_roi"]=QJsonArray{a.x,a.y,a.width,a.height};
            }
            if(d.name=="Color Recognition"){
                const auto& a=d.colorRect;obj["recognition_detection_roi"]=QJsonArray{a.x,a.y,a.width,a.height};
                obj["recognition_category"]=d.recognitionCategory;QJsonArray samples;
                for(size_t k=0;k<d.colorSamples.size();++k){
                    const auto& b=d.colorSamples[k];QJsonObject o;
                    o["roi"]=QJsonArray{b.x,b.y,b.width,b.height};o["name"]=d.recognitionNames.value(int(k));
                    if(k<d.recognitionMaster.labels.size()){
                        const auto& m=d.recognitionMaster.labels[k];o["valid"]=m.valid;
                        o["center"]=QJsonArray{double(m.center[0]),double(m.center[1]),double(m.center[2])};
                        o["spread"]=QJsonArray{double(m.spread[0]),double(m.spread[1]),double(m.spread[2])};
                    }
                    samples.append(o);
                }
                obj["recognition_samples"]=samples;
            }
            if(d.name=="Color Contrast"){
                obj["contrast_range_version"]=1;
                obj["contrast_master_score"]=d.contrastMaster.score;
                const auto& a=d.colorRect;const auto b=d.colorSamples.empty()?cv::Rect():d.colorSamples[0];
                obj["contrast_detection_roi"]=QJsonArray{a.x,a.y,a.width,a.height};
                obj["contrast_reference_roi"]=QJsonArray{b.x,b.y,b.width,b.height};
                if(!d.contrastMaster.patch.empty()){
                    std::vector<uchar> encoded;
                    if(cv::imencode(".png",d.contrastMaster.patch,encoded))
                        obj["contrast_master_png"]=QString::fromLatin1(QByteArray(reinterpret_cast<const char*>(encoded.data()),int(encoded.size())).toBase64());
                }
            }
            if(d.name=="Color Count"){
                obj["color_detection_roi"]=QJsonArray{d.colorRect.x,d.colorRect.y,d.colorRect.width,d.colorRect.height};
                obj["color_min_count"]=d.minValue;obj["color_max_count"]=d.maxValue;
                QJsonArray samples,models;
                for(const auto&s:d.colorSamples)samples.append(QJsonArray{s.x,s.y,s.width,s.height});
                for(const auto&m:d.colorMaster.colors){QJsonObject o;o["lower"]=QJsonArray{int(m.lower[0]),int(m.lower[1]),int(m.lower[2])};o["upper"]=QJsonArray{int(m.upper[0]),int(m.upper[1]),int(m.upper[2])};o["valid"]=m.valid;models.append(o);}
                obj["color_samples"]=samples;obj["color_models"]=models;
            }
            if(d.name=="OCR Tool"){
                const auto&o=d.ocrRect;obj["ocr_roi"]=QJsonArray{o.center.x,o.center.y,o.size.width,o.size.height,o.angle};
                obj["text_params"]=QJsonArray::fromStringList(d.textParams);
            }
            if(d.name=="Code Detection"){
                const auto&o=d.codeRect;obj["code_roi"]=QJsonArray{o.center.x,o.center.y,o.size.width,o.size.height,o.angle};
                obj["text_params"]=QJsonArray::fromStringList(d.textParams);
            }
            if(sv_deep_learning::modelOf(d.name,nullptr))obj["text_params"]=QJsonArray::fromStringList(d.textParams);   // model file + class outputs
            if(d.name=="Contour Existence"||d.name=="Scratch Detection"){
                obj["contour_roi"]=QJsonArray{d.contourRect.x,d.contourRect.y,d.contourRect.width,d.contourRect.height};
            }
            if (d.name == "Thread Points") {
                const auto& rect = d.threadRect;
                obj["thread_roi"] = QJsonArray{rect.x, rect.y, rect.width, rect.height};
                obj["thread_limits"] = d.threadLimits;
            }
            if(d.name=="Contour Match"){
                obj["contour_roi"]=QJsonArray{d.contourRect.x,d.contourRect.y,d.contourRect.width,d.contourRect.height};
            }
            if(d.name=="Contour Match"||d.name=="Contour Existence"){
                QJsonArray pts;for(const auto&pt:d.contourMaster.points)pts.append(QJsonArray{pt.x,pt.y});
                obj["contour_master"]=pts;
            }
            if(d.name=="Template Match"){
                const auto&t=d.templateRect;obj["template_roi"]=QJsonArray{t.center.x,t.center.y,t.size.width,t.size.height,t.angle};
                obj["template_min_score"]=d.minValue;obj["template_max_score"]=d.maxValue;
                obj["template_frame_size"]=QJsonArray{d.templateMaster.frameSize.width,d.templateMaster.frameSize.height};
                if(!d.templateMaster.patch.empty()){
                    std::vector<uchar> encoded;
                    if(cv::imencode(".png",d.templateMaster.patch,encoded))
                        obj["template_master_png"]=QString::fromLatin1(QByteArray(reinterpret_cast<const char*>(encoded.data()),int(encoded.size())).toBase64());
                }
            }
            if(d.name=="Gray Area"){
                obj["gray_roi"]=QJsonArray{d.grayRect.x,d.grayRect.y,d.grayRect.width,d.grayRect.height};
                obj["gray_master_area"]=d.grayMasterArea;obj["gray_min_value"]=d.minValue;obj["gray_max_value"]=d.maxValue;
            }
            if(d.name=="Spot Existence"){obj["spot_roi"]=QJsonArray{d.spotRect.x,d.spotRect.y,d.spotRect.width,d.spotRect.height};}
            if(d.name=="Edge Existence"){
                QJsonObject er;er["cx"]=d.edgeCenter.x;er["cy"]=d.edgeCenter.y;
                er["inner"]=d.edgeInner;er["outer"]=d.edgeOuter;obj["edge_ring"]=er;
            }
            QJsonArray visible;for(const auto&id:d.visibleMeasurements)visible.append(id);
            obj["visible_measurements"]=visible;
            QJsonObject li;li["direction"]=d.line.direction;li["polarity"]=d.line.polarity;li["sensitivity"]=d.line.sensitivity;li["line_rate"]=d.line.line_rate;li["scan_count"]=d.line.scan_count;li["max_fit_error"]=d.line.max_fit_error;li["center"]=QJsonArray{d.line.search.center.x,d.line.search.center.y};li["size"]=QJsonArray{d.line.search.size.width,d.line.search.size.height};li["angle"]=d.line.search.angle;obj["line"]=li;
            if(d.name=="Circle Existence"){
                const auto&a=d.circle;QJsonObject c;
                c["cx"]=a.center.x;c["cy"]=a.center.y;c["c1"]=a.c1_rad;c["c2"]=a.c2_rad;
                c["scan_direction"]=a.scan_direction;c["edge_polarity"]=a.edge_polarity;c["edge_type"]=a.edge_type;
                c["sensitivity"]=a.sensitivity;c["circle_rate"]=a.circle_rate;c["scan_count"]=a.scan_count;
                c["outlier_tolerance"]=a.outlier_tolerance;
                obj["circle"]=c;
            }
            detections.append(obj);}jw["detections"]=detections;
            QJsonArray relationships;for(const auto&pair:w.relationships){QJsonObject j;j["id"]=pair.id;j["name"]=pair.name;j["operation"]=pair.operation;j["source_a"]=pair.sourceA;j["source_b"]=pair.sourceB;j["active"]=pair.active;j["a_id"]=pair.aId;j["b_id"]=pair.bId;
                j["rank_a"]=pair.rankA;j["rank_b"]=pair.rankB;QJsonObject lo,hi;for(auto it=pair.minimum.begin();it!=pair.minimum.end();++it)lo[it.key()]=it.value();for(auto it=pair.maximum.begin();it!=pair.maximum.end();++it)hi[it.key()]=it.value();j["minimum"]=lo;j["maximum"]=hi;
                QJsonArray enabled;for(const auto&key:pair.enabled)enabled.append(key);j["enabled"]=enabled;relationships.append(j);}
            jw["relationships"]=relationships;wins.append(jw);}top["windows"]=wins;top["flowchart"]=flow_.save();QFile f(path);if(!f.open(QIODevice::WriteOnly)||f.write(QJsonDocument(top).toJson(QJsonDocument::Indented))<0){QMessageBox::warning(this,"Save","Could not save project.");return;}if(!fixtureSaveErrors.isEmpty())QMessageBox::warning(this,"Save","Could not write the fixture reference image for: "+fixtureSaveErrors.join(", ")+". Those fixtures must be re-taught after loading.");QMessageBox::information(this,"Saved","Inspection configuration and flowchart saved.");}
};
int main(int argc,char**argv){
#ifdef VIW_HAVE_DL
    // Started by DnnGuard.h to test whether OpenCV dnn can open a model, in a
    // clean process: no window, no Qt; read the model from stdin and exit.
    if(argc>1&&std::strcmp(argv[1],dl_dnn_guard::kCheckArg)==0)return dl_dnn_guard::checkerMain();
#endif
    QApplication app(argc,argv);initUiScale();Wizard w;
    // Open centred on the screen, or maximized when the layout does not fit it.
    const QScreen*scr=QGuiApplication::primaryScreen();
    if(scr){const QRect a=scr->availableGeometry();const QSize min=w.minimumSizeHint();
        if(w.width()>a.width()*0.95||w.height()>a.height()*0.95||min.width()>a.width()||min.height()>a.height()){w.showMaximized();return app.exec();}
        w.move(a.center()-QPoint(w.width()/2,w.height()/2));}
    w.show();return app.exec();
}
