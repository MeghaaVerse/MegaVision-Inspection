#pragma once
#include <QtWidgets>
#include <QJsonArray>
#include <QJsonObject>
#include <functional>
struct FlowNode {
    int id=0, window=-1, threshold=2, feature=0, featureB=0;
    QString type, name, logic="AND", relation, operation="Add";
    double constant=0;
    double low=0, high=1e9;
    QPointF pos;
};
struct FlowEdge {int from=0,to=0; QString port="Always";};
struct FlowGraph {
    QVector<FlowNode> nodes; QVector<FlowEdge> edges; int next=1;
    FlowNode* node(int id){for(auto& n:nodes)if(n.id==id)return &n;return nullptr;}
    const FlowNode* node(int id)const{for(const auto& n:nodes)if(n.id==id)return &n;return nullptr;}
    int add(QString type,QString name,int w=-1){FlowNode n;n.id=next++;n.type=type;n.name=name;n.window=w;n.pos=QPointF(40+(nodes.size()%3)*220,40+(nodes.size()/3)*110);nodes<<n;return n.id;}
    bool order(QVector<int>& out)const{
        out.clear();QHash<int,int> degree;for(const auto&n:nodes){if(n.id<=0||degree.contains(n.id))return false;degree[n.id]=0;}
        for(const auto&e:edges){if(!degree.contains(e.from)||!degree.contains(e.to))return false;++degree[e.to];}
        for(const auto&n:nodes)if(degree[n.id]==0)out<<n.id;
        for(int i=0;i<out.size();++i)for(const auto&e:edges)if(e.from==out[i]&&--degree[e.to]==0)out<<e.to;
        return out.size()==nodes.size();
    }
    bool connectNodes(int a,int b,QString port){if(!node(a)||!node(b)||a==b||node(a)->type=="Result"||node(b)->type=="Start")return false;for(const auto&e:edges)if(e.from==a&&e.to==b&&(e.port==port||e.port=="Always"||port=="Always"))return false;edges<<FlowEdge{a,b,port};QVector<int> o;if(!order(o)){edges.removeLast();return false;}return true;}
    void reset(int count){nodes.clear();edges.clear();next=1;int s=add("Start","Start");for(int i=0;i<count;++i){int b=add("Inspection",QString("Block %1").arg(i+1),i);connectNodes(s,b,"Always");}int r=add("Result","Final Result");node(s)->pos=QPointF(40+110*(count-1),20);node(r)->pos=QPointF(40+110*(count-1),260);for(auto&n:nodes)if(n.type=="Inspection")n.pos=QPointF(40+220*n.window,135);for(const auto&n:nodes)if(n.type=="Inspection")connectNodes(n.id,r,"Always");}
    QJsonObject save()const{QJsonArray ns,es;for(const auto&n:nodes)ns.append(QJsonObject{{"id",n.id},{"window",n.window},{"type",n.type},{"name",n.name},{"logic",n.logic},{"threshold",n.threshold},{"feature",n.feature},{"feature_b",n.featureB},{"relation",n.relation},{"operation",n.operation},{"constant",n.constant},{"low",n.low},{"high",n.high},{"x",n.pos.x()},{"y",n.pos.y()}});for(const auto&e:edges)es.append(QJsonObject{{"from",e.from},{"to",e.to},{"port",e.port}});return {{"nodes",ns},{"edges",es}};}
    void load(QJsonObject j,int count){if(j.isEmpty()){reset(count);return;}nodes.clear();edges.clear();next=1;for(auto v:j["nodes"].toArray()){auto x=v.toObject();FlowNode n;n.id=x["id"].toInt();n.window=x["window"].toInt(-1);n.type=x["type"].toString();n.name=x["name"].toString();n.logic=x["logic"].toString("AND");n.threshold=x["threshold"].toInt(2);n.feature=x["feature"].toInt();n.featureB=x["feature_b"].toInt();n.relation=x["relation"].toString();n.operation=x["operation"].toString("Add");n.constant=x["constant"].toDouble();n.low=x["low"].toDouble();n.high=x["high"].toDouble(1e9);n.pos={x["x"].toDouble(),x["y"].toDouble()};nodes<<n;next=qMax(next,n.id+1);}for(auto v:j["edges"].toArray()){auto x=v.toObject();edges<<FlowEdge{x["from"].toInt(),x["to"].toInt(),x["port"].toString()};}}
    QString validate(int count)const{QVector<int> o;if(!order(o))return "Cycle or invalid node ID";int starts=0,results=0;QSet<int> reachable,used;for(int id:o){auto n=node(id);if(n->type=="Start"){++starts;reachable.insert(id);}for(const auto&e:edges)if(e.to==id&&reachable.contains(e.from))reachable.insert(id);if(!reachable.contains(id))return "Disconnected block: "+n->name;if(n->type=="Result")++results;if(n->type=="Inspection"){if(n->window<0||n->window>=count||used.contains(n->window))return "Invalid or duplicate inspection block";used.insert(n->window);}if(!QStringList{"Start","Inspection","Switch","Parallel","Logic","Result","Relationship","Comparison","Calculation","Data Transfer","Sequential"}.contains(n->type))return "Unknown block type";int in=0,out=0;for(const auto&e:edges){if(e.to==id)++in;if(e.from==id)++out;if(e.from==id&&(e.port!="Always"&&e.port!="OK"&&e.port!="NG"))return "Invalid connection port";if(e.from==id&&n->type!="Switch"&&e.port!="Always")return "Conditional ports require a Switch";}if(n->type=="Start"&&in)return "Start cannot have inputs";if(n->type=="Result"&&out)return "Result cannot have outputs";if(n->type!="Result"&&!out)return "Dead end: "+n->name;if((n->type=="Switch"||n->type=="Comparison")&&in!=1&&n->feature==0)return "Switch needs one input or a feature ID";if(n->logic=="N of M"&&n->threshold>in&&(n->type=="Logic"||n->type=="Result"))return "Required passes exceeds incoming connections";if(n->logic=="NOT"&&in!=1&&(n->type=="Logic"||n->type=="Result"))return "NOT requires one input";}if(starts!=1||results!=1)return "Exactly one Start and Result required";if(used.size()!=count)return "Missing inspection block";return {};}
};
class FlowItem:public QGraphicsRectItem{
public: int id;std::function<void(QPointF)> moved;std::function<void()> opened;FlowItem(int i):QGraphicsRectItem(0,0,180,62),id(i){setFlags(ItemIsMovable|ItemIsSelectable|ItemSendsGeometryChanges);setAcceptHoverEvents(true);setZValue(1);}
protected:
    void hoverEnterEvent(QGraphicsSceneHoverEvent* e) override {
        normalPen_=pen();
        QPen hoverPen=normalPen_;
        hoverPen.setColor(QColor("#0868dc"));
        hoverPen.setWidthF(3);
        setPen(hoverPen);
        QGraphicsRectItem::hoverEnterEvent(e);
    }
    void hoverLeaveEvent(QGraphicsSceneHoverEvent* e) override {
        setPen(normalPen_);
        QGraphicsRectItem::hoverLeaveEvent(e);
    }
    void mouseDoubleClickEvent(QGraphicsSceneMouseEvent* e) override {e->accept();if(opened)opened();}
    QVariant itemChange(GraphicsItemChange c,const QVariant&v)override{if(c==ItemPositionHasChanged&&moved)moved(v.toPointF());return QGraphicsRectItem::itemChange(c,v);}
private:
    QPen normalPen_;
};

class FlowConnectionItem : public QGraphicsPathItem {
public:
    const int row;

    FlowConnectionItem(int edgeRow,const QPainterPath& curve,const QPolygonF& arrow)
        : QGraphicsPathItem(curve),row(edgeRow),arrow_(arrow) {
        setPen(QPen(Qt::black,18,Qt::SolidLine,Qt::RoundCap,Qt::RoundJoin));
        setFlag(ItemIsSelectable);
        setAcceptHoverEvents(true);
        setCursor(Qt::PointingHandCursor);
    }

    QRectF boundingRect() const override {
        return QGraphicsPathItem::boundingRect().united(arrow_.boundingRect());
    }

    QPainterPath shape() const override {
        QPainterPath hit=QGraphicsPathItem::shape();
        QPainterPath head;
        head.addPolygon(arrow_);
        head.closeSubpath();
        return hit.united(head);
    }

    void paint(QPainter* painter,const QStyleOptionGraphicsItem*,QWidget*) override {
        const QColor color(isSelected()?"#005bbb":hovered_?"#1484d6":"#71849b");
        painter->setPen(QPen(color,isSelected()?4: hovered_?3:2));
        painter->setBrush(Qt::NoBrush);
        painter->drawPath(path());
        painter->setPen(Qt::NoPen);
        painter->setBrush(color);
        painter->drawPolygon(arrow_);
    }

protected:
    void hoverEnterEvent(QGraphicsSceneHoverEvent* event) override {
        hovered_=true;update();
        QGraphicsPathItem::hoverEnterEvent(event);
    }
    void hoverLeaveEvent(QGraphicsSceneHoverEvent* event) override {
        hovered_=false;update();
        QGraphicsPathItem::hoverLeaveEvent(event);
    }

private:
    QPolygonF arrow_;
    bool hovered_=false;
};

// Ports are explicit: input top, output bottom. Switch has two output ports.
class FlowCanvas: public QGraphicsView {
public:
    std::function<bool(int)> isSwitch;
    std::function<void(int,int,QString)> linked;
    std::function<void(QString,QPointF)> added;
    FlowCanvas(QGraphicsScene* s):QGraphicsView(s){setAcceptDrops(true);}
protected:
    FlowItem* blockAt(QPointF p){for(auto* item:scene()->items(p)){while(item&&!dynamic_cast<FlowItem*>(item))item=item->parentItem();if(item)return static_cast<FlowItem*>(item);}return nullptr;}
    void mousePressEvent(QMouseEvent* e) override {auto p=mapToScene(e->pos());auto* n=blockAt(p);if(e->button()==Qt::LeftButton&&n&&n->mapFromScene(p).y()>=49){source=n->id;bool sw=isSwitch&&isSwitch(source);port=sw?(n->mapFromScene(p).x()<90?"OK":"NG"):"Always";origin=n->mapToScene(QPointF(sw?(port=="OK"?45:135):90,62));e->accept();return;}QGraphicsView::mousePressEvent(e);}
    void mouseMoveEvent(QMouseEvent* e) override {if(source){if(!preview){preview=scene()->addLine(QLineF(origin,mapToScene(e->pos())),QPen(QColor("#2675c9"),2,Qt::DashLine));preview->setZValue(5);}else preview->setLine(QLineF(origin,mapToScene(e->pos())));e->accept();return;}QGraphicsView::mouseMoveEvent(e);}
    void mouseReleaseEvent(QMouseEvent* e) override {if(source){int a=source;source=0;if(preview){delete preview;preview=nullptr;}auto* n=blockAt(mapToScene(e->pos()));if(n&&n->id!=a&&linked)linked(a,n->id,port);e->accept();return;}QGraphicsView::mouseReleaseEvent(e);}
    void wheelEvent(QWheelEvent* e) override {if(e->modifiers()&Qt::ControlModifier){double f=e->angleDelta().y()>0?1.15:1/1.15;if(transform().m11()*f>.25&&transform().m11()*f<4)scale(f,f);e->accept();}else QGraphicsView::wheelEvent(e);}
    void dragEnterEvent(QDragEnterEvent* e) override {if(e->mimeData()->hasFormat("application/x-inspection-block"))e->acceptProposedAction();else QGraphicsView::dragEnterEvent(e);}
    void dragMoveEvent(QDragMoveEvent* e) override {if(e->mimeData()->hasFormat("application/x-inspection-block"))e->acceptProposedAction();else QGraphicsView::dragMoveEvent(e);}
    void dropEvent(QDropEvent* e) override {if(e->mimeData()->hasFormat("application/x-inspection-block")){if(added)added(QString::fromUtf8(e->mimeData()->data("application/x-inspection-block")),mapToScene(e->pos()));e->acceptProposedAction();}else QGraphicsView::dropEvent(e);}
private:int source=0;QString port;QPointF origin;QGraphicsLineItem* preview=nullptr;
};
class FlowTool:public QPushButton {
    QString type;QPoint origin;
public:FlowTool(QString t):QPushButton("+ "+t),type(t){}
protected:void mousePressEvent(QMouseEvent* e)override{origin=e->pos();QPushButton::mousePressEvent(e);}
    void mouseMoveEvent(QMouseEvent* e)override{if((e->buttons()&Qt::LeftButton)&&(e->pos()-origin).manhattanLength()>=QApplication::startDragDistance()){auto* d=new QDrag(this);auto* m=new QMimeData;m->setData("application/x-inspection-block",type.toUtf8());d->setMimeData(m);setDown(false);d->exec(Qt::CopyAction);d->deleteLater();return;}QPushButton::mouseMoveEvent(e);}
};
