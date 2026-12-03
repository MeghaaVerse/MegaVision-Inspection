#pragma once
#include <QtCore>
#include <vector>
namespace vizcat {
struct Param {QString label; double initial,lo,hi; QStringList choices; QVector<double> values;};
inline QVector<Param> params(const QString&name) {
if(name=="Thread Points")return {
// Preserve parameter indices for saved Thread Points recipes.
{"",0,0,0,{},{}},
{"account_for_tilt",0,0,0,{"Off","On"},{0,1}},
{"corner_strength",2,0,1000,{},{}},
{"corner_strength_first",1,0,1000,{},{}},
{"angle_inteval",0.5,0,100,{},{}},
};

if(name=="Color Patch Count")return {
{"Global hole fill area (px)",0,0,100000,{},{}},
{"Global patch area (px)",200,0,100000,{},{}},
{"Global identify number (0 = off)",0,0,1000,{},{}},
{"Use global blob settings",1,0,0,{"No","Yes"},{0,1}},
{"Colour select revert",0,0,0,{"No","Yes"},{0,1}},
{"Judge basis",0,0,0,{"Amount Judge","Category Judge"},{0,1}},
{"Minimum total count",0,0,100000,{},{}},
{"Maximum total count",999,0,100000,{},{}},
};
if(name=="Color Measurement")return {
{"Overlay line thickness",3,1,10,{},{}},
{"Colour space",1,0,0,{"RGB","HSV","HSI"},{0,1,2}},
{"Statistic",0,0,0,{"Mean","Standard Deviation","Minimum","Maximum"},{0,1,2,3}},
{"Channel",0,0,0,{"Channel 1 (R / H)","Channel 2 (G / S)","Channel 3 (B / V / I)"},{0,1,2}},
{"Judge type",0,0,0,{"Inside Range","Outside Range"},{0,1}},
{"Minimum value",0,0,360,{},{}},
{"Maximum value",255,0,360,{},{}},
};
if(name=="Color Recognition")return {
{"Minimum score (%)",50,0,100,{},{}},
{"Overlay line thickness",3,1,10,{},{}},
{"Sensitivity",2,0,0,{"Low","Medium","High"},{0,1,2}},
{"Judge type",0,0,0,{"Any Label","Category Judge"},{0,1}},
};
if(name=="Color Contrast")return {
{"Minimum score (%)",80,0,100,{},{}},
{"Maximum score (%)",100,0,100,{},{}},
{"Feature type",1,0,0,{"Histogram","Chromatogram"},{0,1}},
{"Brightness",1,0,0,{"Disable","Enable"},{0,1}},
};
if(name=="Color Count")return {
{"Minimum blob area (px)",500,1,100000,{},{}},
{"Sensitivity",1,0,0,{"Low","Medium","High"},{0,1,2}},
{"Colour to count",0,0,0,{"Color1","Color2","Color3","Color4","Color5","Color6","Color7","Color8","Color9","Color10","Color11","Color12","Color13","Color14","Color15","Color16"},{0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15}},
{"Colour mask cleanup",3,0,0,{"None","Open","Close","Open + Close"},{0,1,2,3}},
};
if(name=="Scratch Detection")return {
{"Inspection shape",1,0,0,{"Rectangle","Fitted circle","Fitted annulus","Part contour (with holes)"},{0,1,2,3}},
{"Part polarity",0,0,0,{"Auto (ROI border)","Bright part","Dark part"},{0,1,2}},
{"Contour threshold (0 = auto)",0,0,255,{},{}},
{"Boundary exclusion (px)",5,0,500,{},{}},
{"Circle scan outlier tolerance (px)",25,0.5,500,{},{}},
{"Defect input",0,0,0,{"Dark scratch","Bright scratch","Both","White blobs (preprocessed binary)"},{0,1,2,3}},
{"Minimum contrast",15,0,255,{},{}},
{"Enhancement radius (px)",7,1,100,{},{}},
{"Gap repair radius (px)",0,0,20,{},{}},
{"Minimum defect area (px²)",5,1,1000000000,{},{}},
{"Maximum blob area (px²)",1000000000,1,1000000000,{},{}},
{"Minimum defect span (px)",10,1,100000,{},{}},
{"Minimum elongation (1 = any)",2,1,1000,{},{}},
{"Maximum allowed defect count",0,0,100000,{},{}},
{"Maximum allowed total area (px²)",1000000000,0,1000000000,{},{}},
{"Maximum defect box width (px)",100000,1,100000,{},{}},
{"Preview",0,0,0,{"Overlay","Filtered binary mask","Circle fit diagnostics"},{0,1,2}},
{"Circle scan image",0,0,0,{"Preprocessed","Original"},{0,1}},
{"Circle scan direction",1,0,0,{"Inner to outer","Outer to inner"},{0,1}},
{"Circle edge sensitivity",40,1,255,{},{}},
{"Minimum circle scan rate (%)",35,1,100,{},{}},
{"OD search min (% of ROI half-size)",50,1,200,{},{}},
{"OD search max (% of ROI half-size)",110,1,200,{},{}},
{"ID search min (% of fitted OD radius)",5,1,99,{},{}},
{"ID search max (% of fitted OD radius)",75,1,99,{},{}},
{"Defect detection mode",0,0,0,{"Scratch","Cut / missing material","Extra material","Cut + extra material","All defects"},{0,1,2,3,4}},
{"Shape boundary tolerance (px)",3,0,500,{},{}},
{"Maximum allowed boundary deviation (px)",1000000000,0,1000000000,{},{}},
{"Minimum OD defect area (px²)",20,1,1000000000,{},{}},
{"Minimum ID defect area (px²)",20,1,1000000000,{},{}},
};
// Keep unused parameter slots so saved projects retain their parameter indices.
if(name=="Contour Existence")return {
{"Input method",1,0,0,{"Binary mask (preprocessed)","Otsu auto threshold","Fixed threshold","Adaptive threshold","Canny edges"},{0,1,2,3,4}},
{"Foreground polarity",0,0,0,{"Auto (ROI border)","Bright part","Dark part"},{0,1,2}},
{"Fixed threshold",128,0,255,{},{}},
{"",0,0,0,{},{}},
{"Adaptive window radius (px)",7,1,50,{},{}},
{"Adaptive constant C",5,-50,50,{},{}},
{"Canny low threshold",50,0,255,{},{}},
{"Canny high threshold",150,0,255,{},{}},
{"",0,0,0,{},{}},
{"",0,0,0,{},{}},
{"Contour type",0,0,0,{"All boundaries","Outermost only","Inner holes only","All solid boundaries"},{0,1,2,3}},
{"Minimum area (px²)",20,0,1000000000,{},{}},
{"",0,0,0,{},{}},
{"",0,0,0,{},{}},
{"",0,0,0,{},{}},
{"Ignore ROI border contours",1,0,0,{"No","Yes"},{0,1}},
{"",0,0,0,{},{}},
{"Area rank (0 = all in Draw mode)",1,0,10000,{},{}},
{"",0,0,0,{},{}},
{"",0,0,0,{},{}},
{"Overlay thickness",2,1,10,{},{}},
{"Show contour numbers",0,0,0,{"No","Yes"},{0,1}},
{"Inspection mode",0,0,0,{"Draw contour","Shape match"},{0,1}},
{"Minimum shape score (1–100)",85,1,100,{},{}},
{"",0,0,0,{},{}},
{"",0,0,0,{},{}},
{"",0,0,0,{},{}},
{"",0,0,0,{},{}},
{"Include nested contours",0,0,0,{"No","Yes"},{0,1}},
{"Maximum shape score (1–100)",100,1,100,{},{}},
};
if(name=="Contour Match")return {
{"Minimum shape score (%)",85,0,100,{},{}},
{"Contour to teach",1,0,0,{"Largest","Second largest","Third largest"},{1,2,3}},
{"Maximum RMS deviation (px)",2,0,100,{},{}},
{"Maximum local deviation (px)",4,0,100,{},{}},
{"Maximum area change (%)",12,0,100,{},{}},
{"Maximum center shift (px)",20,0,10000,{},{}},
};
if(name=="Template Match")return {
{"Alignment tolerance (px)",12,0,64,{},{}},
};
if(name=="Gray Area")return {
{"Similarity threshold (%)",95,0,100,{},{}},
{"Smallest blob to consider (px)",0,0,99999999,{},{}},
{"Largest blob to consider (px)",99999999,0,99999999,{},{}},
{"Result precision",0,0,0,{"0.1 percent","1 percent"},{0,1}},
{"Blob selection",1,0,0,{"Largest","Second largest","Third largest","Fourth largest","Fifth largest"},{1,2,3,4,5}},
{"Decision mode",0,0,0,{"Similarity","Area range"},{0,1}},
};
if(name=="Spot Existence")return {
{"Min Area",200,0,900000,{},{}},
{"Max Area",90000,0,900000,{},{}},
{"Spot count",10,0,1000,{},{}},
{"Exist OK",1,0,0,{"No","Yes"},{0.0,1.0}},
};
if(name=="Edge Existence")return {
{"Max Quantity",10.0,1.0,100.0,{},{}},
{"OK Edge Count",6.0,1.0,100.0,{},{}},
{"Min Edge Length (px)",35.0,1.0,1000.0,{},{}},
{"Scan Direction",0.0,0,0,{"Outer to Inner","Inner to Outer"},{0.0,1.0}},
{"Edge Polarity",0.0,0,0,{"Black to White","White to Black"},{0.0,1.0}},
{"Edge Mode",0.0,0,0,{"Auto","Outer Polygon","Parallel Lines"},{0.0,1.0,2.0}},
};
return {};
}
inline bool supported(const QString&n){return !params(n).isEmpty();}
}
