#include "relationship_registry.h"
#include "contour_relationships.h"
#include "line_line_angle.h"
#include "line_line_min_distance.h"
#include "line_line_max_endpoint_distance.h"
#include "line_line_parallelism.h"
#include "line_line_perpendicularity.h"
#include "line_line_intersection.h"
#include "line_line_signed_offset.h"
#include "line_line_midpoint_distance.h"
#include "line_circle_center_distance.h"
#include "line_circle_min_distance.h"
#include "line_circle_intersections.h"
#include "line_circle_tangency_error.h"
#include "line_circle_midpoint_distance.h"
#include "circle_circle_center_distance.h"
#include "circle_circle_min_distance.h"
#include "circle_circle_signed_clearance.h"
#include "circle_circle_center_offset_x.h"
#include "circle_circle_center_offset_y.h"
#include "circle_circle_diameter_difference.h"
#include "circle_circle_radius_difference.h"
#include "circle_circle_concentricity_2d.h"
#include "circle_circle_annular_thickness.h"
#include "circle_circle_internal_clearance.h"
#include "circle_circle_overlap_depth.h"
#include "circle_circle_area_difference.h"
#include "circle_circle_radius_ratio.h"

namespace vision_rel { const std::vector<Entry>& catalog(){static const std::vector<Entry> entries={
 {"contour_circle_min_gap","Minimum boundary gap","px","contour_circle",[](const Geometry&a,const Geometry&b){return contour_rel::circleMetric(a,b,0);}},
 {"contour_circle_max_radial","Maximum signed radial gap","px","contour_circle",[](const Geometry&a,const Geometry&b){return contour_rel::circleMetric(a,b,1);}},
 {"contour_circle_mean_radial","Mean signed radial gap","px","contour_circle",[](const Geometry&a,const Geometry&b){return contour_rel::circleMetric(a,b,2);}},
 {"contour_circle_variation","Radial gap variation","px","contour_circle",[](const Geometry&a,const Geometry&b){return contour_rel::circleMetric(a,b,3);}},
 {"contour_circle_std","Radial gap standard deviation","px","contour_circle",[](const Geometry&a,const Geometry&b){return contour_rel::circleMetric(a,b,4);}},
 {"contour_circle_center","Centroid-center distance","px","contour_circle",[](const Geometry&a,const Geometry&b){return contour_rel::center(a,b,0);}},
 {"contour_circle_dx","Center offset X (B-A)","px","contour_circle",[](const Geometry&a,const Geometry&b){return contour_rel::center(a,b,1);}},
 {"contour_circle_dy","Center offset Y (B-A)","px","contour_circle",[](const Geometry&a,const Geometry&b){return contour_rel::center(a,b,2);}},
 {"contour_circle_intersections","Boundary intersections","count","contour_circle",[](const Geometry&a,const Geometry&b){return contour_rel::circleMetric(a,b,5);}},
 {"contour_circle_contains","Contour contains circle","bool","contour_circle",[](const Geometry&a,const Geometry&b){return contour_rel::circleMetric(a,b,6);}},
 {"contour_circle_overlap","Enclosed overlap area (approx.)","px2","contour_circle",[](const Geometry&a,const Geometry&b){return contour_rel::overlap(a,b,false);}},
 {"contour_circle_min_signed","Minimum signed radial gap","px","contour_circle",[](const Geometry&a,const Geometry&b){return contour_rel::circleMetric(a,b,7);}},
 {"contour_circle_max_dev","Maximum absolute radial deviation","px","contour_circle",[](const Geometry&a,const Geometry&b){return contour_rel::circleMetric(a,b,8);}},
 {"contour_line_min","Minimum distance to infinite line","px","contour_line",[](const Geometry&a,const Geometry&b){return contour_rel::lineMetric(a,b,0);}},
 {"contour_line_max","Maximum distance to infinite line","px","contour_line",[](const Geometry&a,const Geometry&b){return contour_rel::lineMetric(a,b,1);}},
 {"contour_line_mean","Mean absolute perpendicular distance","px","contour_line",[](const Geometry&a,const Geometry&b){return contour_rel::lineMetric(a,b,2);}},
 {"contour_line_signed","Mean signed perpendicular distance","px","contour_line",[](const Geometry&a,const Geometry&b){return contour_rel::lineMetric(a,b,3);}},
 {"contour_line_intersections","Segment-contour intersections","count","contour_line",[](const Geometry&a,const Geometry&b){return contour_rel::lineMetric(a,b,4);}},
 {"contour_line_width","Projected width parallel to line","px","contour_line",[](const Geometry&a,const Geometry&b){return contour_rel::lineMetric(a,b,5);}},
 {"contour_line_height","Projected height normal to line","px","contour_line",[](const Geometry&a,const Geometry&b){return contour_rel::lineMetric(a,b,6);}},
 {"contour_line_center","Centroid to infinite line","px","contour_line",[](const Geometry&a,const Geometry&b){return contour_rel::lineMetric(a,b,7);}},
 {"contour_contour_min","Minimum boundary gap / wall thickness","px","contour_contour",[](const Geometry&a,const Geometry&b){return contour_rel::pairMetric(a,b,0);}},
 {"contour_contour_max","Maximum nearest distance A to B (sampled)","px","contour_contour",[](const Geometry&a,const Geometry&b){return contour_rel::pairMetric(a,b,1);}},
 {"contour_contour_mean","Mean nearest distance A to B (sampled)","px","contour_contour",[](const Geometry&a,const Geometry&b){return contour_rel::pairMetric(a,b,2);}},
 {"contour_contour_hausdorff","Hausdorff distance (sampled)","px","contour_contour",[](const Geometry&a,const Geometry&b){return contour_rel::pairMetric(a,b,3);}},
 {"contour_contour_center","Centroid distance","px","contour_contour",[](const Geometry&a,const Geometry&b){return contour_rel::pairMetric(a,b,4);}},
 {"contour_contour_area_diff","Area difference","px2","contour_contour",[](const Geometry&a,const Geometry&b){return contour_rel::pairMetric(a,b,5);}},
 {"contour_contour_perim_diff","Perimeter difference","px","contour_contour",[](const Geometry&a,const Geometry&b){return contour_rel::pairMetric(a,b,6);}},
 {"contour_contour_area_ratio","Area ratio A/B","ratio","contour_contour",[](const Geometry&a,const Geometry&b){return contour_rel::pairMetric(a,b,7);}},
 {"contour_contour_overlap","Enclosed overlap IoU (approx.)","%","contour_contour",[](const Geometry&a,const Geometry&b){return contour_rel::overlap(a,b,true);}},
 {"contour_contour_intersections","Boundary intersection points","count","contour_contour",[](const Geometry&a,const Geometry&b){return contour_rel::pairMetric(a,b,9);}},
 {"contour_contour_contains","A strictly contains B","bool","contour_contour",[](const Geometry&a,const Geometry&b){return contour_rel::pairMetric(a,b,10);}},
 {"contour_contour_shape","Hu shape distance (0 = identical)","score","contour_contour",[](const Geometry&a,const Geometry&b){return contour_rel::pairMetric(a,b,11);}},
 {"line_line_angle","Angle between lines (acute)","deg","line_line",&line_line_angle},
 {"line_line_min_distance","Minimum segment distance","px","line_line",&line_line_min_distance},
 {"line_line_max_endpoint_distance","Max endpoint distance","px","line_line",&line_line_max_endpoint_distance},
 {"line_line_parallelism","Parallelism angular error","deg","line_line",&line_line_parallelism},
 {"line_line_perpendicularity","Perpendicularity error","deg","line_line",&line_line_perpendicularity},
 {"line_line_intersection","Segments intersect","bool","line_line",&line_line_intersection},
 {"line_line_signed_offset","Signed line offset","px","line_line",&line_line_signed_offset},
 {"line_line_midpoint_distance","Midpoint distance","px","line_line",&line_line_midpoint_distance},
 {"line_circle_center_distance","Center to infinite line","px","line_circle",&line_circle_center_distance},
 {"line_circle_min_distance","Minimum boundary distance","px","line_circle",&line_circle_min_distance},
 {"line_circle_intersections","Segment-circle intersections","count","line_circle",&line_circle_intersections},
 {"line_circle_tangency_error","Tangency error (signed)","px","line_circle",&line_circle_tangency_error},
 {"line_circle_midpoint_distance","Circle center to segment midpoint","px","line_circle",&line_circle_midpoint_distance},
 {"circle_circle_center_distance","Center-to-center distance","px","circle_circle",&circle_circle_center_distance},
 {"circle_circle_min_distance","Minimum boundary distance","px","circle_circle",&circle_circle_min_distance},
 {"circle_circle_signed_clearance","Signed external clearance","px","circle_circle",&circle_circle_signed_clearance},
 {"circle_circle_center_offset_x","Center offset X","px","circle_circle",&circle_circle_center_offset_x},
 {"circle_circle_center_offset_y","Center offset Y","px","circle_circle",&circle_circle_center_offset_y},
 {"circle_circle_diameter_difference","Diameter difference (absolute)","px","circle_circle",&circle_circle_diameter_difference},
 {"circle_circle_radius_difference","Radius difference (signed)","px","circle_circle",&circle_circle_radius_difference},
 {"circle_circle_concentricity_2d","Center offset magnitude (2D)","px","circle_circle",&circle_circle_concentricity_2d},
 {"circle_circle_annular_thickness","Nominal ring thickness","px","circle_circle",&circle_circle_annular_thickness},
 {"circle_circle_internal_clearance","Nested boundary clearance","px","circle_circle",&circle_circle_internal_clearance},
 {"circle_circle_overlap_depth","External overlap depth","px","circle_circle",&circle_circle_overlap_depth},
 {"circle_circle_area_difference","Circle area difference","px2","circle_circle",&circle_circle_area_difference},
 {"circle_circle_radius_ratio","Radius ratio A/B","ratio","circle_circle",&circle_circle_radius_ratio}
};return entries;} }
