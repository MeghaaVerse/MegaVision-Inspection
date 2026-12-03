#include "measurement_registry.h"
#include "line_length.h"
#include "line_angle.h"
#include "line_straightness.h"
#include "line_undulation.h"
#include "line_max_deviation.h"
#include "line_average_deviation.h"
#include "line_rms_deviation.h"
#include "line_roughness.h"
#include "line_start_x.h"
#include "line_start_y.h"
#include "line_end_x.h"
#include "line_end_y.h"
#include "line_rate.h"
#include "circle_radius.h"
#include "circle_diameter.h"
#include "circle_center_x.h"
#include "circle_center_y.h"
#include "circle_min_diameter.h"
#include "circle_max_diameter.h"
#include "circle_ovality.h"
#include "circle_roundness.h"
#include "circle_radial_rms.h"
#include "circle_max_deviation.h"
#include "circle_waviness.h"
#include "circle_roughness.h"
#include "circle_rate.h"
std::vector<vision_measure::Entry> vision_measure::lineMeasurements(const LineGeometry& g){return {
    {"line_length","Line Length (px)",line_length(g)},
    {"line_angle","Line Angle (deg)",line_angle(g)},
    {"line_straightness","Straightness (px)",line_straightness(g)},
    {"line_undulation","Undulation (px)",line_undulation(g)},
    {"line_max_deviation","Max Deviation (px)",line_max_deviation(g)},
    {"line_average_deviation","Average Deviation (px)",line_average_deviation(g)},
    {"line_rms_deviation","RMS Deviation (px)",line_rms_deviation(g)},
    {"line_roughness","Edge Roughness (px)",line_roughness(g)},
    {"line_start_x","Start X (px)",line_start_x(g)},
    {"line_start_y","Start Y (px)",line_start_y(g)},
    {"line_end_x","End X (px)",line_end_x(g)},
    {"line_end_y","End Y (px)",line_end_y(g)},
    {"line_rate","Line Rate (%)",line_rate(g)},
};}
std::vector<vision_measure::Entry> vision_measure::circleMeasurements(const CircleGeometry& g){return {
    {"circle_radius","Radius (px)",circle_radius(g)},
    {"circle_diameter","Diameter (px)",circle_diameter(g)},
    {"circle_center_x","Center X (px)",circle_center_x(g)},
    {"circle_center_y","Center Y (px)",circle_center_y(g)},
    {"circle_min_diameter","Min Diameter (px)",circle_min_diameter(g)},
    {"circle_max_diameter","Max Diameter (px)",circle_max_diameter(g)},
    {"circle_ovality","Ovality (px)",circle_ovality(g)},
    {"circle_roundness","Radial Roundness P-V (px)",circle_roundness(g)},
    {"circle_radial_rms","Radial Fit RMS (px)",circle_radial_rms(g)},
    {"circle_max_deviation","Max Radial Deviation (px)",circle_max_deviation(g)},
    {"circle_waviness","Circular Waviness (px)",circle_waviness(g)},
    {"circle_roughness","Circular Edge Roughness (px)",circle_roughness(g)},
    {"circle_rate","Circle Rate (%)",circle_rate(g)},
};}
