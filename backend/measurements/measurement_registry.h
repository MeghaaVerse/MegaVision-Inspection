#pragma once
#include "measurement_common.h"
#include <string>
#include <vector>
namespace vision_measure {
struct Entry {std::string id,label;double value;};
std::vector<Entry> lineMeasurements(const LineGeometry&);
std::vector<Entry> circleMeasurements(const CircleGeometry&);
}
