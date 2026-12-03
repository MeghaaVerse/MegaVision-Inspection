# Edge Existence integration (stepwise feature rollout)

The Detection catalog is intentionally restricted to **Line Existence**, **Circle Existence**, and **Edge Existence**. Other algorithm catalog entries were removed because they lack enabled backends in this project.

**Edge Existence** uses `backend/additional_algorithms/edge_count.h/.cpp` (separate implementation). The existing ROI selector provides a movable/resizable rectangular ROI; the detector operates on the selected ROI. It supports Auto, Outer Polygon and Parallel Lines. A detection passes when its detected edge count equals the configured OK Edge Count (and count is within Max Quantity). All eight parameters from the uploaded `sv_vizbot_edge_count.h` are retained in the UI.

The Relationships and Run Mode pages remain in the wizard. Relationships are optional. Run Mode processes the imported image folder. Other algorithm adapters are excluded from the build.

**Important:** This is an OpenCV standalone adaptation of the OSM edge counter, not a byte-for-byte port of OSM-specific calling interfaces. The initial source reports line/edge counts; operator should calibrate thresholds, modes and ROI for actual parts.

Open `CMakeLists.txt` or `VisionInspectionWizard.pro` with Qt Creator. This environment does not have Qt5/OpenCV development headers to compile the app.
