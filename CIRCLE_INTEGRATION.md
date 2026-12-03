# Circle PA Integration
- Circle search code is independently implemented in backend/circle_pa.h and backend/circle_pa.cpp.
- Ring ROI in ROI Selection and Detection supports dragging the **red handle at the inner radius** to change `inner` / `c1_rad` and outer handles to adjust `c2_rad`.
- Detection page: Existence -> Circle Existence -> Add to Pipeline, select it, adjust both rings and controls.
- Uses output from existing preprocessing pipeline directly; no new Otsu/blur/threshold in circle backend.
- Radial scan detects transitions on intensity differences in the already-processed image, least-squares circle fitting, median radial outlier filter, rate and optional diameter limits.
- Unlike legacy OSM code, center is manually defined in Qt, rather than dynamically fitted to a rectangle. This avoids OSM dependencies; align ring center over desired circle.
- For thresholded 0/255 images, sensitivity values 1..255 apply to transition difference. The `edge_type` biggest/smallest considers both polarities as in the source code.
- The **ROI Selection** ring adjustment is also corrected. Persisted circle settings live under each detection JSON object.
- This version has not been compiled in the user's Qt environment; verify on OK and NG images.
