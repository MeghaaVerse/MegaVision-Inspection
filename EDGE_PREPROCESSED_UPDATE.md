# Edge Existence — preprocessed-input update

- Detection UI retains only Line Existence, Circle Existence, Edge Existence.
- Edge Existence consumes the output of the existing ROI-specific preprocessing pipeline in both calibration preview and folder Run Mode. There is **no internal threshold slider, reversal toggle or morphological preprocessing** in Edge Existence.
- Edge Existence parameters: Max Quantity, OK Edge Count, Min Edge Length (px), Scan Direction, Edge Polarity, Edge Mode.
- Scan direction: Outer to Inner (radial search starts outside and approaches the rectangular ROI center), or Inner to Outer (starts at its center).
- Polarity: Black to White or White to Black, evaluated **along the chosen scan direction**. Source pixels are binary after the preceding preprocessing step.
- Outer Polygon mode constructs an approximate polygon from the radially selected boundary; Parallel Lines mode uses selected radial transitions to restrict Hough line candidates. Auto chooses polygon when enough edges are found, otherwise parallel-line extraction.
- The rectangular ROI is still adjustable independently per detection instance. The Relationships and Run Mode pages are retained unchanged except for passing processed input to Edge Existence.
- Loading a prior eight-parameter Edge Existence project migrates old quantity/expected/min-length/mode to this six-parameter format. New scan direction and polarity default to Outer to Inner / Black to White.
- Limitation: radial scans assume the inspected shape is approximately centered in the ROI, and may not be suited to large off-center or concave features. Results should be calibrated against your OK/NG samples.
- Note: the new edge-count method has not been compiled/tested in a Qt/OpenCV runtime in this environment.
