# Component Size Filter update

Preprocessing > Enhancement > Component Size Filter. Place it after Manual Threshold, Otsu, Canny, or another binary-mask generating step.

- Minimum area: keep components with this many foreground pixels or more (default 20).
- Maximum area: 0 disables maximum filtering; otherwise keep areas no greater than this.
- Connectivity: 4 or 8 pixels.
- Foreground is black: invert polarity for processing, preserve inverted polarity in output.

The connected-component area includes every pixel in a component, not merely the traced contour length. Output is an 8-bit binary mask of the same dimensions. The step is preserved in project JSON, and works in Detection and Run Mode through the shared preprocessing pipeline.

Latest available edge-count polygon corner-fitting source has been included in this full package.

Note: no Qt/OpenCV compilation was performed here.
