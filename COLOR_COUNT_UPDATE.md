# Color Count

Detection > Measurement > Color Count.

1. Preserve the 8-bit BGR colour image in the common Preprocessing pipeline.
2. Add Color Count. Choose the number of samples (1–16).
3. Click and drag the orange Detection area or any pink Colour sample directly
   on the image. Each rectangle is an independent editable graphics item;
   select it to resize using the handles. Edit ROI also selects overlapping
   boxes. Samples can be outside the detection area.
4. Click Teach Colours on the calibration image. Each sample learns the
   per-channel 5th/95th percentile HSV bounds, excluding S<20 or V<20;
   at least 10 valid pixels are required. The bounds are saved in project JSON.
5. Choose Colour to count, Sensitivity, Minimum blob area and count Min/Max.
   The calibration preview and Run Mode use the same counting implementation.

Sensitivity Low/Medium/High expands each HSV bound by 5/10/15 units.
The learned HSV mask is generated inside the feature because it depends on
the selected master, then optionally cleaned (default Open + Close, 3x3
rectangular kernel). This is distinct from common image preprocessing.
8-connected components with area at least Minimum blob area are counted.
The actual count is returned even when the result is NG.

Sample ROI movement or changes to the number of samples clear the model;
re-teach after those changes or changes to the common preprocessing.
Detection ROI movement does not clear the learned colour.
Run Mode never re-teaches. If an untrained colour is selected, it is NG.
No fixture following is implemented in the standalone wizard.

Like the original, HSV bounds are non-circular; reds crossing the hue
0/179 boundary may be too broad. Touching objects may count as one blob.
