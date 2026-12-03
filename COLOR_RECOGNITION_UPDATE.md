# Color Recognition

Add Measurement → Color Recognition. Preserve BGR in Preprocessing.
Choose 1–4 colours, move the orange detection rectangle and each pink sample
rectangle. Select a sample by clicking it or using Edit ROI. Enter its custom
Colour name and press Teach Selected Colour. Repeat for every colour. You can
teach samples individually across different imported images; previously taught
labels are retained. Moving a sample invalidates only that sample's model.
Renaming does not change its HSV model. All active samples must be taught before
inspection can pass.

Any Label accepts any taught colour above the minimum matching percentage.
Category Judge requires the selected named category to be the winning colour.
The result reports the winning name, percentage and all label scores. The
calibration, names, ROI geometry and selected category are saved in project JSON.
HSV classification and 3x3 matching-mask cleanup retain the donor method;
no extra preprocessing of the source is added.
