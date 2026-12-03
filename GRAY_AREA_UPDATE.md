# Gray Area

Detection > Measurement > Gray Area.

Select a source ROI and drag/resize the feature's rectangular ROI on the processed preview.
The six measurement controls (original labels 1, 2, 3, 9, 10 and 11) remain.
All preprocessing is performed only on the Preprocessing page. Gray Area requires
an 8-bit single-channel binary image (0 background, 255 foreground); it validates
the input without applying a second threshold.

To reproduce the donor's processing order, use these optional stages as needed:
Gray to 8-bit (Normalize), Histogram Equalization, Open or Close (Ellipse kernel;
sizes 1/3/5/7), then Manual Threshold or Auto Otsu. Use Part Dark to invert the
selected range or choose dark Otsu. Histogram Equalization and Gray to 8-bit
(Normalize) are new preprocessing operations. Existing operations are unchanged.
Older projects retain the six measurement parameters and ROI, but must configure
the shared preprocessing manually and re-teach the reference area.

Similarity mode: adjust the settings and click Teach Master Area on a good part.
The taught area is saved independently for each feature in the project JSON.
Re-teach after changing the ROI or segmentation settings.
Area range mode: no teaching required; set Area range Min/Max.
As in the donor, the area output is divided by 10 and rounded above 100000 pixels.
The actual measured area is also printed without scaling.

The standalone implementation retains the donor's external-contour ranking, filled
contour area and similarity calculation.
The OSM-specific feature registration and fixture dependencies are not compiled;
the wizard uses its own fixed rectangular ROI, project persistence and folder run.
No fixture-following support was added. The existing four detection features and
measurement/relationship modules are unchanged.
