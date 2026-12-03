# Color Patch Count

Add Measurement → Color Patch Count. Preserve BGR in Preprocessing.
Select 1–8 colours, move the orange detection area and the pink sample ROIs.
Choose a sample with Edit ROI and Teach Selected Colour. To name a colour,
adjust its learned/manual HSV range, enable it, or adjust per-colour blob
settings, use Edit Selected Colour Settings. Red hue supports wraparound.

Use Shield polygons (0–4) to exclude logo/background/fixture areas. Drag
whole polygons or individual vertices. Shift-click to add a vertex (up to
12); right-click a vertex to remove it (minimum 3).

Global or per-colour hole fill, patch area, identify number, reverse matching,
Amount Judge (min/max total), and Category Judge (dominant colour by count)
are supported. Distinct HSV ranges are recommended because overlapping
ranges can count a patch for multiple colours. Reverse matching counts the
complement of the union within the unshielded detection area. The per-colour
identify requirements still apply, as in the donor algorithm.

The result shows total and named per-colour counts. Select extra counts in
Available Info / Measurements for Run Mode. Patches have centroid, bounding
box, rotated box, area and perimeter annotations. All settings, learned HSV
ranges, sample rectangles and shield polygons persist in project JSON.
No source-image preprocessing added; hole filling acts on matching masks.
