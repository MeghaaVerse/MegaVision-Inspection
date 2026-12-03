# High-level visual inspection programming (v2)

## Configure an inspection
Import the source image and advance to Flowchart Design. Double-click an Inspection block, or select it and press Configure Block / Next. The original ROI, preprocessing, detection and relationship pages open for that block. Use Done / Return to Flowchart on the Relationships page, or Previous from ROI, to return to the graph. Repeat for each block. Existing detection catalog and backend are unchanged. All existing detections in an inspection block contribute to its original combined verdict.

## Build the graph
Click or drag toolbox buttons to create blocks. Drag blocks by their main body. Drag from a bottom port to a target block; Switch left green port = OK, right red port = NG. A blue port means Always. Selector-based connections remain available below the canvas; select an edge in the list to remove it. Ctrl+wheel zooms. Remove old default links when changing execution order. Start and Final Result are reserved.

- Inspection: independent existing window configuration.
- Sequential/Parallel: explicit ordering/fan-out or join; graph edges determine execution order. These control nodes combine active input status using AND.
- Switch: choose one incoming verdict, or an upstream numeric output and an inclusive range; route OK/NG.
- Logic / Result: AND, OR, NOT, XOR (exactly one active input passes), N of M (at least N active inputs pass). Nest Logic blocks for arbitrary grouped expressions. The dialog lists connected input blocks.
- Comparison: upstream numeric output against inclusive min/max.
- Calculation: input A and input B (or constant), Add/Subtract/Multiply/Divide/Min/Max/Absolute difference.
- Data Transfer: forward an upstream numeric output. Calculation, Comparison, Data Transfer and Relationship outputs are selectable downstream. All references must have a connected upstream path; unavailable outputs fail closed. Primary numeric detection results are exposed, not every internal algorithm variable.
- Relationship: compare compatible upstream line/circle/contour geometries using existing relationship catalog and limits (first contour rank).
- Dynamic ROI anchor: choose upstream circle and taught centre X/Y in frame pixels; shifts downstream ROIs by the centre difference. Does not resize ROIs or bind arbitrary algorithm parameters. Cannot combine with an enabled taught fixture in the same block.

## Example
For `(A AND B) OR C`: Start to A/B/C; A and B to AND Logic; AND Logic and C to Final Result configured OR. Remove direct default connections to Final Result. For sequential A then B, connect Start -> A -> B -> Result. Always executes B even if A is NG. To require both verdicts, also connect A directly to Result and choose AND. For conditional inspection, Start -> A -> Switch, Switch OK -> B, Switch NG -> C, both B/C -> Result. Only active branches count; skipped is not OK or NG. Execution errors prevent a final OK. A final Result with no active input fails.

## Run and debug
Validate flowchart, then Run / Review Flowchart from the left toolbox. Run Image or Run Folder. Select an inspection in the execution dropdown to test independently (anchored blocks require full graph). Step Run pauses at each completed block with Next block, Continue all and Stop options. Stop produces no valid result. Reset Trace clears displayed outputs and statuses. The result table shows node status, time and feature outputs. Select block overlay to view an inspection image; Previous returns to graph with status colours. Save from Run Mode writes full graph and original window configurations; legacy JSON is migrated to parallel graph.

## Known limits / target testing
Independent branches are logically parallel but executed in dependency order on the GUI thread. True simultaneous workers, interruption mid-algorithm, live pause during continuous execution, general image-output transfer, arbitrary parameter binding and ROI resizing are not implemented. Existing backend shares UI and model state. No hardware changes. This source has not been compiled here (Qt/OpenCV development dependencies unavailable); build using the existing qmake setup on the target machine.

Test cases: default one-block project; double-click configure A then B and return; drag port and reject cycle; sequential NG followed by OK; all eight combinations of three-block AND/OR; N of M; switch both branches; missing/disabled output; numeric divide by zero; comparison boundaries; relationship and anchor; step/continue/stop; save/reopen; folder run.
