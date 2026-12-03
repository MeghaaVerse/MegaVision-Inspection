# Block-owned image import (Nov 26)

Login opens Flowchart Design directly. Name the project there and add/connect blocks without importing images. Double-click an Inspection block (or use Configure selected block) to open its own Import Image page. Browse Image or Browse Folder, choose crop, Next → ROI → Preprocessing → Detection + Relationships → Done returns to Flowchart. Previous from Import returns to Flowchart. Each block retains its own image path and crop. The internal source vector is storage only, not a user-facing source manager. Other control blocks retain their normal configuration dialogs.

Run Image uses each enabled block's selected image. Ensure all selected views belong to the same physical part. Run Folder matches filenames across distinct view directories; missing views fail closed. Blocks taught with the same file can share a folder. Different teach files in the same folder are not supported for multi-view batch. Cross-block geometry and anchors require the same image path and crop; different camera views need a coordinate transform, not implemented here.

Project JSON stores image paths/crop and configurations; keep referenced files accessible. Existing recipes migrate to independent block image records on load. Replacing images preserves configured ROIs and features; verify or reteach as needed.

## Acceptance checks (on target machine)
1. Login without image; add two Inspection blocks; open A, import image A, configure ROI/detection, Done.
2. Open B: empty import page; import differently sized image B, configure and Done. Reopen A and confirm image A and ROI retained. Previous navigation returns to correct page.
3. Run entire graph and verify both overlays and verdict. An enabled block without an image must not report final OK.
4. Save/load project; repeat inspection. Test a legacy recipe and matching filename batch.
5. Build using existing qmake/CMake configuration. Fixed folderImages(QDir) call to pass absolutePath().

Source-level changes only; target compilation and runtime tests not performed here.
