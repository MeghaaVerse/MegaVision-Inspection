# November 25 detection + Advanced Flowchart merge

This source combines the complete previous Advanced Flowchart main.cpp and flow_graph.h with the November 25 deep-learning additions (Segmentation, Classification, Anomaly Detection) and the latest uploaded backend, build configuration and OCR models. The previous scratch detection, contour existence, contour relationships, relationship limits and resizable/scaled UI are intentionally retained. The November 25 barcode/OCR backend changes remain untouched. Both architecture-specific ONNX Runtime 1.18.1 libraries have been restored from the previous project because the November 25 archive did not contain them. Stale generated build folders and Qt Creator user settings are excluded; rebuild from source.

The new DL features are selectable inside every inspection block, support the original model selection, class outputs, parameters, preview and measurement display, participate in the inspection verdict and provide the primary NOK/anomalous count for downstream calculation/comparison blocks. Their model path and class output settings are saved/loaded with the graph. If inference cannot run, the flow reports an execution error rather than permitting that failure to be hidden by OR logic. Trained DL model files are user supplied; the included models are OCR models only.

## Build
Use Qt Creator with VisionInspectionWizard.pro (C++17, Qt 5.12+, OpenCV 4 with dnn, compatible ONNX Runtime), run qmake then rebuild. Alternatively run `./setup.sh` on a supported Linux workstation. The project includes the existing optional OpenVINO, barcode and OCR support. See INSTALL.md for dependencies and FLOWCHART_README.md for graph usage. CMake configuration was attempted in the merge environment but stopped before compilation because Qt5 development package configuration was unavailable. No runtime validation has been performed.

## Target verification
1. Import a test image. Configure Block 1 with a conventional detection, Block 2 with a trained DL model. Test both independently.
2. Connect both to an AND Result; test known OK/NG samples. Test OR, switch and sequential links as required.
3. Connect the DL primary NOK count to a Comparison or Calculation block. Verify expected numeric values. Remove the model path and confirm the full flow cannot report OK.
4. Save, close and reopen; confirm model path, class outputs, ROI, settings and graph connections persist.
5. Test scratch/contour and relationship blocks from the earlier project, OCR and Code Detection from the latest backend.
6. Validate folder/step runs with real samples. Parallel branches remain dependency-ordered on the GUI thread; no true simultaneous workers. Dynamic ROI anchor translates only; no arbitrary parameter binding or image transfer.
