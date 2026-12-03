# Smart Vision — Vision Inspection Wizard

A Qt desktop application for setting up and running machine-vision inspections without writing code.
You draw the inspection on a teaching image: a flowchart of blocks, ROIs, preprocessing, detection
features and measurements. Then you run it on single images or whole folders and get an OK/NG verdict
for every part.

The program is called **VisionInspectionWizard** in the build files, the executable and the installer.
"Smart Vision" is the repository name.

---

## Contents

- [What it does](#what-it-does)
- [Quick start](#quick-start)
- [Building for development](#building-for-development)
- [Repository layout](#repository-layout)
- [Working with this repository](#working-with-this-repository)
- [Notes and known gaps](#notes-and-known-gaps)

---

## What it does

The application is a step-by-step wizard. Every page has an **i Page Help** button with instructions and screenshots.

| Page | Purpose |
|---|---|
| **Login** | Operator name |
| **Flowchart Design** | The inspection sequence: Inspection, Switch, Logic, Calculation, Comparison and Relationship blocks, and the final OK/NG decision. Load or save a project (JSON) |
| **Import Image** | The teaching image for each Inspection block, with a Full / Left half / Right half crop. Browse a folder and step through it |
| **ROI Selection** | Rectangle, rotated rectangle, circle and ring ROIs, and the **Fixture** (part alignment) |
| **Preprocessing** | A per-ROI pipeline: threshold, color, filter, enhancement, edge, morphology and geometry operations |
| **Detection + Relationships** | Detection features, their measurements and limits, and geometric relationships between features |
| **Run Mode** | Run the full flowchart or a single block, on one image or a folder. Shows the overlay and the results table |

### Detection features

| Group | Features |
|---|---|
| Existence and geometry | Line, Circle, Edge, Spot and Contour Existence (contour shape match), Scratch Detection, Gray Area |
| Matching | Template Match, Contour Match |
| Measurement | Thread Points (thread angle, OD, ID), Calibration (px to mm) |
| Color | Color Count, Color Contrast, Color Recognition, Color Measurement, Color Patch Count |
| Reading | **OCR Tool**: pretrained line reader or taught characters, with polar unwrap for text round a circle. **Code Detection**: barcodes, QR and DataMatrix |
| Deep learning | Segmentation, Classification, Anomaly Detection (ONNX / OpenVINO) |

Line and circle measurements include length, angle, straightness, diameter, roundness and ovality.
Relationships between features cover distances, offsets, angles, concentricity, clearance and more.

### Fixture (part alignment)

The fixture finds the part in every image and moves the inspection ROIs with it, so a part that shifts or turns is
still inspected in the right place. Use **ⓘ Setup guide** next to *Fixture (part alignment)* on the ROI Selection
page for the full step-by-step guide with screenshots. In short:

- **Live preview** shows what Teach will learn (Part / Outline / Edges), with hints, while you draw the box.
- **Teach** runs a self test: the teach image is turned to 8 known angles, and the reliable methods are found
  among AKAZE, CONTOUR, PATCH and GRADIENT.
- **Auto** tries those methods fastest first and **checks every answer** against the taught picture. A wrong
  angle is rejected, not used.
- **Test on folder…** runs the fixture on real images, shows every result as a tile and suggests a Min match score.
- Tick **ROI Alignment (follow fixture)** on each feature that should move with the part.

---

## Quick start

On a new Linux PC (Ubuntu 20.04 or newer, x86_64 or aarch64):

```bash
git clone git@gitlab.com:Meghaaverse/smart-vision.git
cd smart-vision
./setup.sh        # checks or installs dependencies, builds, creates launchers
./run.sh          # start the program
```

`setup.sh` explains each of its 8 steps as it runs and asks for your password only if system packages are missing.
See **[INSTALL.md](INSTALL.md)** for the full guide, installer options and troubleshooting. See
**[installer/README_INSTALLER.md](installer/README_INSTALLER.md)** for building the single-file `.run` installer.

---

## Building for development

| Requirement | Version used |
|---|---|
| Qt | **5.12.3** (gcc_64 kit) |
| Compiler | g++ 9, C++17 |
| OpenCV | 4.x (4.14 on the development PC, in `/usr/local`) |
| ONNX Runtime | 1.18.1, shipped in `third_party/` |
| OpenVINO | Optional. A faster OCR engine and deep-learning backend |
| zbar, libdmtx, ZXing | Code Detection |

The exact versions the installer pins are in `installer/versions.env`.

**Qt Creator (recommended):** open `VisionInspectionWizard.pro`, choose the *Desktop Qt 5.12.3 GCC 64bit* kit, then
**Build → Run qmake** and **Run**.

**Command line:**

```bash
mkdir -p build && cd build
~/Qt5.12.3/5.12.3/gcc_64/bin/qmake ../VisionInspectionWizard.pro CONFIG+=release
make -j$(nproc)
```

> **Use Qt 5.12.3's own `qmake`.** On a PC with Anaconda, the `qmake` on the PATH may be Anaconda's Qt. Its
> Makefile fails at link time with errors such as `undefined reference to TIFFSetErrorHandler`.

Images for the help pages are compiled in from `resources/page_help.qrc`. After adding an image there, run qmake again.

---

## Repository layout

```
main.cpp                    The whole user interface (wizard pages, flowchart, Run Mode, project save/load)
flow_graph.h                Flowchart model and execution
VisionInspectionWizard.pro  qmake project (the maintained build)
CMakeLists.txt              Alternative CMake build (see Notes)
backend/
  sv_preprocessing.*        Preprocessing operations
  sv_line_detection.*       Line Existence
  circle_pa.*               Circle Existence (RANSAC circle fit)
  roi_geometry.*            ROI shapes and transforms
  additional_algorithms/    Edge, spot, contour, scratch, gray area, template, color tools, Thread Points
  measurements/             Line and circle measurements (one file per measurement)
  relationships/            Feature-to-feature relationships
  fixture/                  FixtureLocator (AKAZE / CONTOUR / PATCH / GRADIENT), sv_fixture (teach, self test,
                            pose check, preview), ROI alignment
  ocr/                      OCR Tool: engines (ONNX Runtime / OpenVINO), segmentation, font library, calibration
  code/                     Code Detection (zbar, libdmtx, ZXing)
  dl/                       Deep learning: segmentation, classification, anomaly
models/ocr/                 PP-OCR detection, recognition and classifier models (ONNX and OpenVINO IR)
third_party/                ONNX Runtime 1.18.1 (x86_64 and aarch64), nlohmann/json
resources/page_help/        Screenshots shown in Page Help and the Fixture setup guide
installer/                  Dependency installer, .run installer builder, pinned versions
setup.sh, run.sh            One-command build and launcher (run.sh is rewritten by setup.sh)
*_README.md, *_UPDATE.md    Notes from earlier integration work
```

Not in the repository (see `.gitignore`): `build/`, `dist/` (built `.run` installers) and `*.pro.user` (Qt Creator's per-PC settings).

---

## Working with this repository

```bash
git pull                                   # get the latest changes before you start
git status                                 # see what you changed
git add -A && git commit -m "Short description of the change"
git push                                   # send your commits to GitLab
```

- On the main development PC, `git push` sends to **both** remotes: the official GitLab project
  (`gitlab.com/Meghaaverse/smart-vision`) and the GitHub mirror (`github.com/MeghaaVerse/MegaVision-Inspection`).
  `git pull` always comes from GitLab. To set this up in another clone:
  ```bash
  git remote set-url --add --push origin git@gitlab.com:Meghaaverse/smart-vision.git
  git remote set-url --add --push origin git@github.com:MeghaaVerse/MegaVision-Inspection.git
  ```
- Pull before you start work and push when a change builds and works, so two people do not edit the same code
  for days apart.
- For bigger changes, work on a branch (`git switch -c fixture-improvements`), push it and open a merge request on
  GitLab.
- Do not commit build output, installers or customers' test images. Keep large image sets outside the repository.

---

## Notes and known gaps

- **CMakeLists.txt is behind the `.pro` file.** For example, it does not list `backend/additional_algorithms/thread.cpp`
  (Thread Points). Build with qmake, or add the missing sources before using CMake.
- `run.sh` holds the absolute path of the PC that last ran `setup.sh`. Run `./setup.sh` after cloning to regenerate it.
- `backend/additional_algorithms/*_original.*.txt` are the original vizbot sources the ported tools were based on.
  They are kept for reference and are not compiled.
