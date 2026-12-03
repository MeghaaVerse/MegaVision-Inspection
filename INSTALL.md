# Vision Inspection Wizard — Installation Guide

This guide installs Vision Inspection Wizard on a new computer with one command. Everything the program needs ships
inside the project folder, so the computer does not need internet access for the program itself. It may need internet
only if it is missing basic system packages, and the installer tells you when that happens.

---

## Before you start

| You need | Notes |
|---|---|
| A Linux computer | Ubuntu 20.04 or newer, or another Linux that uses `apt` |
| An **x86_64** PC **or** an **aarch64** (ARM 64-bit) board | The folder carries libraries for both, and the installer picks the right one by itself |
| Your user password | Needed only if the installer has to add missing system packages |
| About 1 GB free disk space | For the build |
| Qt 5.12 or newer | Optional: if there is none, the installer installs Ubuntu's Qt 5 |

Not sure which kind of computer you have? Open a terminal and type `uname -m`.
`x86_64` is a normal desktop or laptop PC; `aarch64` is an ARM board such as a Raspberry Pi or a smart camera.

---

## Step 1 — Copy the project folder

Copy the whole **`VisionInspectionWizard_Edge_Only_Updated`** folder to the new computer, by USB stick, network
share, or any other way. For example, put it in your home folder:

```
/home/<your-name>/VisionInspectionWizard_Edge_Only_Updated
```

Copy **all** of it. These three parts are essential:

| Folder | What it holds |
|---|---|
| `third_party/` | ONNX Runtime, the OCR engine library, in two copies: `lib/x86_64` and `lib/aarch64` |
| `models/` | The OCR models |
| `backend/`, `main.cpp`, `VisionInspectionWizard.pro` | The program's source code |

You do **not** need to copy the `build/` folder. It only holds compiled files for the computer it was made on.

---

## Step 2 — Open a terminal in the folder

Either right-click inside the folder in the file manager and choose **Open in Terminal**, or open a terminal and type:

```bash
cd ~/VisionInspectionWizard_Edge_Only_Updated
```

---

## Step 3 — Run the installer

```bash
./setup.sh
```

If you get **"Permission denied"**, the copy lost the file's run permission. Run this once, then try again:

```bash
chmod +x setup.sh
```

The installer works through eight steps and prints what it finds at each one. When it needs to install system
packages, it shows the list and asks for **your password once**. That is normal: it is `sudo apt-get install`.

The first build takes a few minutes, depending on the computer. Later runs only rebuild what changed.

### What you will see

On a desktop PC, the output looks like this (paths will show your own folder):

```
== 1/8  Computer
CPU: x86_64
System: Ubuntu 22.04.4 LTS

== 2/8  Build tools and OpenCV
OpenCV 4.6.0 found (/usr/local)
Compiler, make, pkg-config and OpenGL headers present

== 3/8  Qt
Qt 5.12.3  (/home/<you>/Qt5.12.3/5.12.3/gcc_64/bin/qmake)

== 4/8  Files shipped in this folder
ONNX Runtime 1.18.1 for x86_64 (both copies ship: x86_64 and aarch64; this computer uses x86_64)
OCR models (models/ocr)
OpenVINO not installed - the OCR Tool uses the paddle_ort engine (same readings, about half the speed)

== 5/8  Build
Compiling with 8 jobs (the first build takes a few minutes)...
Built .../build/release-x86_64/VisionInspectionWizard

== 6/8  Install libraries for this x86_64 computer
Installed ONNX Runtime 1.18.1 (x86_64) -> .../build/release-x86_64/lib

== 7/8  Libraries
All libraries found

== 8/8  Launchers
.../run.sh
Applications menu: Vision Inspection Wizard

Done. Start it with:  .../run.sh
```

### What each step does

| Step | What happens |
|---|---|
| **1 Computer** | Reads the CPU type (`x86_64` or `aarch64`). Every later step uses the files for that CPU |
| **2 Build tools and OpenCV** | Checks for the compiler, `make`, `pkg-config`, OpenGL headers, OpenCV and the barcode libraries (zbar, libdmtx). It installs only what is missing, and keeps your own OpenCV (for example one built into `/usr/local`) when there is one |
| **3 Qt** | Finds Qt. It looks for `~/Qt5.12.3` (or any `~/Qt*` install), then any Qt on the PATH. If there is none, it installs Ubuntu's Qt 5 |
| **4 Files shipped in this folder** | Checks the ONNX Runtime copy for this CPU is present, and is really built for this CPU. It also checks the OCR models |
| **5 Build** | Compiles the program into `build/release-<cpu>/` |
| **6 Install libraries for this computer** | Copies the ONNX Runtime **that matches this CPU** next to the program, into `build/release-<cpu>/lib/`, and checks it again. A library left there for a different CPU is removed |
| **7 Libraries** | Checks every library the program needs loads on this computer. It fixes the common OpenCV case (`sudo ldconfig`) by itself |
| **8 Launchers** | Writes `run.sh` and adds **Vision Inspection Wizard** to the applications menu |

---

## Step 4 — Start the program

Either type this in the terminal:

```bash
./run.sh
```

or open **Vision Inspection Wizard** from the applications menu.

---

## Installer options

| Command | What it does |
|---|---|
| `./setup.sh` | Normal install and build |
| `./setup.sh --run` | Install, build, then start the program |
| `./setup.sh --clean` | Throw away the old build and rebuild everything |
| `./setup.sh --no-apt` | Never install packages; only report what is missing (for computers where you have no password) |
| `QMAKE=/path/to/qmake ./setup.sh` | Use one particular Qt installation |
| `./setup.sh --help` | Show these options |

Run `./setup.sh` again whenever you copy in a newer version of the project. Your saved inspection projects (the
`.json` files) are not touched.

---

## Using Qt Creator instead

1. Run `./setup.sh` once, so the build tools and OpenCV are in place.
2. In Qt Creator, choose **File → Open File or Project** and open `VisionInspectionWizard.pro`.
3. If Qt Creator asks for a kit, choose your Qt (for example *Desktop Qt 5.12.3 GCC 64bit*). If it says the project
   settings came from another computer, accept its offer to configure the project.
4. Press **Run**. Qt Creator finds the bundled ONNX Runtime for your CPU, and the program finds `models/ocr`, by themselves.

---

## About the OCR engine

The OCR Tool reads text with **ONNX Runtime** (the `paddle_ort` engine), which ships in `third_party/` for both CPU
types.

If **OpenVINO** is installed in `/opt/intel/openvino_2026.0.0`, the installer also builds the faster `openvino`
engine. It gives the same readings in about half the time.

A project saved on a computer with OpenVINO still reads on one without it: the OCR Tool uses `paddle_ort` and says so
on screen.

## About the Code Detection engine

Code Detection reads 1D barcodes, QR and PDF417 with **zbar** and DataMatrix with **libdmtx**. These are standard
Ubuntu packages (`libzbar-dev`, `libdmtx-dev`) and the installer adds them in step 2 when they are missing.

**Aztec Code** and **MaxiCode** also need **ZXing-C++ 2.x** (`libzxing-dev`). Ubuntu 24.04 and newer have it, and the
installer adds it there. Older releases do not, so on those Code Detection reads every type except these two, and the
installer says so.

## About the Deep Learning features

**Segmentation**, **Classification** and **Anomaly Detection** run your own trained ONNX models. They use the same
**ONNX Runtime** that ships in `third_party/` for the OCR Tool, **OpenCV's dnn module** (part of a normal OpenCV), and
**OpenVINO** when it is installed in `/opt/intel/openvino_2026.0.0`. Nothing extra needs installing; the installer's
build summary prints a `Deep Learning:` line saying what was found.

The models are not part of this folder. Keep each model in its own folder together with the files that came with it
(`class_category_info.json`, `preprocessing.json`, `roi.json`), and choose that folder, or the `.onnx` inside it, in the
feature's **Model** section. The project file remembers where the model is, so a project moved to another computer
needs the model folder copied too, and chosen again if it now sits somewhere else.

---

## If something goes wrong

The installer stops at the first problem and prints a red **ERROR** line saying what is wrong.

| Message | What to do |
|---|---|
| `Permission denied` when starting `./setup.sh` | Run `chmod +x setup.sh`, then try again |
| `missing .../third_party/...` or `missing models/ocr/...` | The folder was not copied completely. Copy the whole folder again |
| `... is built for aarch64, not for this x86_64 computer` (or the other way round) | A file was damaged while copying. Copy `third_party/` again |
| `Missing: ...` followed by an `apt-get` failure | The computer could not reach its package servers. Connect it to the network and run `./setup.sh` again, or install the listed packages by hand |
| `OpenCV is still not found by pkg-config` | Install OpenCV (`sudo apt-get install libopencv-dev`). If you built OpenCV yourself, build it with `-DOPENCV_GENERATE_PKGCONFIG=ON` |
| `this OpenCV has no 'features2d' module` (or `calib3d`) | Your own OpenCV build left that module out. Rebuild OpenCV with it, or install Ubuntu's OpenCV |
| `the build failed` | The last lines of the error are printed, and the full log is in `build/release-<cpu>/make.log`. Try `./setup.sh --clean` once |
| `the libraries above are not found` | Send the printed list to your support contact |
| `loads Qt 5 and Qt 6 together` | Run `./setup.sh --clean` |
| The program starts, but the OCR Tool says **models failed to load** | Check that `models/ocr` holds the `.onnx` files and the `ppocrv5_dict.txt` file, then restart the program |

When asking for help, send the whole output of `./setup.sh`, because every step says what it found.

---

## Removing the program

1. Delete the project folder.
2. Delete the menu entry: `~/.local/share/applications/vision-inspection-wizard.desktop`

The installer installs nothing else, apart from any standard system packages it added with `apt`.
