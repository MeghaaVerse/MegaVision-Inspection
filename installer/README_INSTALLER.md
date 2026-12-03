# Installing Vision Inspection Wizard

You received one file: `VisionInspectionWizard-Installer-<date>.run`. It holds the whole project. Running it
installs the libraries the project needs at the exact versions it is developed with, builds the project, and
sets up Qt Creator so you can open and change it.

## What you need

- **Ubuntu 20.04, 22.04, 24.04 or newer.** The same versions get installed on every release.
- An x86_64 PC. ARM boards also work, but they use Ubuntu's Qt 5, because Qt publishes no 5.12.3 for ARM.
- **Internet access** while installing.
- **8 GB of free disk space**, and at least 4 GB of RAM.
- **Your password**, because packages are installed with `sudo`.
- **30–60 minutes**, mostly spent compiling OpenCV.

## Install

Open a terminal in the folder where the file is and run:

```bash
bash VisionInspectionWizard-Installer-*.run
```

The project is unpacked into `~/VisionInspectionWizard`. To put it somewhere else, add `--target /path/to/folder`.
The installer then works through 10 steps and prints what it finds and does at each one. Everything is also written
to `~/VisionInspectionWizard/install.log`.

If it stops partway, for example because the network dropped, run the same command again. Finished parts are
skipped.

## What gets installed

| Component | Version | Where |
|---|---|---|
| Qt (kit for the project) | 5.12.3 | `~/Qt5.12.3/5.12.3/gcc_64` |
| Qt Creator | Ubuntu's version | system (`apt`) |
| OpenCV | 4.14.0 | `/usr/local` (built from source) |
| ONNX Runtime (OCR Tool, Deep Learning), PC **without** an NVIDIA GPU | 1.18.1 CPU | inside the project, `third_party/` |
| ONNX Runtime, PC **with** an NVIDIA GPU | 1.19.2 GPU | `/usr/local/lib` |
| CUDA runtime libraries + cuDNN (GPU PCs only) | CUDA 12.8, cuDNN 9.10.2 | NVIDIA's apt repository (held at these versions) |
| OpenVINO (OCR openvino engine, Deep Learning) | 2024.6.0 | `/opt/intel/openvino_2024.6.0` |
| ZXing-C++ (Code Detection: Aztec, MaxiCode) | 3.1.0 | `/usr/local` (built from source) |
| zbar (Code Detection: 1D, QR, PDF417) | 0.23 | `/usr/local` (built from source) |
| libdmtx (Code Detection: DataMatrix) | 0.7.5 | `/usr/local` (built from source) |
| CMake (only for building the above) | 3.28.3 | `~/.cache/vision-inspection-installer` |

On Ubuntu 20.04 the installer also adds GCC 12 from Ubuntu's toolchain PPA, because ZXing-C++ needs it.

### NVIDIA GPU

The installer checks for an NVIDIA GPU by itself. If there is one with a working driver (version 525 or newer), the
OCR Tool and the Deep Learning features run on it. If not, they run on the CPU. Either way, nothing else changes.

- Install the **NVIDIA driver** first: **Software & Updates → Additional Drivers**, then reboot. The installer
  doesn't install or change the driver.
- Check that the driver works by running `nvidia-smi` in a terminal. It should list the GPU.
- If the GPU is added or the driver installed **later**, run the installer again. It then switches to the GPU.
- To force a choice, add `--cpu` or `--gpu`.

Only the GPU path installs the CUDA libraries (about 1.5 GB). The full CUDA toolkit isn't needed.

## After installing

- **Run the program:** `~/VisionInspectionWizard/run.sh`, or **Vision Inspection Wizard** in the applications menu.
- **Open it in Qt Creator:** `~/VisionInspectionWizard/open_in_qtcreator.sh`, or **Vision Inspection Wizard (Qt Creator)**
  in the applications menu. Always open Qt Creator this way: that is what makes it pick up Qt 5.12.3.
  1. The first time, Qt Creator asks which kit to use. Choose the one for **Qt 5.12.3**.
  2. Press **Run**.

  If no Qt 5.12.3 kit is listed:
  1. Go to **Edit → Preferences → Kits → Qt Versions → Add** (on older Qt Creator: **Tools → Options**).
  2. Select `~/Qt5.12.3/5.12.3/gcc_64/bin/qmake`.
  3. On the **Kits** tab, choose that Qt version in the **Desktop** kit.

## Options

| Command | What it does |
|---|---|
| `bash VisionInspectionWizard-Installer-*.run --target DIR` | Unpack into `DIR` instead of `~/VisionInspectionWizard` |
| `bash VisionInspectionWizard-Installer-*.run --extract-only` | Only unpack the project |
| `... --yes` | Don't ask before replacing a different OpenCV already in `/usr/local` |
| `... --skip-build` | Install the libraries but don't build the project |
| `... --jobs 2` | Use fewer parallel compile jobs (for PCs with little memory) |
| `... --cpu` / `... --gpu` | Use the CPU, or the GPU, ONNX Runtime whatever was detected |

## If something goes wrong

The installer stops at the first problem and prints a red **ERROR** line saying what is wrong. Send the
`install.log` file to whoever gave you the installer.

| Message | What to do |
|---|---|
| `this installer file is damaged` | The download was incomplete. Get the file again |
| `at least 8 GB of free disk space is needed` | Free some space and run again |
| `... download failed` | Check the internet connection and run again |
| `OpenCV build failed` with "killed" in the log | Not enough memory. Run again with `--jobs 2` |
| `this system is too old` | Use Ubuntu 20.04 or newer |
| `driver ... is older than 525 - using the CPU` | Update the NVIDIA driver, reboot, run the installer again |
| `the GPU ONNX Runtime is missing the CUDA libraries above` | Send `install.log`; or run again with `--cpu` to use the CPU |

## Note for whoever builds the installer

On the development PC, run `./installer/make_installer.sh` in the project folder. It writes
`dist/VisionInspectionWizard-Installer-<date>.run` from the current project. To change a library version for
everyone, edit `installer/versions.env` and build the installer again.
