#!/usr/bin/env bash
# =============================================================================
# Vision Inspection Wizard - one-step install and build.
#
#   Copy this whole folder to the PC, then run:     ./setup.sh
#   Afterwards start the app with:                  ./run.sh
#   (or "Vision Inspection Wizard" in the applications menu)
#
# What it does, in order -- each step says what it found and what it did:
#   1. checks the CPU (x86_64 desktop or aarch64 board)
#   2. installs anything missing with apt (asks once for your password):
#      compiler, make, pkg-config, OpenGL headers, OpenCV (only if the PC has none),
#      zbar + libdmtx for Code Detection (ZXing too, where the system packages it)
#   3. finds Qt: $QMAKE, ~/Qt*/<version>/gcc_64, then qmake on the PATH; installs
#      Ubuntu's Qt 5 when there is none at all
#   4. uses what ships IN THIS FOLDER: ONNX Runtime (third_party/) and the OCR
#      models (models/ocr) - no downloads
#   5. builds a release into build/release-<cpu>
#   6. installs the libraries for THIS computer's CPU (x86_64 or aarch64) into
#      build/release-<cpu>/lib, after checking each one really is for that CPU
#   7. checks every library the program needs is found
#   8. writes ./run.sh and an applications-menu launcher
#
# Options:  --no-apt   never install packages (just report what is missing)
#           --run      start the app when the build succeeds
#           --clean    rebuild from scratch
# Opening VisionInspectionWizard.pro in Qt Creator also works once step 2 is done.
# =============================================================================
set -u
cd "$(dirname "$(readlink -f "$0")")" || exit 1
PROJECT="$(pwd)"
NO_APT=0; RUN=0; CLEAN=0
for a in "$@"; do
    case "$a" in
        --no-apt) NO_APT=1 ;; --run) RUN=1 ;; --clean) CLEAN=1 ;;
        -h|--help) sed -n '2,26p' "$0"; exit 0 ;;
        *) echo "Unknown option: $a (try --help)"; exit 2 ;;
    esac
done

green(){ printf '\033[32m%s\033[0m\n' "$*"; }
yellow(){ printf '\033[33m%s\033[0m\n' "$*"; }
red(){ printf '\033[31m%s\033[0m\n' "$*"; }
step(){ printf '\n\033[1m== %s\033[0m\n' "$*"; }
die(){ red "ERROR: $*"; exit 1; }
# The CPU a library was built for, read from its ELF header (e_machine).
elf_arch(){
    case "$(od -An -t x2 -j 18 -N 2 "$1" 2>/dev/null | tr -d ' \n')" in
        003e) echo x86_64 ;; 00b7) echo aarch64 ;; *) echo unknown ;;
    esac
}

# -- 1. CPU ------------------------------------------------------------------
step "1/8  Computer"
ARCH="$(uname -m)"
case "$ARCH" in
    x86_64|aarch64) green "CPU: $ARCH" ;;
    *) die "this CPU ($ARCH) is not supported: the bundled ONNX Runtime is for x86_64 and aarch64" ;;
esac
[ -r /etc/os-release ] && . /etc/os-release && echo "System: ${PRETTY_NAME:-unknown}"

# -- 2. packages ---------------------------------------------------------------
step "2/8  Build tools and OpenCV"
# OpenCV built from source usually lives in /usr/local and its .pc file there.
for d in /usr/local/lib/pkgconfig /usr/local/lib64/pkgconfig /usr/local/lib/x86_64-linux-gnu/pkgconfig /usr/local/lib/aarch64-linux-gnu/pkgconfig; do
    [ -d "$d" ] && case ":${PKG_CONFIG_PATH:-}:" in *":$d:"*) ;; *) export PKG_CONFIG_PATH="$d${PKG_CONFIG_PATH:+:$PKG_CONFIG_PATH}" ;; esac
done
missing=()
command -v g++ >/dev/null        || missing+=(build-essential)
command -v make >/dev/null       || missing+=(build-essential)
command -v pkg-config >/dev/null || missing+=(pkg-config)
# The Qt online installer's Qt needs the system OpenGL headers to link Widgets.
[ -e /usr/include/GL/gl.h ]      || missing+=(libgl1-mesa-dev)
if command -v pkg-config >/dev/null && pkg-config --exists opencv4; then
    green "OpenCV $(pkg-config --modversion opencv4) found ($(pkg-config --variable=prefix opencv4))"
else
    missing+=(libopencv-dev)
fi
# Code Detection: zbar (1D barcodes, QR, PDF417) and libdmtx (DataMatrix).
if command -v pkg-config >/dev/null; then
    pkg-config --exists zbar    || missing+=(libzbar-dev)
    pkg-config --exists libdmtx || missing+=(libdmtx-dev)
fi
missing=($(printf '%s\n' "${missing[@]}" | sort -u))
if [ ${#missing[@]} -gt 0 ]; then
    yellow "Missing: ${missing[*]}"
    if [ $NO_APT -eq 1 ] || ! command -v apt-get >/dev/null; then
        die "install them (sudo apt-get install ${missing[*]}) and run ./setup.sh again"
    fi
    echo "Installing with apt (your password may be asked once)..."
    sudo apt-get update && sudo apt-get install -y "${missing[@]}" || die "apt-get install failed"
    pkg-config --exists opencv4 || die "OpenCV is still not found by pkg-config"
    green "Installed: ${missing[*]}"
else
    green "Compiler, make, pkg-config and OpenGL headers present"
fi
# Optional: ZXing-C++ 2.x adds Aztec Code and MaxiCode to Code Detection.
# Ubuntu 24.04 and newer package it as libzxing-dev; older releases do not,
# and the tool then simply reads every other type.
if ! pkg-config --atleast-version=2.0 zxing 2>/dev/null; then
    if [ $NO_APT -eq 0 ] && command -v apt-get >/dev/null && apt-cache show libzxing-dev >/dev/null 2>&1; then
        sudo apt-get install -y libzxing-dev >/dev/null 2>&1 && green "Installed: libzxing-dev (Aztec Code, MaxiCode)"
    fi
    pkg-config --atleast-version=2.0 zxing 2>/dev/null \
        || yellow "Note: ZXing 2.x not available - Code Detection reads every type except Aztec Code and MaxiCode"
fi
cv_mods="$(pkg-config --libs opencv4)"
for m in core imgproc imgcodecs features2d calib3d; do
    case "$cv_mods" in *"opencv_$m"*) ;; *) die "this OpenCV has no '$m' module, which the fixture needs" ;; esac
done

# -- 3. Qt ---------------------------------------------------------------------
step "3/8  Qt"
QMAKE_BIN="${QMAKE:-}"
if [ -z "$QMAKE_BIN" ]; then
    # Qt installed with the online installer, newest first (e.g. ~/Qt5.12.3/5.12.3/gcc_64).
    for q in $(ls -d "$HOME"/Qt*/[56].*/gcc_64/bin/qmake /opt/Qt*/[56].*/gcc_64/bin/qmake 2>/dev/null | sort -rV); do
        [ -x "$q" ] && QMAKE_BIN="$q" && break
    done
fi
if [ -z "$QMAKE_BIN" ]; then
    for q in qmake6 qmake-qt5 qmake; do command -v "$q" >/dev/null && QMAKE_BIN="$(command -v "$q")" && break; done
fi
if [ -z "$QMAKE_BIN" ]; then
    yellow "No Qt found."
    [ $NO_APT -eq 1 ] && die "install Qt 5 (sudo apt-get install qtbase5-dev) or set QMAKE=/path/to/qmake"
    sudo apt-get install -y qtbase5-dev qt5-qmake || die "could not install Qt"
    QMAKE_BIN="$(command -v qmake)"
fi
QT_VER="$("$QMAKE_BIN" -query QT_VERSION 2>/dev/null)"
[ -n "$QT_VER" ] || die "$QMAKE_BIN does not run"
green "Qt $QT_VER  ($QMAKE_BIN)"
case "$QT_VER" in 4.*) die "Qt $QT_VER is too old; Qt 5.12 or newer is needed" ;; esac

# -- 4. bundled files -------------------------------------------------------------
step "4/8  Files shipped in this folder"
ORT="$PROJECT/third_party/onnxruntime-1.18.1/lib/$ARCH/libonnxruntime.so.1.18.1"
if [ -f "$ORT" ]; then
    [ "$(elf_arch "$ORT")" = "$ARCH" ] || die "$ORT is built for $(elf_arch "$ORT"), not for this $ARCH computer - the folder was damaged while copying; copy third_party/ again"
    green "ONNX Runtime 1.18.1 for $ARCH (both copies ship: x86_64 and aarch64; this computer uses $ARCH)"
elif [ -f "${ORT_ROOT:-/usr/local}/include/onnxruntime_cxx_api.h" ] && ls "${ORT_ROOT:-/usr/local}"/lib/libonnxruntime.so >/dev/null 2>&1; then
    # The bundled copy is missing (lost while copying the folder); the .pro then
    # uses the ONNX Runtime installed on this computer, so the build still works.
    yellow "Bundled ONNX Runtime missing ($ORT)"
    green "Using the ONNX Runtime installed in ${ORT_ROOT:-/usr/local} instead"
    ORT=""
else
    die "missing $ORT and no ONNX Runtime in ${ORT_ROOT:-/usr/local} - copy the WHOLE project folder, including third_party/"
fi
for f in det_v5_mobile.onnx rec_v5_mobile.onnx cls_v2_mobile.onnx ppocrv5_dict.txt; do
    [ -f "$PROJECT/models/ocr/$f" ] || die "missing models/ocr/$f - copy the WHOLE project folder, including models/"
done
green "OCR models (models/ocr)"
OV_FOUND="$(ls -d /opt/intel/openvino_20*/runtime/include/openvino/openvino.hpp 2>/dev/null | sort -V | tail -1)"
if [ -n "$OV_FOUND" ]; then
    green "OpenVINO found ($(echo "$OV_FOUND" | cut -d/ -f4)) - the OCR Tool also gets the faster openvino engine"
else
    echo "OpenVINO not installed - the OCR Tool uses the paddle_ort engine (same readings, about half the speed)"
fi

# -- 5. build ------------------------------------------------------------------------
step "5/8  Build"
BUILD="$PROJECT/build/release-$ARCH"
[ $CLEAN -eq 1 ] && rm -rf "$BUILD"
mkdir -p "$BUILD" && cd "$BUILD" || die "cannot create $BUILD"
"$QMAKE_BIN" "$PROJECT/VisionInspectionWizard.pro" CONFIG+=release CONFIG-=debug > qmake.log 2>&1 \
    || { cat qmake.log; die "qmake failed (see above)"; }
grep -E "OCR Tool:|Code Detection:|Deep Learning:" qmake.log | sed 's/^Project MESSAGE: /  /'
JOBS="$(nproc 2>/dev/null || echo 2)"
echo "Compiling with $JOBS jobs (the first build takes a few minutes)..."
if ! make -j"$JOBS" > make.log 2>&1; then
    grep -E "error|Error" make.log | head -20
    die "the build failed; the full log is $BUILD/make.log"
fi
APP="$BUILD/VisionInspectionWizard"
[ -x "$APP" ] || die "the build finished but $APP is missing"
green "Built $APP"

# -- 6. install the libraries for this CPU ------------------------------------------
step "6/8  Install libraries for this $ARCH computer"
# The program looks in lib/ beside itself first, so the build folder carries
# exactly the copy that matches this CPU.
mkdir -p "$BUILD/lib" || die "cannot create $BUILD/lib"
if [ -n "$ORT" ]; then
    cp -f "$ORT" "$BUILD/lib/" || die "cannot install ONNX Runtime into $BUILD/lib"
    [ "$(elf_arch "$BUILD/lib/libonnxruntime.so.1.18.1")" = "$ARCH" ] || die "the installed ONNX Runtime is not for $ARCH"
    green "Installed ONNX Runtime 1.18.1 ($ARCH) -> $BUILD/lib"
else
    green "ONNX Runtime is loaded from ${ORT_ROOT:-/usr/local}/lib (nothing to copy)"
fi
# Anything left from a build for another CPU would not load here; remove it.
for other in "$BUILD"/lib/*.so*; do
    [ -f "$other" ] || continue
    a="$(elf_arch "$other")"
    if [ "$a" != "$ARCH" ]; then rm -f -- "$other"; yellow "Removed $(basename "$other") (built for $a)"; fi
done

# -- 7. libraries --------------------------------------------------------------------
step "7/8  Libraries"
ldd "$APP" | grep -q "$BUILD/lib/libonnxruntime" || yellow "Note: ONNX Runtime is loaded from the project folder rather than $BUILD/lib"
notfound="$(ldd "$APP" | grep 'not found' || true)"
if [ -n "$notfound" ] && echo "$notfound" | grep -q opencv && [ $NO_APT -eq 0 ]; then
    # OpenCV built into /usr/local whose library cache was never refreshed.
    yellow "OpenCV libraries not in the loader cache - running ldconfig"
    sudo ldconfig
    notfound="$(ldd "$APP" | grep 'not found' || true)"
fi
if [ -n "$notfound" ]; then
    echo "$notfound"
    die "the libraries above are not found"
fi
if ldd "$APP" | grep -q 'libQt5' && ldd "$APP" | grep -q 'libQt6'; then
    die "the program loads Qt 5 and Qt 6 together and will crash; rebuild with ./setup.sh --clean"
fi
green "All libraries found"

# -- 8. launchers -----------------------------------------------------------------------
step "8/8  Launchers"
cat > "$PROJECT/run.sh" <<EOF
#!/usr/bin/env bash
# Start Vision Inspection Wizard (written by setup.sh).
exec "$APP" "\$@"
EOF
chmod +x "$PROJECT/run.sh"
green "$PROJECT/run.sh"
APPS="$HOME/.local/share/applications"
mkdir -p "$APPS" && cat > "$APPS/vision-inspection-wizard.desktop" <<EOF
[Desktop Entry]
Type=Application
Name=Vision Inspection Wizard
Comment=Set up and run vision inspections
Exec="$APP"
Path=$PROJECT
Terminal=false
Categories=Graphics;Development;
EOF
green "Applications menu: Vision Inspection Wizard"

echo
green "Done. Start it with:  $PROJECT/run.sh"
[ $RUN -eq 1 ] && exec "$APP"
exit 0
