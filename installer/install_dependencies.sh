#!/usr/bin/env bash
# =============================================================================
# Vision Inspection Wizard - install every library the project needs, at the
# exact versions in installer/versions.env, then build the project and set up
# Qt Creator.
#
#   ./installer/install_dependencies.sh            (from the project folder)
#
# Works on Ubuntu 20.04, 22.04, 24.04 and newer (x86_64; aarch64 boards too,
# with Ubuntu's own Qt there). Each library is built or unpacked from its
# official source, so the same versions land on every Ubuntu release.
#
#   Qt 5.12.3 + Qt Creator      ~/Qt5.12.3/5.12.3/gcc_64, Qt Creator from Ubuntu
#   OpenCV                      /usr/local      (built from source)
#   ONNX Runtime                <project>/third_party/onnxruntime-<ver>/lib/<cpu>
#   OpenVINO                    /opt/intel/openvino_<ver>
#   ZXing-C++, zbar, libdmtx    /usr/local      (built from source)
#
# A library already present at exactly the pinned version is skipped, so the
# script can be run again safely (e.g. after a network failure).
#
# Options:
#   --yes            do not ask before replacing a different OpenCV in /usr/local
#   --cpu            use the CPU ONNX Runtime even when an NVIDIA GPU is present
#   --gpu            install the GPU ONNX Runtime + CUDA even if no GPU is detected
#   --skip-build     install the libraries only; do not build the project
#   --jobs N         parallel compile jobs (default: number of CPUs, max 8 if RAM is low)
#   -h, --help       this text
# =============================================================================
set -uo pipefail

HERE="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"
PROJECT="$(dirname "$HERE")"
# shellcheck source=versions.env
. "$HERE/versions.env"

YES=0; SKIP_BUILD=0; JOBS=""; ORT_MODE=auto
while [ $# -gt 0 ]; do
    case "$1" in
        --yes|-y) YES=1 ;;
        --skip-build) SKIP_BUILD=1 ;;
        --cpu) ORT_MODE=cpu ;;
        --gpu) ORT_MODE=gpu ;;
        --jobs) shift; JOBS="${1:-}" ;;
        -h|--help) sed -n '2,31p' "$0"; exit 0 ;;
        *) echo "Unknown option: $1 (try --help)"; exit 2 ;;
    esac
    shift
done

CACHE="${VIW_CACHE:-$HOME/.cache/vision-inspection-installer}"
SRC="$CACHE/src"; VENV="$CACHE/venv"
LOG="$PROJECT/install.log"
mkdir -p "$SRC" || { echo "cannot create $SRC"; exit 1; }
exec > >(tee -a "$LOG") 2>&1

green(){ printf '\033[32m%s\033[0m\n' "$*"; }
yellow(){ printf '\033[33m%s\033[0m\n' "$*"; }
red(){ printf '\033[31m%s\033[0m\n' "$*"; }
STEP=0; STEPS=10
step(){ STEP=$((STEP+1)); printf '\n\033[1m== %s/%s  %s\033[0m\n' "$STEP" "$STEPS" "$*"; }
die(){ red "ERROR: $*"; red "Full log: $LOG"; exit 1; }
# Download $1 to $2 (resumes; retries).
fetch(){
    [ -s "$2" ] && return 0
    echo "  downloading $(basename "$2") ..."
    # A large download can stop part-way; resume it a few times before giving up.
    local i
    for i in 1 2 3 4 5 6; do
        curl -fL --retry 4 --retry-delay 3 -C - -o "$2.part" "$1" && { mv "$2.part" "$2"; return 0; }
        echo "  (download interrupted - resuming, attempt $((i+1)))"; sleep 3
    done
    rm -f "$2.part"; return 1
}
# fetch, then check the file's SHA-512 (base64, as NuGet publishes it);
# a damaged file is deleted and fetched once more.
fetch_verified(){   # url file sha512-base64
    local n
    for n in 1 2; do
        fetch "$1" "$2" || return 1
        [ "$(openssl dgst -sha512 -binary "$2" 2>/dev/null | base64 -w0)" = "$3" ] && { green "  checksum OK (matches NuGet's published SHA-512)"; return 0; }
        yellow "  checksum mismatch - downloading again"; rm -f "$2"
    done
    return 1
}
have_pc(){ pkg-config --exists "$1" 2>/dev/null && [ "$(pkg-config --modversion "$1" 2>/dev/null)" = "$2" ]; }

echo "Vision Inspection Wizard - dependency installer ($(date))"
echo "Project: $PROJECT"

# -- 1. system ------------------------------------------------------------------
step "System"
ARCH="$(uname -m)"
case "$ARCH" in x86_64|aarch64) ;; *) die "CPU $ARCH is not supported (x86_64 or aarch64 only)";; esac
[ -r /etc/os-release ] && . /etc/os-release
OS_ID="${ID:-unknown}"; OS_VER="${VERSION_ID:-0}"
echo "System: ${PRETTY_NAME:-unknown} ($ARCH)"
command -v apt-get >/dev/null || die "this installer needs an apt-based system (Ubuntu or Debian)"
GLIBC="$(ldd --version 2>/dev/null | head -1 | grep -oE '[0-9]+\.[0-9]+$')"
echo "glibc: $GLIBC"
# OpenVINO 2024 and the C++20 compiler ZXing needs start at Ubuntu 20.04 (glibc 2.31).
if [ "$(printf '%s\n2.31\n' "$GLIBC" | sort -V | head -1)" != "2.31" ]; then
    die "this system is too old (glibc $GLIBC). Use Ubuntu 20.04 or newer."
fi
# OpenVINO archive matching this system: ubuntu20 / ubuntu22 / ubuntu24 builds.
OV_OS=ubuntu20
if [ "$(printf '%s\n2.35\n' "$GLIBC" | sort -V | head -1)" = "2.35" ]; then OV_OS=ubuntu22; fi
if [ "$(printf '%s\n2.39\n' "$GLIBC" | sort -V | head -1)" = "2.39" ]; then OV_OS=ubuntu24; fi
[ "$ARCH" = aarch64 ] && OV_OS=ubuntu20    # Intel ships arm64 only as the ubuntu20 build
FREE_GB=$(( $(df -Pk "$CACHE" | awk 'NR==2{print $4}') / 1024 / 1024 ))
echo "Free disk space for the build: ${FREE_GB} GB"
[ "$FREE_GB" -ge 8 ] || die "at least 8 GB of free disk space is needed (OpenCV is compiled); free some space and run again"
if [ -z "$JOBS" ]; then
    JOBS="$(nproc 2>/dev/null || echo 2)"
    MEM_GB=$(( $(awk '/MemTotal/{print $2}' /proc/meminfo) / 1024 / 1024 ))
    # ~1.5 GB per compile job keeps a small PC from running out of memory.
    MAXJ=$(( MEM_GB * 2 / 3 )); [ "$MAXJ" -lt 1 ] && MAXJ=1
    [ "$JOBS" -gt "$MAXJ" ] && JOBS="$MAXJ"
fi
echo "Compile jobs: $JOBS"
echo
echo "Administrator rights are needed to install packages and libraries."
sudo -v || die "sudo is needed"
# Keep sudo alive while the long builds run.
( while true; do sudo -n true; sleep 50; kill -0 "$$" 2>/dev/null || exit; done ) 2>/dev/null &
SUDO_KEEPALIVE=$!
trap 'kill $SUDO_KEEPALIVE 2>/dev/null' EXIT

# -- 2. Ubuntu packages -----------------------------------------------------------
step "Build tools (apt)"
PKGS=(build-essential pkg-config git curl ca-certificates unzip tar xz-utils openssl pciutils
      python3 python3-venv python3-pip
      autoconf automake libtool gettext autopoint
      libgl1-mesa-dev libegl1 libfontconfig1 libfreetype6 libdbus-1-3
      libxkbcommon-x11-0 libxcb-icccm4 libxcb-image0 libxcb-keysyms1 libxcb-randr0
      libxcb-render-util0 libxcb-shape0 libxcb-xfixes0 libxcb-xinerama0 libxcb-xkb1
      qtcreator)
# ZXing-C++ 3.1 needs C++20 as GCC 11+ has it ("using enum"). Ubuntu 22.04 and
# newer have it; 20.04's default is GCC 9, so there GCC 12 comes from Ubuntu's
# official toolchain PPA (ubuntu-toolchain-r/test).
GCC_MAJOR="$(gcc -dumpversion 2>/dev/null | cut -d. -f1)"; GCC_MAJOR="${GCC_MAJOR:-0}"
NEED_GCC12=0
if [ "$GCC_MAJOR" -lt 11 ]; then
    NEED_GCC12=1
    if ! apt-cache show g++-12 >/dev/null 2>&1; then
        echo "  adding Ubuntu's toolchain PPA for GCC 12 (this system has GCC $GCC_MAJOR)"
        sudo apt-get update && sudo apt-get install -y software-properties-common \
            && sudo add-apt-repository -y ppa:ubuntu-toolchain-r/test \
            || die "could not add the toolchain PPA (needed for GCC 12)"
    fi
    PKGS+=(gcc-12 g++-12)
fi
# Some names differ between releases; install only those this release knows.
AVAILABLE=()
sudo apt-get update || die "apt-get update failed - check the internet connection"
for p in "${PKGS[@]}"; do
    if apt-cache show "$p" >/dev/null 2>&1; then AVAILABLE+=("$p"); else yellow "  (not in this release, skipped: $p)"; fi
done
sudo DEBIAN_FRONTEND=noninteractive apt-get install -y "${AVAILABLE[@]}" || die "apt-get install failed"
CC20=gcc; CXX20=g++
[ $NEED_GCC12 -eq 1 ] && { CC20=gcc-12; CXX20=g++-12; }
command -v "$CXX20" >/dev/null || die "$CXX20 is missing (needed to build ZXing-C++)"
green "Build tools installed (C++20 compiler for ZXing: $CXX20)"

# Pinned CMake + aqtinstall in a private Python environment.
if [ ! -x "$VENV/bin/python" ]; then
    python3 -m venv "$VENV" || die "cannot create a Python environment ($VENV)"
fi
"$VENV/bin/python" -m pip install -q --upgrade pip >/dev/null 2>&1
"$VENV/bin/python" -m pip install -q "cmake==$CMAKE_VERSION" "aqtinstall==$AQT_VERSION" \
    || die "could not install cmake $CMAKE_VERSION / aqtinstall $AQT_VERSION with pip"
CMAKE="$VENV/bin/cmake"
green "CMake $("$CMAKE" --version | head -1 | awk '{print $3}'), aqtinstall $AQT_VERSION"

# -- 3. Qt -----------------------------------------------------------------------
step "Qt $QT_VERSION"
QT_ROOT="$HOME/Qt$QT_VERSION"
QMAKE="$QT_ROOT/$QT_VERSION/gcc_64/bin/qmake"
if [ "$ARCH" = x86_64 ]; then
    if [ -x "$QMAKE" ] && [ "$("$QMAKE" -query QT_VERSION 2>/dev/null)" = "$QT_VERSION" ]; then
        green "Qt $QT_VERSION already installed ($QT_ROOT)"
    else
        ( cd "$CACHE" && "$VENV/bin/aqt" install-qt linux desktop "$QT_VERSION" gcc_64 -O "$QT_ROOT" ) \
            || die "Qt $QT_VERSION download failed"
        [ -x "$QMAKE" ] || die "Qt was downloaded but $QMAKE is missing"
        green "Qt $QT_VERSION installed in $QT_ROOT"
    fi
else
    # Qt does not publish Qt 5.12 binaries for ARM Linux: use Ubuntu's Qt 5.
    sudo apt-get install -y qtbase5-dev qt5-qmake || die "could not install Qt 5"
    QMAKE="$(command -v qmake)"
    yellow "ARM board: using Ubuntu's Qt $("$QMAKE" -query QT_VERSION) (Qt publishes no $QT_VERSION build for ARM)"
fi

# -- 4. OpenCV --------------------------------------------------------------------
step "OpenCV $OPENCV_VERSION"
export PKG_CONFIG_PATH="/usr/local/lib/pkgconfig:/usr/local/lib/$ARCH-linux-gnu/pkgconfig${PKG_CONFIG_PATH:+:$PKG_CONFIG_PATH}"
if have_pc opencv4 "$OPENCV_VERSION" && [ -e "/usr/local/lib/libopencv_core.so.$OPENCV_VERSION" ]; then
    green "OpenCV $OPENCV_VERSION already installed"
else
    if [ -n "$(ls /usr/local/lib/libopencv_core.so.* 2>/dev/null)" ] && [ $YES -eq 0 ]; then
        yellow "Another OpenCV is installed in /usr/local ($(pkg-config --modversion opencv4 2>/dev/null || echo unknown version))."
        read -r -p "Install OpenCV $OPENCV_VERSION over it? [y/N] " a
        [[ "$a" =~ ^[Yy] ]] || die "stopped: OpenCV $OPENCV_VERSION is required"
    fi
    T="$SRC/opencv-$OPENCV_VERSION.tar.gz"
    fetch "https://github.com/opencv/opencv/archive/refs/tags/$OPENCV_VERSION.tar.gz" "$T" || die "OpenCV download failed"
    rm -rf "$SRC/opencv-$OPENCV_VERSION" "$SRC/opencv-build"
    tar -xzf "$T" -C "$SRC" || die "cannot unpack $T"
    echo "  configuring (this and the compile take 15-40 minutes)..."
    # Only the modules the project uses; image codecs built in so no system
    # image libraries (and their versions) are involved. No CUDA, no GUI backend.
    "$CMAKE" -S "$SRC/opencv-$OPENCV_VERSION" -B "$SRC/opencv-build" \
        -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=/usr/local \
        -DBUILD_LIST=core,imgproc,imgcodecs,features2d,flann,calib3d,dnn,objdetect,photo,video,videoio,highgui,ml \
        -DOPENCV_GENERATE_PKGCONFIG=ON \
        -DBUILD_TESTS=OFF -DBUILD_PERF_TESTS=OFF -DBUILD_EXAMPLES=OFF -DBUILD_opencv_apps=OFF \
        -DBUILD_JAVA=OFF -DBUILD_opencv_python2=OFF -DBUILD_opencv_python3=OFF -DBUILD_DOCS=OFF \
        -DWITH_CUDA=OFF -DWITH_QT=OFF -DWITH_GTK=OFF -DWITH_FFMPEG=OFF -DWITH_GSTREAMER=OFF \
        -DWITH_OPENEXR=OFF -DWITH_1394=OFF \
        -DBUILD_ZLIB=ON -DBUILD_PNG=ON -DBUILD_JPEG=ON -DBUILD_TIFF=ON -DBUILD_WEBP=ON -DBUILD_OPENJPEG=ON \
        -DBUILD_PROTOBUF=ON > "$SRC/opencv-cmake.log" 2>&1 \
        || { tail -30 "$SRC/opencv-cmake.log"; die "OpenCV configure failed ($SRC/opencv-cmake.log)"; }
    "$CMAKE" --build "$SRC/opencv-build" -j "$JOBS" > "$SRC/opencv-build.log" 2>&1 \
        || { grep -m20 -E 'error' "$SRC/opencv-build.log"; die "OpenCV build failed ($SRC/opencv-build.log)"; }
    sudo "$CMAKE" --install "$SRC/opencv-build" > /dev/null || die "OpenCV install failed"
    sudo ldconfig
    rm -rf "$SRC/opencv-build" "$SRC/opencv-$OPENCV_VERSION"
    have_pc opencv4 "$OPENCV_VERSION" || die "OpenCV installed but pkg-config does not report $OPENCV_VERSION"
    green "OpenCV $OPENCV_VERSION installed in /usr/local"
fi

# -- 5. ONNX Runtime (GPU or CPU) -----------------------------------------------------
# The OCR Tool and the Deep Learning features try CUDA first and fall back to
# the CPU by themselves; this step decides which ONNX Runtime they get.
ORT_DIR="$PROJECT/third_party/onnxruntime-$ORT_VERSION"
ORT_LIB="$ORT_DIR/lib/$ARCH/libonnxruntime.so.$ORT_VERSION"
USE_GPU=0; GPU_NAME=""
if [ "$ORT_MODE" != cpu ] && [ "$ARCH" = x86_64 ]; then
    if command -v nvidia-smi >/dev/null && nvidia-smi -L >/dev/null 2>&1; then
        GPU_NAME="$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1)"
        DRV="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1)"
        if [ "${DRV%%.*}" -ge "$ORT_GPU_MIN_DRIVER" ] 2>/dev/null; then USE_GPU=1
        else yellow "NVIDIA GPU $GPU_NAME found, but driver $DRV is older than $ORT_GPU_MIN_DRIVER - using the CPU. Update the NVIDIA driver and run again for GPU."; fi
    elif [ "$ORT_MODE" = gpu ]; then
        USE_GPU=1; yellow "--gpu given but no working NVIDIA driver detected - installing the GPU runtime anyway"
    elif lspci 2>/dev/null | grep -qi 'nvidia'; then
        yellow "An NVIDIA card is present but its driver is not working (nvidia-smi fails) - using the CPU."
        yellow "Install the NVIDIA driver (Software & Updates -> Additional Drivers), reboot, and run this installer again for GPU."
    fi
fi
[ "$ORT_MODE" = gpu ] && [ "$ARCH" = x86_64 ] && USE_GPU=1

if [ $USE_GPU -eq 1 ]; then
    step "ONNX Runtime $ORT_GPU_VERSION GPU (CUDA 12.8, cuDNN 9.10.2) - ${GPU_NAME:-NVIDIA GPU}"
    # CUDA runtime libraries + cuDNN, exact versions, from NVIDIA's repository.
    case "$OV_OS" in ubuntu20) NV_REPO=ubuntu2004 ;; ubuntu22) NV_REPO=ubuntu2204 ;; *) NV_REPO=ubuntu2404 ;; esac
    if ! dpkg -s cuda-keyring >/dev/null 2>&1; then
        K="$SRC/cuda-keyring_1.1-1_all.deb"
        fetch "https://developer.download.nvidia.com/compute/cuda/repos/$NV_REPO/x86_64/cuda-keyring_1.1-1_all.deb" "$K" \
            || die "could not download NVIDIA's repository key"
        sudo dpkg -i "$K" >/dev/null || die "could not add NVIDIA's CUDA repository"
        sudo apt-get update >/dev/null || die "apt-get update failed after adding NVIDIA's repository"
    fi
    # shellcheck disable=SC2086
    sudo DEBIAN_FRONTEND=noninteractive apt-get install -y --allow-downgrades $CUDA_PACKAGES \
        || die "could not install the CUDA 12.8 / cuDNN 9.10.2 libraries"
    # Keep these exact versions: an automatic update must not change them.
    # shellcheck disable=SC2086
    sudo apt-mark hold $(for p in $CUDA_PACKAGES; do echo "${p%%=*}"; done) >/dev/null
    echo "$CUDA_LIB_DIR" | sudo tee /etc/ld.so.conf.d/vision-inspection-cuda.conf >/dev/null
    sudo ldconfig
    green "CUDA 12.8 runtime libraries and cuDNN 9.10.2 installed"

    # ONNX Runtime GPU into /usr/local, as on the development PC. The project's
    # build finds it there when the bundled CPU copy is absent, so that copy is
    # left out for this CPU type.
    if [ -f "/usr/local/lib/libonnxruntime.so.$ORT_GPU_VERSION" ] && [ -f /usr/local/lib/libonnxruntime_providers_cuda.so ]; then
        green "ONNX Runtime $ORT_GPU_VERSION GPU already installed (/usr/local/lib)"
    else
        N="$SRC/microsoft.ml.onnxruntime.gpu.linux.$ORT_GPU_VERSION.nupkg"
        fetch_verified "https://api.nuget.org/v3-flatcontainer/microsoft.ml.onnxruntime.gpu.linux/$ORT_GPU_VERSION/microsoft.ml.onnxruntime.gpu.linux.$ORT_GPU_VERSION.nupkg" \
            "$N" "$ORT_GPU_NUPKG_SHA512" || die "ONNX Runtime GPU download failed (or its checksum does not match)"
        G="$SRC/ort-gpu"; rm -rf "$G"; mkdir -p "$G"
        unzip -o -j -q "$N" 'runtimes/linux-x64/native/*.so' -d "$G" || die "cannot unpack ONNX Runtime GPU"
        sudo install -m 755 "$G/libonnxruntime.so" "/usr/local/lib/libonnxruntime.so.$ORT_GPU_VERSION" || die "cannot install ONNX Runtime GPU"
        for f in "$G"/libonnxruntime_providers_*.so; do sudo install -m 755 "$f" /usr/local/lib/ || die "cannot install $f"; done
        sudo ln -sf "libonnxruntime.so.$ORT_GPU_VERSION" /usr/local/lib/libonnxruntime.so.1
        sudo ln -sf "libonnxruntime.so.$ORT_GPU_VERSION" /usr/local/lib/libonnxruntime.so
        rm -rf "$G"
        green "ONNX Runtime $ORT_GPU_VERSION GPU (official Microsoft build) -> /usr/local/lib"
    fi
    # The project's ONNX Runtime headers (the API the code is written against).
    sudo cp -f "$ORT_DIR"/include/*.h /usr/local/include/ || die "cannot install ONNX Runtime headers"
    rm -f "$ORT_DIR/lib/$ARCH/libonnxruntime.so.$ORT_VERSION"
    sudo ldconfig
    miss="$(ldd /usr/local/lib/libonnxruntime_providers_cuda.so 2>/dev/null | grep 'not found' || true)"
    [ -z "$miss" ] || { echo "$miss"; die "the GPU ONNX Runtime is missing the CUDA libraries above"; }
    green "  all CUDA libraries the GPU ONNX Runtime needs are found"
    ORT_DONE="$ORT_GPU_VERSION GPU"
else
    step "ONNX Runtime $ORT_VERSION (CPU)"
    if [ -f "$ORT_LIB" ]; then
        green "ONNX Runtime $ORT_VERSION already in the project ($ORT_LIB)"
    else
        N="$SRC/microsoft.ml.onnxruntime.$ORT_VERSION.nupkg"
        fetch_verified "https://api.nuget.org/v3-flatcontainer/microsoft.ml.onnxruntime/$ORT_VERSION/microsoft.ml.onnxruntime.$ORT_VERSION.nupkg" \
            "$N" "$ORT_NUPKG_SHA512" || die "ONNX Runtime download failed (or its checksum does not match)"
        mkdir -p "$ORT_DIR/lib/x86_64" "$ORT_DIR/lib/aarch64"
        unzip -p "$N" runtimes/linux-x64/native/libonnxruntime.so > "$ORT_DIR/lib/x86_64/libonnxruntime.so.$ORT_VERSION" || die "cannot unpack ONNX Runtime"
        unzip -p "$N" runtimes/linux-arm64/native/libonnxruntime.so > "$ORT_DIR/lib/aarch64/libonnxruntime.so.$ORT_VERSION" || die "cannot unpack ONNX Runtime"
        if [ ! -f "$ORT_DIR/include/onnxruntime_cxx_api.h" ]; then
            mkdir -p "$ORT_DIR/include"
            unzip -o -j -q "$N" 'build/native/include/*' -d "$ORT_DIR/include" || die "cannot unpack ONNX Runtime headers"
        fi
        green "ONNX Runtime $ORT_VERSION (CPU, official Microsoft build) -> $ORT_DIR"
    fi
    ORT_DONE="$ORT_VERSION CPU"
fi

# -- 6. OpenVINO ---------------------------------------------------------------------
step "OpenVINO $OPENVINO_VERSION"
OV_ROOT="/opt/intel/openvino_$OPENVINO_VERSION"
if [ -f "$OV_ROOT/runtime/include/openvino/openvino.hpp" ]; then
    green "OpenVINO $OPENVINO_VERSION already installed ($OV_ROOT)"
else
    OV_ARCH=x86_64; [ "$ARCH" = aarch64 ] && OV_ARCH=arm64
    OV_NAME="l_openvino_toolkit_${OV_OS}_${OPENVINO_BUILD}_${OV_ARCH}"
    MAJMIN="${OPENVINO_VERSION%.*}"
    T="$SRC/$OV_NAME.tgz"
    fetch "https://storage.openvinotoolkit.org/repositories/openvino/packages/$MAJMIN/linux/$OV_NAME.tgz" "$T" \
        || die "OpenVINO download failed"
    sudo mkdir -p /opt/intel && sudo tar -xzf "$T" -C /opt/intel || die "cannot unpack OpenVINO"
    sudo rm -rf "$OV_ROOT" && sudo mv "/opt/intel/$OV_NAME" "$OV_ROOT" || die "cannot install OpenVINO into $OV_ROOT"
    if [ -x "$OV_ROOT/install_dependencies/install_openvino_dependencies.sh" ]; then
        sudo -E "$OV_ROOT/install_dependencies/install_openvino_dependencies.sh" -y >/dev/null 2>&1 \
            || yellow "  note: OpenVINO's own dependency script reported a problem (the runtime usually still works)"
    fi
    green "OpenVINO $OPENVINO_VERSION ($OV_OS build) -> $OV_ROOT"
fi

# -- 7. Code Detection libraries -------------------------------------------------------
step "Code Detection: zbar $ZBAR_VERSION, libdmtx $LIBDMTX_VERSION, ZXing-C++ $ZXING_VERSION"
autotools_build(){   # name version url configure-args...
    local name="$1" ver="$2" url="$3"; shift 3
    local T="$SRC/$name-$ver.tar.gz" D="$SRC/$name-src-$ver"
    fetch "$url" "$T" || die "$name download failed"
    rm -rf "$D" && mkdir -p "$D" && tar -xzf "$T" -C "$D" --strip-components=1 || die "cannot unpack $name"
    ( cd "$D" && { [ -x ./autogen.sh ] && ./autogen.sh || autoreconf -vfi; } \
        && ./configure --prefix=/usr/local "$@" && make -j"$JOBS" && sudo make install ) > "$SRC/$name-build.log" 2>&1 \
        || { tail -25 "$SRC/$name-build.log"; die "$name build failed ($SRC/$name-build.log)"; }
    rm -rf "$D"; sudo ldconfig
}
if have_pc zbar "$ZBAR_VERSION" && [ "$(pkg-config --variable=prefix zbar)" = /usr/local ]; then
    green "zbar $ZBAR_VERSION already installed"
else
    autotools_build zbar "$ZBAR_VERSION" "https://github.com/mchehab/zbar/archive/refs/tags/$ZBAR_VERSION.tar.gz" \
        --without-x --without-xshm --without-xv --without-jpeg --without-imagemagick --without-npapi \
        --without-gtk --without-python --without-qt --without-java --without-dbus --disable-video --disable-doc
    green "zbar $ZBAR_VERSION installed"
fi
if have_pc libdmtx "$LIBDMTX_VERSION" && [ "$(pkg-config --variable=prefix libdmtx)" = /usr/local ]; then
    green "libdmtx $LIBDMTX_VERSION already installed"
else
    autotools_build libdmtx "$LIBDMTX_VERSION" "https://github.com/dmtx/libdmtx/archive/refs/tags/v$LIBDMTX_VERSION.tar.gz"
    green "libdmtx $LIBDMTX_VERSION installed"
fi
if have_pc zxing "$ZXING_VERSION"; then
    green "ZXing-C++ $ZXING_VERSION already installed"
else
    T="$SRC/zxing-cpp-$ZXING_VERSION.tar.gz"; D="$SRC/zxing-cpp-$ZXING_VERSION"
    fetch "https://github.com/zxing-cpp/zxing-cpp/archive/refs/tags/v$ZXING_VERSION.tar.gz" "$T" || die "ZXing-C++ download failed"
    rm -rf "$D" "$D-build" && tar -xzf "$T" -C "$SRC" || die "cannot unpack ZXing-C++"
    { CC="$CC20" CXX="$CXX20" "$CMAKE" -S "$D" -B "$D-build" -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=/usr/local \
          -DBUILD_SHARED_LIBS=ON -DZXING_WRITERS=OFF -DZXING_EXAMPLES=OFF -DZXING_UNIT_TESTS=OFF -DZXING_BLACKBOX_TESTS=OFF \
          -DZXING_PYTHON_MODULE=OFF -DZXING_C_API=OFF \
      && "$CMAKE" --build "$D-build" -j "$JOBS" && sudo "$CMAKE" --install "$D-build"; } > "$SRC/zxing-build.log" 2>&1 \
        || { tail -25 "$SRC/zxing-build.log"; die "ZXing-C++ build failed ($SRC/zxing-build.log)"; }
    rm -rf "$D" "$D-build"; sudo ldconfig
    have_pc zxing "$ZXING_VERSION" || die "ZXing-C++ installed but pkg-config does not report $ZXING_VERSION"
    green "ZXing-C++ $ZXING_VERSION installed"
fi

# -- 8. check ---------------------------------------------------------------------------
step "Check installed versions"
ok=1
chk(){ if [ "$2" = "$3" ]; then green "  $1 $2"; else red "  $1: found '${2:-none}', expected $3"; ok=0; fi; }
[ "$ARCH" = x86_64 ] && chk "Qt" "$("$QMAKE" -query QT_VERSION 2>/dev/null)" "$QT_VERSION"
chk "OpenCV" "$(pkg-config --modversion opencv4 2>/dev/null)" "$OPENCV_VERSION"
if [ $USE_GPU -eq 1 ]; then
    chk "ONNX Runtime GPU" "$([ -f "/usr/local/lib/libonnxruntime.so.$ORT_GPU_VERSION" ] && echo "$ORT_GPU_VERSION")" "$ORT_GPU_VERSION"
    chk "cuDNN" "$(dpkg-query -W -f='${Version}' libcudnn9-cuda-12 2>/dev/null)" "9.10.2.21-1"
else
    chk "ONNX Runtime" "$([ -f "$ORT_LIB" ] && echo "$ORT_VERSION")" "$ORT_VERSION"
fi
chk "OpenVINO" "$([ -f "$OV_ROOT/runtime/include/openvino/openvino.hpp" ] && echo "$OPENVINO_VERSION")" "$OPENVINO_VERSION"
chk "ZXing-C++" "$(pkg-config --modversion zxing 2>/dev/null)" "$ZXING_VERSION"
chk "zbar" "$(pkg-config --modversion zbar 2>/dev/null)" "$ZBAR_VERSION"
chk "libdmtx" "$(pkg-config --modversion libdmtx 2>/dev/null)" "$LIBDMTX_VERSION"
[ $ok -eq 1 ] || die "some libraries are not at the expected version (see above)"

# -- 9. Qt Creator -----------------------------------------------------------------------
step "Qt Creator"
command -v qtcreator >/dev/null || die "Qt Creator is missing (apt package qtcreator)"
# Qt Creator finds a qmake on its PATH by itself and makes a kit from it, so it
# is started with Qt $QT_VERSION first on the PATH. Works with every Qt Creator
# version, without editing its settings files.
QT_BIN="$(dirname "$QMAKE")"
cat > "$PROJECT/open_in_qtcreator.sh" <<EOF
#!/usr/bin/env bash
# Open Vision Inspection Wizard in Qt Creator with Qt $QT_VERSION (written by the installer).
export PATH="$QT_BIN:/usr/local/bin:\$PATH"
export PKG_CONFIG_PATH="/usr/local/lib/pkgconfig:/usr/local/lib/$ARCH-linux-gnu/pkgconfig\${PKG_CONFIG_PATH:+:\$PKG_CONFIG_PATH}"
exec qtcreator "$PROJECT/VisionInspectionWizard.pro" "\$@"
EOF
chmod +x "$PROJECT/open_in_qtcreator.sh"
APPS="$HOME/.local/share/applications"; mkdir -p "$APPS"
cat > "$APPS/vision-inspection-wizard-qtcreator.desktop" <<EOF
[Desktop Entry]
Type=Application
Name=Vision Inspection Wizard (Qt Creator)
Comment=Open the Vision Inspection Wizard project in Qt Creator with Qt $QT_VERSION
Exec="$PROJECT/open_in_qtcreator.sh"
Icon=QtProject-qtcreator
Terminal=false
Categories=Development;IDE;
EOF
green "Qt Creator $(qtcreator -version 2>&1 | grep -m1 -oE 'Qt Creator [0-9.]+' | awk '{print $3}')"
green "  Open the project with:  $PROJECT/open_in_qtcreator.sh"
green "  or from the applications menu: Vision Inspection Wizard (Qt Creator)"

# -- 10. build ----------------------------------------------------------------------------
step "Build the project"
if [ $SKIP_BUILD -eq 1 ]; then
    yellow "Skipped (--skip-build). Run ./setup.sh to build."
else
    QMAKE="$QMAKE" bash "$PROJECT/setup.sh" --no-apt || die "the project build failed (see above)"
fi

echo
green "All done."
echo "  ONNX Runtime:           ${ORT_DONE:-?} (OCR Tool and Deep Learning)"
echo "  Start the program:      $PROJECT/run.sh"
echo "  Work on it in Qt Creator: $PROJECT/open_in_qtcreator.sh"
echo "  Install log:            $LOG"
