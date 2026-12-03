#!/usr/bin/env bash
# =============================================================================
# Vision Inspection Wizard - installer (built @BUILD_DATE@)
#
#   bash VisionInspectionWizard-Installer-*.run              install into ~/VisionInspectionWizard
#   bash VisionInspectionWizard-Installer-*.run --target DIR install into DIR
#   bash VisionInspectionWizard-Installer-*.run --extract-only   only unpack the project
#
# Other options (--yes, --skip-build, --jobs N) are passed on to
# installer/install_dependencies.sh. Needs Ubuntu 20.04 or newer, internet,
# about 8 GB free disk space and your password (for sudo). Takes 30-60 minutes,
# most of it compiling OpenCV.
# =============================================================================
set -euo pipefail
TARGET="$HOME/VisionInspectionWizard"; EXTRACT_ONLY=0; PASS=()
while [ $# -gt 0 ]; do
    case "$1" in
        --target) shift; TARGET="${1:?--target needs a folder}" ;;
        --extract-only) EXTRACT_ONLY=1 ;;
        -h|--help) sed -n '2,13p' "$0"; exit 0 ;;
        *) PASS+=("$1") ;;
    esac
    shift
done
TARGET="$(readlink -m "$TARGET")"
SELF="$(readlink -f "$0")"
LINE=$(awk '/^__PAYLOAD_BELOW__$/{print NR+1; exit}' "$SELF")

echo "Vision Inspection Wizard installer (@BUILD_DATE@)"
echo "Checking the installer file..."
SUM="$(tail -n +"$LINE" "$SELF" | sha256sum | awk '{print $1}')"
[ "$SUM" = "@PAYLOAD_SHA256@" ] || { echo "ERROR: this installer file is damaged (incomplete download?). Get it again."; exit 1; }

if [ -e "$TARGET/VisionInspectionWizard.pro" ]; then
    echo "A project already exists in $TARGET."
    echo "Its source files will be replaced; your own files (saved inspection projects, images) are kept."
    read -r -p "Continue? [y/N] " a; [[ "$a" =~ ^[Yy] ]] || exit 1
fi
mkdir -p "$TARGET"
tail -n +"$LINE" "$SELF" | tar -xzf - -C "$TARGET" || { echo "ERROR: could not unpack into $TARGET"; exit 1; }
chmod +x "$TARGET"/setup.sh "$TARGET"/installer/*.sh 2>/dev/null || true
echo "Project unpacked into $TARGET"
[ $EXTRACT_ONLY -eq 1 ] && { echo "Next: $TARGET/installer/install_dependencies.sh"; exit 0; }
exec bash "$TARGET/installer/install_dependencies.sh" ${PASS[@]+"${PASS[@]}"}
exit 0
__PAYLOAD_BELOW__
