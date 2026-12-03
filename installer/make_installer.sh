#!/usr/bin/env bash
# =============================================================================
# Build the single-file installer you send to other people:
#
#   ./installer/make_installer.sh
#   -> dist/VisionInspectionWizard-Installer-<date>.run
#
# The .run file carries the whole project folder (source, OCR models,
# third_party headers, installer scripts) - but not build output, Qt Creator
# user settings or git data. The person who receives it runs:
#
#   bash VisionInspectionWizard-Installer-<date>.run
#
# which unpacks the project into ~/VisionInspectionWizard (or --target DIR) and
# then runs installer/install_dependencies.sh: exact library versions, build,
# Qt Creator launcher.
# =============================================================================
set -euo pipefail
HERE="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"
PROJECT="$(dirname "$HERE")"
OUT_DIR="$PROJECT/dist"
STAMP="$(date +%Y-%m-%d)"
OUT="$OUT_DIR/VisionInspectionWizard-Installer-$STAMP.run"
mkdir -p "$OUT_DIR"

TMP="$(mktemp -d)"; trap 'rm -rf "$TMP"' EXIT
echo "Packing $PROJECT ..."
tar -C "$PROJECT" -czf "$TMP/payload.tar.gz" \
    --exclude='./build' --exclude='./build-*' --exclude='./dist' --exclude='./.git' \
    --exclude='*.pro.user' --exclude='*.pro.user.*' --exclude='./install.log' --exclude='./aqtinstall.log' \
    --exclude='./run.sh' --exclude='./open_in_qtcreator.sh' \
    --exclude='./third_party/onnxruntime-*/lib/*/*.so*' \
    .
SUM="$(sha256sum "$TMP/payload.tar.gz" | awk '{print $1}')"
sed -e "s/@PAYLOAD_SHA256@/$SUM/" -e "s/@BUILD_DATE@/$STAMP/" "$HERE/installer_header.sh" > "$OUT"
cat "$TMP/payload.tar.gz" >> "$OUT"
chmod +x "$OUT"
echo "Created $OUT ($(du -h "$OUT" | cut -f1))"
echo "Send this one file. The receiver runs:  bash $(basename "$OUT")"
