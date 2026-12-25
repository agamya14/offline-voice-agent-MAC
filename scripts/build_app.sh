#!/bin/bash
# Wrap app.py in a tiny "Voice Agent.app" bundle.
#
# Why: macOS grants microphone / app-control permission per app, and only to apps that
# declare why they need it. Python's own bundle doesn't, so when started at login it is
# silently given a silent microphone. This bundle declares both and runs our venv Python.
set -euo pipefail

PROJECT="$(cd "$(dirname "$0")/.." && pwd)"
APP="$PROJECT/Voice Agent.app"

rm -rf "$APP"
mkdir -p "$APP/Contents/MacOS"

cat > "$APP/Contents/Info.plist" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleName</key><string>Voice Agent</string>
  <key>CFBundleIdentifier</key><string>com.offlinevoiceagent.app</string>
  <key>CFBundleExecutable</key><string>voice-agent</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>CFBundleVersion</key><string>1.0</string>
  <key>LSUIElement</key><true/>
  <key>NSMicrophoneUsageDescription</key>
  <string>Voice Agent listens for your spoken commands. Audio never leaves this Mac.</string>
  <key>NSAppleEventsUsageDescription</key>
  <string>Voice Agent controls Spotify and opens or quits apps when you ask it to.</string>
</dict>
</plist>
EOF

clang -O2 -DPROJECT_DIR="\"$PROJECT\"" -o "$APP/Contents/MacOS/voice-agent" "$PROJECT/scripts/launcher.c"

# Ad-hoc signature gives macOS a stable identity to remember permissions against.
# (Strip extended attributes first; codesign refuses files carrying Finder metadata.)
xattr -cr "$APP"
codesign --force --deep -s - "$APP"
echo "Built $APP"
