#!/bin/bash
# Start the voice agent automatically at login.
# Choosing "Quit" from its menu stops it until next login (or until you open Voice Agent.app).
set -euo pipefail

LABEL="com.offlinevoiceagent.launcher"
PROJECT="$(cd "$(dirname "$0")/.." && pwd)"
APP="$PROJECT/Voice Agent.app"
PLIST="$HOME/Library/LaunchAgents/$LABEL.plist"

"$PROJECT/scripts/build_app.sh"
mkdir -p "$HOME/Library/LaunchAgents" "$HOME/Library/Logs"

# Launch through `open` so macOS treats it as "Voice Agent" (and asks for the mic in its name).
cat > "$PLIST" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key><string>$LABEL</string>
  <key>ProgramArguments</key>
  <array>
    <string>/usr/bin/open</string>
    <string>$APP</string>
  </array>
  <key>RunAtLoad</key><true/>
</dict>
</plist>
EOF

launchctl bootout "gui/$(id -u)/$LABEL" 2>/dev/null || true
launchctl bootstrap "gui/$(id -u)" "$PLIST"
echo "Installed. The 🎙 icon appears in a few seconds and at every login."
echo "Log: $HOME/Library/Logs/offline-voice-agent.log"
