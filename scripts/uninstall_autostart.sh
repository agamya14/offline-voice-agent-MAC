#!/bin/bash
# Stop the voice agent and remove it from login.
for LABEL in com.offlinevoiceagent.launcher com.offlinevoiceagent.app; do
  launchctl bootout "gui/$(id -u)/$LABEL" 2>/dev/null || true
  rm -f "$HOME/Library/LaunchAgents/$LABEL.plist"
done
pkill -f "offline-voice-agent/app.py" 2>/dev/null || true
echo "Removed. The voice agent no longer starts at login."
