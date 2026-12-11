#!/bin/bash

set -e
cd "$(dirname "$0")/.."

SRC="mod/beampilot"
LUA="$SRC/lua/ge/extensions/beampilot.lua"

DEST=$(ls -d ~/Library/Application\ Support/CrossOver/Bottles/*/drive_c/users/*/AppData/Local/BeamNG/BeamNG.drive/current/mods/unpacked 2>/dev/null | head -1)
if [ -z "$DEST" ]; then
  DEST=$(ls -d ~/Library/Application\ Support/CrossOver/Bottles/*/drive_c/users/*/AppData/Local/BeamNG/BeamNG.drive/current/mods 2>/dev/null | head -1)/unpacked
  mkdir -p "$DEST"
fi

if command -v luac >/dev/null 2>&1; then
  if ! luac -p "$LUA"; then
    echo ""
    echo "REFUSING TO INSTALL - the Lua above has a syntax error."
    echo "BeamNG would just say 'extension unavailable' and tell you nothing."
    exit 1
  fi
  echo "syntax OK"
else
  echo "WARNING: luac not found, skipping the syntax check."
  echo "         install it with:  brew install lua"
fi

rm -rf "$DEST/beampilot" "$DEST/beamfsd"
cp -R "$SRC" "$DEST/"
echo "installed -> $DEST/beampilot"
echo ""
echo "Now in the BeamNG console (~ key):   extensions.reload('beampilot')"
