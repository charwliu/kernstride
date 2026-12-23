#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
out="${KS_IOS_BUILD:-$PWD/build-ipad}"
app="$out/Probe.app"
mkdir -p "$app"
cat > "$app/Info.plist" <<'PLIST'
<?xml version="1.0" encoding="UTF-8"?>
<plist version="1.0"><dict>
<key>CFBundleIdentifier</key><string>org.kernstride.ipadttsprobe</string>
<key>CFBundleName</key><string>KS Speech</string>
<key>CFBundleExecutable</key><string>Probe</string>
<key>CFBundleVersion</key><string>1</string>
<key>CFBundleShortVersionString</key><string>1.0</string>
<key>CFBundlePackageType</key><string>APPL</string>
<key>LSRequiresIPhoneOS</key><true/>
<key>UIDeviceFamily</key><array><integer>2</integer></array>
<key>MinimumOSVersion</key><string>27.0</string>
<key>UILaunchScreen</key><dict/>
</dict></plist>
PLIST
if [[ $# -eq 0 ]]; then set -- tests/ios/Probe.swift; fi
xcrun --sdk iphoneos swiftc -sdk "$(xcrun --sdk iphoneos --show-sdk-path)" -target arm64-apple-ios27.0 \
    -module-cache-path "$out/cache" -O -parse-as-library -swift-version 6 -I packaging/ios \
    "$@" "$out/libKernStrideTTS.a" -lc++ -framework Metal -framework Foundation \
    -Xlinker -dead_strip -Xlinker -sectcreate -Xlinker __TEXT -Xlinker __muser_metal -Xlinker "$out/tts.metallib" \
    -o "$app/Probe"
