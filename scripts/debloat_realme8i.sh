#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ADB="$PROJECT_DIR/tools/platform-tools/adb"
BENCH_DIR="$PROJECT_DIR/bench"
mkdir -p "$BENCH_DIR"

echo "=== [1/4] Saving pre-debloat snapshot ==="
"$ADB" shell "pm list packages --user 0 | sort" > "$BENCH_DIR/packages_before.txt"
"$ADB" shell "cat /proc/meminfo" > "$BENCH_DIR/meminfo_before.txt"

PKGS="
com.applovin.array.apphub.vincere
com.glance.internet
com.heytap.pictorial
com.opos.cs
com.oplus.commercial
com.oplus.stdid
com.daemon.shelper
com.king.candycrushsaga
com.booking
in.mohalla.video
com.eterno
com.eterno.shortvideos
com.finshell.fin
com.amazon.avod.thirdpartyclient
com.os.docvault
com.redteamobile.roaming
com.snapchat.android
com.linkedin.android
com.facebook.katana
com.facebook.appmanager
com.facebook.services
com.facebook.system
com.heytap.market
com.heytap.market.overlay
com.heytap.browser
com.heytap.music
com.heytap.cloud
com.heytap.mcs
com.heytap.colorfulengine
com.heytap.accessory
com.heytap.usercenter
com.oplus.ocloud
com.oplus.themestore
com.oplus.pay
com.realmestore.app
com.realmecomm.app
com.realme.link
com.realme.movieshot
com.oppo.quicksearchbox
com.oplus.statistics.rom
com.oplus.onetrace
com.oplus.olc
com.oplus.logkit
com.oplus.crashbox
com.debug.loggerui
com.oplus.obrain
com.oplus.deepthinker
com.oplus.games
com.oplus.cosa
com.coloros.assistantscreen
com.coloros.smartsidebar
com.coloros.securepay
com.coloros.childrenspace
com.coloros.karaoke
com.coloros.operationManual
com.coloros.oshare
com.coloros.scenemode
com.coloros.systemclone
com.coloros.video
com.coloros.floatassistant
com.oneplus.brickmode
com.google.android.apps.podcasts
com.google.android.apps.magazines
com.google.android.apps.subscriptions.red
com.google.android.videos
com.google.android.apps.tachyon
com.google.android.apps.youtube.music
com.google.android.apps.chromecast.app
com.google.android.apps.docs
com.google.android.keep
com.google.android.projection.gearhead
com.google.android.apps.wellbeing
com.realme.wellbeing
com.google.android.apps.nbu.paisa.user
com.google.android.apps.nbu.files
com.google.android.feedback
com.google.ar.lens
com.google.android.ondevicepersonalization.services
com.google.android.federatedcompute
com.google.android.gms.location.history
com.google.android.gms.supervision
com.google.android.printservice.recommendation
com.google.mainline.telemetry
com.google.mainline.adservices
com.google.android.adservices.api
com.openai.chatgpt
com.coloros.backuprestore
com.coloros.note
com.coloros.onekeylockscreen
com.coloros.compass2
com.coloros.healthcheck
com.coloros.lockassistant
com.google.android.apps.googleassistant
com.android.hotwordenrollment.okgoogle
com.android.hotwordenrollment.xgoogle
com.google.android.googlequicksearchbox
com.google.android.as
com.google.android.as.oss
com.google.ar.core
com.oplus.engineermodeforflipkart
com.oplus.engineercamera
com.oplus.engineermode
com.oplus.engineernetwork
com.oplus.bttestmode
com.mediatek.engineermode
com.mediatek.atci.service
com.oplus.interconnectcollectkit
com.oplus.synergy
com.oplus.linker
com.oplus.cast
com.oplus.onet
com.oplus.postmanservice
com.oplus.qualityprotect
com.oplus.powermonitor
com.oplus.multiapp
com.oplus.melody
com.tencent.soter.soterserver
com.ses.entitlement.o2
com.android.bips
com.android.printspooler
com.android.dreams.basic
com.android.egg
com.android.wallpaper.livepicker
com.android.providers.partnerbookmarks
com.android.bookmarkprovider
com.android.email.partnerprovider
"

echo "=== [2/4] Batch-removing bloatware, adware & telemetry on device ==="
PKGS_FLAT=$(echo "$PKGS" | tr '\n' ' ')
"$ADB" shell "
removed=0
skipped=0
for pkg in $PKGS_FLAT; do
    res=\$(pm uninstall --user 0 \$pkg 2>&1)
    if echo \"\$res\" | grep -q 'Success'; then
        echo \"REMOVED:\$pkg\"
        removed=\$((removed + 1))
    else
        res2=\$(pm disable-user --user 0 \$pkg 2>&1)
        if echo \"\$res2\" | grep -q 'disabled-user'; then
            echo \"DISABLED:\$pkg\"
            removed=\$((removed + 1))
        else
            echo \"SKIP:\$pkg (\$res)\"
            skipped=\$((skipped + 1))
        fi
    fi
done
echo \"SUMMARY: removed_or_disabled=\$removed skipped=\$skipped\"
pm trim-caches 32G >/dev/null 2>&1 || true
settings put global window_animation_scale 0.5 2>/dev/null || true
settings put global transition_animation_scale 0.5 2>/dev/null || true
settings put global animator_duration_scale 0.5 2>/dev/null || true
settings put system peak_refresh_rate 120.0 2>/dev/null || true
" | tee "$BENCH_DIR/debloat_run.log"

grep -E "^(REMOVED|DISABLED):" "$BENCH_DIR/debloat_run.log" | cut -d: -f2 > "$BENCH_DIR/removed_packages.txt" || true

sleep 2
"$ADB" shell "cat /proc/meminfo" > "$BENCH_DIR/meminfo_after.txt"
"$ADB" shell "pm list packages --user 0 | sort" > "$BENCH_DIR/packages_after.txt"

echo ""
echo "=== [3/4] Before vs. After Memory Snapshot ==="
echo "--- BEFORE ---"
grep -E "MemTotal|MemFree|MemAvailable|Active\(anon\)" "$BENCH_DIR/meminfo_before.txt"
echo "--- AFTER ---"
grep -E "MemTotal|MemFree|MemAvailable|Active\(anon\)" "$BENCH_DIR/meminfo_after.txt"
echo "Packages before: $(wc -l < "$BENCH_DIR/packages_before.txt") -> Packages after: $(wc -l < "$BENCH_DIR/packages_after.txt")"
