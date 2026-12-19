#!/bin/bash
# The Pi's display (docs/raspi.md), on or off. No sudo: user units and the desktop's autostart of this user only.
#   bash deploy/pi/dash.sh on       the display at every start, and now
#   bash deploy/pi/dash.sh off      everything as it was before "on"
#   bash deploy/pi/dash.sh status
# "on" adds --telemetry to keipilot-server by a drop-in (its own unit file is not touched) and restarts it: not during a
# drive. ai-hat-drive's full-screen browser would cover the display, so its autostart entry is moved, unchanged, to
# ~/.config/autostart-off; "off" moves it back.
set -eu
HERE=$(cd "$(dirname "$0")" && pwd); ROOT=$(cd "$HERE/../.." && pwd)
UNITS=$HOME/.config/systemd/user; AUTO=$HOME/.config/autostart; KEPT=$HOME/.config/autostart-off
ICONS="$HOME/.local/share/applications $(xdg-user-dir DESKTOP)"          # the menu and the desktop: opens it again
SERVER=keipilot-server.service; DROP=$UNITS/$SERVER.d/10-telemetry.conf; OLD=ai-hat-drive.desktop

on() {
    command=$(sed -n 's/^ExecStart=//p' "$UNITS/$SERVER" | tail -1)     # whatever the server is: Hailo or CPU only
    [ -n "$command" ] || { echo "$UNITS/$SERVER has no ExecStart" >&2; exit 1; }
    case " $command " in *" --telemetry "*) ;; *) command="$command --telemetry";; esac
    mkdir -p "$UNITS/$SERVER.d" "$AUTO" "$KEPT"
    printf '# by deploy/pi/dash.sh on: the unit'\''s own command, with --telemetry for the display\n[Service]\nExecStart=\nExecStart=%s\n' "$command" > "$DROP"
    for f in keidash.service keidash-kiosk.service; do
        sed "s|@ROOT@|$ROOT|g; s|@PYTHON@|${command%% *}|g" "$HERE/$f" > "$UNITS/$f"
    done
    [ ! -e "$AUTO/$OLD" ] || mv "$AUTO/$OLD" "$KEPT/$OLD"
    chmod +x "$HERE/kiosk.sh"
    sed "s|@ROOT@|$ROOT|g" "$HERE/keidash.desktop" > "$AUTO/keidash.desktop"
    for d in $ICONS; do mkdir -p "$d"; cp "$AUTO/keidash.desktop" "$d/"; done
    systemctl --user daemon-reload
    systemctl --user enable keidash.service
    systemctl --user restart "$SERVER" keidash.service
    pkill -f -- "--user-data-dir=$XDG_RUNTIME_DIR/ai-hat-drive-chromium" || true        # its browser, if it is up now
    if systemctl --user show-environment | grep -q ^WAYLAND_DISPLAY=; then
        systemctl --user restart keidash-kiosk.service
    else
        echo "no desktop is up: the screen comes with the next one"
    fi
}

off() {
    systemctl --user stop keidash-kiosk.service keidash.service 2>/dev/null || true
    systemctl --user disable keidash.service 2>/dev/null || true
    rm -f "$DROP" "$UNITS/keidash.service" "$UNITS/keidash-kiosk.service" "$AUTO/keidash.desktop"
    for d in $ICONS; do rm -f "$d/keidash.desktop"; done
    rmdir "$UNITS/$SERVER.d" 2>/dev/null || true
    [ ! -e "$KEPT/$OLD" ] || mv "$KEPT/$OLD" "$AUTO/$OLD"
    rmdir "$KEPT" 2>/dev/null || true
    systemctl --user daemon-reload
    systemctl --user restart "$SERVER"
    echo "off; what was on the screen before comes back when the Pi starts again"
}

status() {
    for u in "$SERVER" keidash.service keidash-kiosk.service; do
        printf '%-24s %s\n' "$u" "$(systemctl --user is-active "$u" || true)"
    done
    [ -e "$DROP" ] && echo "telemetry on" || echo "telemetry off"
    ls "$AUTO" "$KEPT" 2>/dev/null || true
}

export XDG_RUNTIME_DIR=${XDG_RUNTIME_DIR:-/run/user/$(id -u)}
case ${1:-} in on) on; status;; off) off; status;; status) status;; *) sed -n '2,8s/^# \{0,1\}//p' "$0"; exit 2;; esac
