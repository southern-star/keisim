#!/bin/bash
# Started by the desktop (~/.config/autostart/keidash.desktop): hands its display to the user units, then the browser.
systemctl --user import-environment WAYLAND_DISPLAY DISPLAY XDG_CURRENT_DESKTOP XDG_SESSION_TYPE
exec systemctl --user restart keidash-kiosk.service
