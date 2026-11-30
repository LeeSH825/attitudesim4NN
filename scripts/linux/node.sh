#!/bin/sh
set -eu
unit=orbit-studio-node.service
dir="$HOME/.config/systemd/user"
case "${1:-}" in
    install-unit)
        mkdir -p "$dir"
        cp "$(dirname -- "$0")/$unit" "$dir/$unit"
        systemctl --user daemon-reload
        ;;
    uninstall-unit)
        systemctl --user disable --now "$unit"
        rm -f -- "$dir/$unit"
        systemctl --user daemon-reload
        ;;
    start|stop|restart|status)
        exec systemctl --user "$1" "$unit"
        ;;
    logs)
        exec journalctl --user -u "$unit" -n "${2:-100}"
        ;;
    *)
        echo 'node.sh {install-unit|uninstall-unit|start|stop|restart|status|logs [줄 수]}' >&2
        exit 2
        ;;
esac
