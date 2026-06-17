#!/bin/bash
# start.sh

# Start dbus
dbus-daemon --system --fork

# Start XRDP session manager
service xrdp-sesman start

# Start XRDP server
service xrdp start

# Keep container alive
sleep infinity
