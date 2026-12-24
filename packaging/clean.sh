#!/bin/sh
# Installs an SDK archive on a system that has nothing but what the
# quickstart asks for, and builds with it. Run as root in a container:
#
#   docker run --rm -v "$PWD:/repo:ro" -v "$PWD/build/dist:/dist:ro" \
#     debian:12 sh /repo/packaging/clean.sh /dist
set -eu
. /etc/os-release
echo "== $PRETTY_NAME"
python=python3
case "$ID" in
  ubuntu | debian)
    apt-get update -q >/dev/null
    DEBIAN_FRONTEND=noninteractive apt-get install -qy --no-install-recommends \
      python3 gcc g++ libx11-6 >/dev/null 2>&1 ;;
  fedora)
    dnf install -qy python3 gcc gcc-c++ libX11 util-linux >/dev/null 2>&1 ;;
  rocky | almalinux | rhel)
    dnf install -qy python3.12 gcc gcc-c++ libX11 >/dev/null 2>&1
    python=python3.12 ;;
  arch)
    pacman -Syu --noconfirm --needed python gcc libx11 >/dev/null 2>&1 ;;
  *) echo "clean.sh: unknown system $ID"; exit 2 ;;
esac
ldd --version | head -n 1
useradd -m someone
cp "$1"/ent-lang-*.tar.gz "$1"/ent-lang-*.tar.gz.sha256 "$1"/install.py /home/someone/
cat > /home/someone/try.sh <<TRY
set -eu
cd
mkdir -p bin && ln -s "\$(command -v $python)" bin/python3
export PATH="\$HOME/.local/bin:\$HOME/bin:\$PATH"
python3 install.py ent-lang-*.tar.gz
ent version
ent doctor | tail -n 1
ent new hello && cd hello && ent run | tail -n 1 && cd ..
ent run --no-cache --parallel hello/main.ent | tail -n 1
ent new balls --template bounce && cd balls && ent check && ent build -o bounce && cd ..
if ldd balls/bounce | grep 'not found'; then exit 1; fi
cp -r .local/share/ent-lang/current/examples/testing tests
ent test tests | tail -n 1
TRY
chown someone /home/someone/*
su someone -c "sh /home/someone/try.sh"
echo "== $PRETTY_NAME: ok"
