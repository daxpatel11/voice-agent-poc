#!/usr/bin/env bash
# Run locally on a corporate network that uses a proxy with TLS inspection.
# The browser goes through the system PAC file; Python doesn't, so the server needs an explicit
# proxy and the macOS keychain's root certificates (which include the corporate inspection CA).
# Usage: CORP_PROXY=http://proxy.example.com:8080 scripts/run-behind-proxy.sh
set -euo pipefail
cd "$(dirname "$0")/.."
: "${CORP_PROXY:?Set CORP_PROXY, e.g. http://proxy.example.com:8080}"
BUNDLE="${SSL_CERT_FILE:-$HOME/.certs/macos-bundle.pem}"
if [[ ! -s "$BUNDLE" ]]; then
  mkdir -p "$(dirname "$BUNDLE")"
  security find-certificate -a -p /Library/Keychains/System.keychain \
    /System/Library/Keychains/SystemRootCertificates.keychain > "$BUNDLE"
fi
export SSL_CERT_FILE="$BUNDLE" HTTPS_PROXY="$CORP_PROXY" HTTP_PROXY="$CORP_PROXY" NO_PROXY="localhost,127.0.0.1"
export STATE_SECRET="${STATE_SECRET:-$(openssl rand -hex 32)}"
exec .venv/bin/uvicorn api.index:app --host 127.0.0.1 --port "${PORT:-8000}"
