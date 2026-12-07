#!/bin/sh
# Trust a corporate root CA inside the image when CORPORATE_CA_B64 is provided.
# The hub passes it as a compose build arg (base64 of the PEM file), so builds
# work behind SSL interception without baking certificates into the repo.
set -eu

if [ -z "${CORPORATE_CA_B64:-}" ]; then
    exit 0
fi

ca_file=/usr/local/share/ca-certificates/corporate-root-ca.crt
echo "$CORPORATE_CA_B64" | base64 -d > "$ca_file"

if command -v update-ca-certificates >/dev/null 2>&1; then
    update-ca-certificates >/dev/null
    exit 0
fi

# Ubuntu CUDA images keep the bundle in /etc/ssl/certs; merge manually.
bundle=/etc/ssl/certs/ca-certificates.crt
if [ -f "$bundle" ]; then
    cat "$ca_file" >> "$bundle"
else
    mkdir -p /etc/ssl/certs
    cp "$ca_file" "$bundle"
fi
