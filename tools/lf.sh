#!/bin/sh
# the editor on Windows writes CRLF; the seal hashes LF bytes only. Run before sealing or committing.
cd "$(dirname "$0")/.." && for f in $(ls src/*.mjs tools/* scripts/* page/* test/* CLAIMS.md README.md data/*.json 2>/dev/null); do [ -f "$f" ] && sed -i 's/\r$//' "$f"; done
