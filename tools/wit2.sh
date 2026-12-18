#!/bin/sh
# usage: tools/wit2.sh <kernel>  — one mutation gate run; the raw JSON is kept in /tmp/wj-<kernel>.json for tools/baseline.mjs
f=$1
mkdir -p .wj
node /c/Users/sjgan/.si-didy/witness-v0.6/witness.mjs mutate src/$f.mjs --cap 100000 --timeout 120000 --test node --test test/$f.test.mjs 2>/dev/null > .wj/$f.json
node -e "const s=require('fs').readFileSync('.wj/$f.json','utf8');const j=JSON.parse(s.slice(s.indexOf('{'),s.lastIndexOf('}')+1));console.log('$f',j.total,'mutants',j.killed,'killed',j.survived.length,'survived',j.baselineFailed?'BASELINE FAILED':'')"
