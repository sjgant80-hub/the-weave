#!/bin/sh
# usage: tools/wit.sh <kernel> [test files...]  — one mutation gate run, summarised (survivors listed)
f=$1; shift; t=${@:-test/$f.test.mjs}
node ../witness/witness.mjs mutate src/$f.mjs --cap 100000 --timeout 120000 --test node --test $t 2>/dev/null | node -e "let s='';process.stdin.on('data',d=>s+=d).on('end',()=>{const j=JSON.parse(s.slice(s.indexOf('{'),s.lastIndexOf('}')+1));console.log('$f',j.total,'mutants',j.killed,'killed',j.survived.length,'survived',(j.ignored||[]).length,'ignored');for(const x of j.survived)console.log('  ',x.line,x.mutation,'|',x.snippet.slice(0,100))})"
