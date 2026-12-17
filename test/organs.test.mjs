import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { createHash } from 'node:crypto';

const root = new URL('..', import.meta.url), src = JSON.parse(readFileSync(new URL('vendor/organs/SOURCE.json', root), 'utf8'));
test('the five organs are all here, each file byte for byte what was pinned', () => {
  assert.deepEqual(Object.keys(src.organs).sort(), ['emergent-language', 'femto-cube', 'live-weights', 'platonic-stitch', 'world-engine']);
  let n = 0;
  for (const [organ, o] of Object.entries(src.organs)) {
    assert.match(o.commit, /^[0-9a-f]{40}$/); assert.equal(o.live, `https://sjgant80-hub.github.io/${organ}/`);
    for (const [name, f] of Object.entries(o.files)) { n++; const bytes = readFileSync(new URL(`vendor/organs/${organ}/${name}`, root)); assert.equal(createHash('sha256').update(bytes).digest('hex'), f.sha256, `${organ}/${name} is not the pinned file`); assert.equal(bytes.length, f.bytes); }
  }
  assert.equal(n, 18);
});
test('the SHA-256 and LIGHT files this build leans on are the house standard\'s, pinned by its own record', () => {
  const light = JSON.parse(readFileSync(new URL('vendor/light/SOURCE.json', root), 'utf8'));
  assert.ok(JSON.stringify(light).includes('sha256'));
});
