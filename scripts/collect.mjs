// collect.mjs — a collector for the measurement sessions, on this machine only: it takes one POST from a page in the browser pane and writes it to a file.
//   node scripts/collect.mjs <port> <out.json>        (stops after one POST)
// It answers the browser's cross-origin and private-network checks; it is used by the people measuring, never by the page.
import { createServer } from 'node:http';
import { writeFileSync } from 'node:fs';
const [port, out] = process.argv.slice(2);
const cors = { 'access-control-allow-origin': '*', 'access-control-allow-methods': 'POST, OPTIONS', 'access-control-allow-headers': '*', 'access-control-allow-private-network': 'true' };
createServer((req, res) => {
  if (req.method === 'OPTIONS') { res.writeHead(204, cors); return res.end(); }
  let b = ''; req.on('data', (d) => (b += d)); req.on('end', () => { writeFileSync(out, b); console.log('wrote', out, b.length, 'bytes'); res.writeHead(200, cors); res.end('ok'); setTimeout(() => process.exit(0), 200); });
}).listen(Number(port), '127.0.0.1', () => console.log('listening on', port));
