# train_memory.py — the outer loop of the weave's memory model, on a GPU. The SAME layer as live-weights (src/ttt.mjs / src/fused.mjs):
# every token one gradient step on the fast weights M1 (d x h), M2 (h x d) with momentum S, forgetting, per-token gates. Written here in
# PyTorch with the inner gradient in closed form so the outer gradient runs through every inner step. Exports the live-weights/1 JSON
# format, which the gated JS runner reads (parity is checked: logits on a fixed text, this file vs src/fused.mjs).
# Round 'carry': each training window starts from the fast state left after reading a prefix of the same book (truncated outer gradient),
# so the layer is trained for what the weave asks of it: a state carried between turns.
import torch, math, json, base64, sys, time, os, re, numpy as np
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
a = sys.argv[1:]
def opt(k, d): return type(d)(a[a.index(k) + 1]) if k in a else d
STEPS, B, LR, SEED, INIT, OUT, DATA = opt('--steps', 2000), opt('--batch', 48), opt('--lr', 2e-3), opt('--seed', 7), opt('--init', 'text-ttt.json'), opt('--out', 'weave-text.json'), opt('--data', 'data')
MAXP, MINL, MAXL = opt('--maxp', 4096), opt('--minl', 96), opt('--maxl', 384)
# round 4 (U1R): the loss scores the characters of words the prefix held (words of six letters or more, from the third letter on) LAM times more, and RICH of the
# windows are chosen, best of TRIES, for how many such characters they hold. LAM 0 and RICH 0 is the round-2 loss and the round-2 windows.
LAM, RICH, TRIES = opt('--lam', 0.0), opt('--rich', 0.0), opt('--tries', 6)
# round 5 (capacity): grow a loaded model without changing what it computes: --grow-h adds hidden units whose outputs start at zero, --grow-S adds history slots whose projections start at zero
GROW_H, GROW_S = opt('--grow-h', 0), opt('--grow-S', 0)
# prefixes as long as a session: LONGP of the windows read a prefix of LONGLO..LONGHI characters (the log-uniform draw otherwise gives few over 1,000)
LONGP, LONGLO, LONGHI = opt('--longp', 0.0), opt('--longlo', 2000), opt('--longhi', 6000)
DD, HH, SS = opt('--d', 32), opt('--h', 64), opt('--S', 3)
torch.manual_seed(SEED); rng = np.random.default_rng(SEED)

def load(path):
    j = json.load(open(path)); P = {}
    for k, v in j['params'].items():
        f = np.frombuffer(base64.b64decode(v['f32']), dtype='<f4').reshape(v['r'], v['c']).copy()
        P[k] = torch.tensor(f, device=dev, requires_grad=True)
    return j, P
def scratch(d, h, S, V=97):
    # the init of live-weights/src/ttt.mjs makeRaw: E~N(0,1), K/V/Q~N(0,1/(d*S)), W1~N(0,1/d), W2~N(0,.25/h), H~N(0,1/d), gates~N(0,.01/d), g_beta=-2, g_alpha=-4
    g = torch.Generator().manual_seed(SEED); r = lambda *sh, sc=1.0: (torch.randn(*sh, generator=g) * sc).to(dev).requires_grad_(True)
    P = {'E': r(V, d)}
    for s_ in range(S): P['K%d' % s_] = r(d, d, sc=1 / math.sqrt(d * S)); P['V%d' % s_] = r(d, d, sc=1 / math.sqrt(d * S)); P['Q%d' % s_] = r(d, d, sc=1 / math.sqrt(d * S))
    for gn in ('eta', 'alpha', 'beta'):
        for s_ in range(S): P['G_%s%d' % (gn, s_)] = r(d, 1, sc=0.1 / math.sqrt(d))
        P['g_' + gn] = torch.full((1, 1), {'eta': 0.0, 'alpha': -4.0, 'beta': -2.0}[gn], device=dev, requires_grad=True)
    P['W1'] = r(d, h, sc=1 / math.sqrt(d)); P['W2'] = r(h, d, sc=0.5 / math.sqrt(h)); P['H'] = r(d, V, sc=1 / math.sqrt(d)); P['hb'] = torch.zeros(1, V, device=dev, requires_grad=True)
    return {'format': 'live-weights/1', 'kind': 'ttt', 'cfg': {'etaMax': 1 / h, 'alphaMax': 0.2, 'window': None, 'V': V, 'd': d, 'h': h, 'S': S}}, P
if INIT == 'none': J, P = scratch(DD, HH, SS)
else: J, P = load(INIT)
if GROW_H or GROW_S:
    d0, h0, S0 = J['cfg']['d'], J['cfg']['h'], J['cfg']['S']; gg = torch.Generator().manual_seed(SEED + 1)
    if GROW_H and GROW_H > h0:
        add = GROW_H - h0
        P['W1'] = torch.cat([P['W1'].detach(), (torch.randn(d0, add, generator=gg) / math.sqrt(d0)).to(dev)], 1).requires_grad_(True)
        P['W2'] = torch.cat([P['W2'].detach(), torch.zeros(add, d0, device=dev)], 0).requires_grad_(True); J['cfg']['h'] = GROW_H
    if GROW_S and GROW_S > S0:
        for s_ in range(S0, GROW_S):
            for nm in ('K', 'V', 'Q'): P[nm + str(s_)] = torch.zeros(d0, d0, device=dev, requires_grad=True)
            for gn in ('eta', 'alpha', 'beta'): P['G_%s%d' % (gn, s_)] = torch.zeros(d0, 1, device=dev, requires_grad=True)
        J['cfg']['S'] = GROW_S
cfg = J['cfg']; V, d, h, S = cfg['V'], cfg['d'], cfg['h'], cfg['S']; etaMax, alphaMax = cfg['etaMax'], cfg['alphaMax']

def mixp(hist, name): return sum(hist[s] @ P[name + str(s)] for s in range(S))
def gate(hist, g): return torch.sigmoid(P['g_' + g] + sum(hist[s] @ P['G_' + g + str(s)] for s in range(S)))
def unit(x): return x / torch.sqrt((x * x).sum(-1, keepdim=True) + 1e-6)
def fresh(Bn):
    z = lambda *s: torch.zeros(Bn, *s, device=dev)
    return dict(M1=P['W1'].unsqueeze(0).expand(Bn, d, h), M2=P['W2'].unsqueeze(0).expand(Bn, h, d), S1=z(d, h), S2=z(h, d), hist=[z(d) for _ in range(S)])
def detach(st): return dict(M1=st['M1'].detach(), M2=st['M2'].detach(), S1=st['S1'].detach(), S2=st['S2'].detach(), hist=[x.detach() for x in st['hist']])
def step(st, tok, inner=True, want=True):
    x = P['E'][tok]; hist = [x] + st['hist'][:S - 1]
    k = unit(mixp(hist, 'K')); v = mixp(hist, 'V'); q = unit(mixp(hist, 'Q'))
    M1, M2, S1, S2 = st['M1'], st['M2'], st['S1'], st['S2']
    if inner:
        eta = (etaMax * gate(hist, 'eta')).unsqueeze(-1); keep = (1 - alphaMax * gate(hist, 'alpha')).unsqueeze(-1); beta = gate(hist, 'beta').unsqueeze(-1)
        act = torch.tanh(torch.einsum('bd,bdh->bh', k, M1)); err = torch.einsum('bh,bhd->bd', act, M2) - v; dp = 2 * err
        g2 = torch.einsum('bh,bd->bhd', act, dp); dh = torch.einsum('bhd,bd->bh', M2, dp) * (1 - act * act); g1 = torch.einsum('bd,bh->bdh', k, dh)
        S1 = beta * S1 - eta * g1; S2 = beta * S2 - eta * g2; M1 = keep * M1 + S1; M2 = keep * M2 + S2
    nxt = dict(M1=M1, M2=M2, S1=S1, S2=S2, hist=hist)
    if not want: return nxt, None
    out = torch.einsum('bh,bhd->bd', torch.tanh(torch.einsum('bd,bdh->bh', q, M1)), M2)
    return nxt, (out + x) @ P['H'] + P['hb']

def read_prefix(toks, Bn, inner=True):  # toks (B, Pn) long; no gradient
    with torch.no_grad():
        st = fresh(Bn)
        for t in range(toks.shape[1]): st, _ = step(st, toks[:, t], inner, False)
        return detach(st)
def window_loss(st, toks, inner=True, wts=None):  # toks (B, L+1): inputs 0..L-1, targets 1..L; wts (B, L): the weight of each target character (None = all 1)
    tot = 0.0; n = 0; den = 0.0
    for t in range(toks.shape[1] - 1):
        st, lg = step(st, toks[:, t], inner, True)
        l = torch.nn.functional.cross_entropy(lg, toks[:, t + 1], reduction='none')
        w = 1.0 if wts is None else wts[:, t]
        tot = tot + (l * w).sum(); den = den + (w.sum() if wts is not None else l.numel())
    return tot / den

train = np.fromfile(f'{DATA}/train.u8', dtype=np.uint8); dv = np.fromfile(f'{DATA}/dev.u8', dtype=np.uint8)
WORD = re.compile(r'[A-Za-z]{6,}')
def text_of(u):  # the reading form back to characters: 0..94 are ASCII 32..126, 95 a newline, 96 anything else
    u = np.asarray(u); return np.where(u < 95, u + 32, np.where(u == 95, 10, 0)).astype(np.uint8).tobytes().decode('latin1')
def rep_mask(prefix_u8, window_u8):
    # target positions t of the window (target = window[t+1]) that are letters of a word of six or more that the prefix held, from the third letter on: the U1R characters
    seen = {m.group(0).lower() for m in WORD.finditer(text_of(prefix_u8))}; w = text_of(window_u8); mk = np.zeros(len(w), dtype=np.float32)
    for m in WORD.finditer(w):
        if m.group(0).lower() in seen: mk[m.start() + 2:m.end()] = 1.0
    return mk[1:]
def batch_m(src, Pn, L, Bn):
    # Bn windows of L target characters after a prefix of Pn: best of TRIES starts for how many repeated-word characters they hold, for the RICH share of them
    idx = []
    for _ in range(Bn):
        if Pn > 0 and RICH > 0 and rng.random() < RICH:
            best, bm = None, -1
            for _t in range(TRIES):
                i = int(rng.integers(0, len(src) - Pn - L - 2)); m = rep_mask(src[i:i + Pn], src[i + Pn:i + Pn + L + 1]).sum()
                if m > bm: best, bm = i, m
            idx.append(best)
        else: idx.append(int(rng.integers(0, len(src) - Pn - L - 2)))
    toks = np.stack([src[i:i + Pn + L + 1] for i in idx]).astype(np.int64)
    mk = np.stack([rep_mask(src[i:i + Pn], src[i + Pn:i + Pn + L + 1]) for i in idx]) if (Pn > 0 and LAM > 0) else None
    return torch.tensor(toks, device=dev), (torch.tensor(mk, device=dev) if mk is not None else None)
def batch(src, Pn, L, Bn):
    idx = rng.integers(0, len(src) - Pn - L - 2, size=Bn)
    return torch.tensor(np.stack([src[i:i + Pn + L + 1] for i in idx]).astype(np.int64), device=dev)
def evaluate(src, n=16):
    r = np.random.default_rng(1234); res = {}
    for name, inner, carry in [('carried', True, True), ('frozen', False, False), ('fresh', True, False)]:
        tot = 0.0
        for i in range(n):
            Pn = 1536; L = 256; idx = r.integers(0, len(src) - Pn - L - 2, size=8)
            toks = torch.tensor(np.stack([src[j:j + Pn + L + 1] for j in idx]).astype(np.int64), device=dev)
            with torch.no_grad():
                if carry: st = read_prefix(toks[:, :Pn], 8, True)
                else: st = read_prefix(toks[:, Pn - 3:Pn], 8, inner)   # frozen and fresh see only the last 3 characters before the window
                tot += window_loss(st, toks[:, Pn:], inner).item()
        res[name] = tot / n / math.log(2)
    return res
def evaluate_u1r(src, n=12):
    # the U1R measure, on dev windows: a prefix of about a session (5000 characters), then a note-sized window; bits per character on the characters of words (six letters or more)
    # that the prefix held, from the third letter on: carried (the state the prefix left), reset (the layer's trained start), frozen (the same weights, inner step off)
    r = np.random.default_rng(4321); acc = {k: [0.0, 0.0] for k in ('carried', 'reset', 'frozen')}; chars = 0
    for i in range(n):
        Pn = 5000; L = 320; idx = r.integers(0, len(src) - Pn - L - 2, size=8)
        sl = [src[j:j + Pn + L + 1] for j in idx]; toks = torch.tensor(np.stack(sl).astype(np.int64), device=dev)
        mk = torch.tensor(np.stack([rep_mask(s_[:Pn], s_[Pn:]) for s_ in sl]), device=dev); chars += float(mk.sum())
        with torch.no_grad():
            for name, inner, carry in [('carried', True, True), ('reset', True, False), ('frozen', False, False)]:
                st = read_prefix(toks[:, :Pn], 8, True) if carry else detach(fresh(8))
                tot = 0.0
                for t in range(L):
                    st, lg = step(st, toks[:, Pn + t], inner, True)
                    l = torch.nn.functional.cross_entropy(lg, toks[:, Pn + t + 1], reduction='none'); tot += float((l * mk[:, t]).sum())
                acc[name][0] += tot
    out = {k: acc[k][0] / max(chars, 1) / math.log(2) for k in acc}; out['chars'] = chars; out['gainOverReset'] = out['reset'] - out['carried']; out['gainOverFrozen'] = out['frozen'] - out['carried']
    return out
def export(path):
    out = {'format': 'live-weights/1', 'kind': 'ttt', 'cfg': J['cfg'], 'params': {}}
    for k, p in P.items(): out['params'][k] = {'r': p.shape[0], 'c': p.shape[1], 'f32': base64.b64encode(p.detach().cpu().numpy().astype('<f4').tobytes()).decode()}
    out['trained'] = {'steps': STEPS, 'batch': B, 'lr': LR, 'seed': SEED, 'init': INIT, 'maxPrefix': MAXP, 'lam': LAM, 'rich': RICH, 'tries': TRIES}
    json.dump(out, open(path, 'w'))

params = list(P.values()); optim = torch.optim.AdamW(params, lr=LR, weight_decay=0.0)
print('device', dev, 'train chars', len(train), 'dev chars', len(dv), flush=True)
print('start eval', evaluate(dv), flush=True)
print('start u1r', evaluate_u1r(dv), flush=True)
best = -1e9
t0 = time.time(); ema = None
for step_i in range(1, STEPS + 1):
    lr = LR * (min(1, step_i / 50) if step_i < 50 else 0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * (step_i - 50) / max(1, STEPS - 50))))
    for g in optim.param_groups: g['lr'] = lr
    Pn = int(math.floor(MAXP ** rng.random())) if rng.random() < 0.85 else 0
    if LONGP > 0 and rng.random() < LONGP: Pn = int(rng.integers(LONGLO, LONGHI))
    L = int(MINL * (MAXL / MINL) ** rng.random())
    toks, mk = batch_m(train, Pn, L, B)
    st = read_prefix(toks[:, :Pn], B) if Pn > 0 else detach(fresh(B))
    wts = (1.0 + LAM * mk) if mk is not None else None
    loss = window_loss(st, toks[:, Pn:], True, wts)
    optim.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(params, 1.0); optim.step()
    ema = loss.item() if ema is None else 0.95 * ema + 0.05 * loss.item()
    if step_i % 25 == 0 or step_i == 1: print(f'step {step_i} loss {ema / math.log(2):.4f} bpc  P={Pn} L={L} {time.time() - t0:.0f}s', flush=True)
    if step_i % 250 == 0 or step_i == STEPS:
        print('eval', step_i, evaluate(dv, 8), flush=True); export(OUT)
        u = evaluate_u1r(dv); print('u1r', step_i, u, flush=True)
        if u['gainOverReset'] > best: best = u['gainOverReset']; export(OUT.replace('.json', '-best.json')); print('best so far', step_i, best, flush=True)
export(OUT); print('final eval', evaluate(dv, 32), flush=True)
print('final u1r', evaluate_u1r(dv, 24), flush=True)
# parity text: logits for a fixed string, for the JS runner to be held against
txt = np.frombuffer(open(f'{DATA}/parity.u8', 'rb').read(), dtype=np.uint8).astype(np.int64)
with torch.no_grad():
    st = fresh(1); out = []
    for t in range(len(txt) - 1):
        st, lg = step(st, torch.tensor([int(txt[t])], device=dev)); out.append(lg[0].cpu().numpy().tolist())
json.dump({'n': len(txt) - 1, 'logits': out[-1], 'sum': float(np.sum(out)), 'last5': [o[:5] for o in out[-5:]]}, open('parity.json', 'w'))
print('done')
