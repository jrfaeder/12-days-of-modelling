/* node test_dish.js: the page's own rooms against the exact numbers of ../numbers.json, with a planted mistake it must catch. */
const { Room, random, TIP } = require("./dish.js"), fs = require("fs"), path = require("path"), P = f => JSON.parse(fs.readFileSync(path.join(__dirname, f), "utf8"));
const num = P("../numbers.json"), exact = n => num.stays_lit[num.N.indexOf(n)], share = num.share_of_16_lit; let bad = 0; const say = (w, ok) => { if (!ok) bad++; console.log((ok ? "PASS  " : "FAIL  ") + w); };
function times(N, W, seed, fault) { const u = random(seed); let s = 0; for (let i = 0; i < W; i++) { const r = new Room(N, u, fault); while (r.went === null) r.run(r.t + 5); s += r.went; } return s / W; }
for (const [N, W] of [[16, 6000], [32, 2000], [64, 300]]) { const m = times(N, W, N), z = (m / exact(N) - 1) * Math.sqrt(W); say(`${N} cells stay lit for ${m.toFixed(1)}, exact ${exact(N).toFixed(1)}, z ${z.toFixed(1)}`, Math.abs(z) < 3.5); }
{ const m = times(16, 6000, 9, true), z = (m / exact(16) - 1) * Math.sqrt(6000); say(`planted mistake (lit cells make 11 signal molecules) is caught: z ${z.toFixed(1)}`, Math.abs(z) > 5); }
{ const u = random(77), W = 6000, c = [0, 0]; for (let i = 0; i < W; i++) { const r = new Room(16, u); [30, 60].forEach((t, k) => { r.run(t); if (r.count() >= Math.ceil(TIP * 16)) c[k]++; }); }
  c.forEach((n, k) => { const e = share[k].exact, z = (n / W - e) / Math.sqrt(e * (1 - e) / W); say(`rooms of 16 lit at time ${[30, 60][k]}: ${(n / W).toFixed(3)}, exact ${e.toFixed(3)}, z ${z.toFixed(1)}`, Math.abs(z) < 3.5); }); }
{ const r = new Room(128, random(3)); let ok = true; for (let t = 1; t < 200; t++) { r.run(t); ok = ok && r.lit.reduce((a, b) => a + b, 0) === r.count() && r.signal >= 0; } say("the cells drawn and the cells counted agree", ok); }
console.log(bad ? "BAD" : "all good"); process.exit(bad ? 1 : 0);
