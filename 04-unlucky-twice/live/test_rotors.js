/* node test_rotors.js: the page's own Factory against the exact chances (../numbers.json), the width against a brute-force search, and two planted faults that must be caught. */
"use strict";
const fs = require("fs"), path = require("path"), R = require("./rotors.js"), N = JSON.parse(fs.readFileSync(path.join(__dirname, "..", "numbers.json"))), LIMIT = 4;
let ok = true; const mark = (w, good) => { ok = ok && good; console.log((good ? "PASS  " : "FAIL  ") + w); };
const all = N.at_random_80.expected, two = N.at_random_80.from_two_or_more;
function run(fault, castings) {
  const F = new R.Factory(1228, fault), one = Array(9).fill(0), more = Array(9).fill(0); let bad = 0, slow = 0;
  for (let i = 0; i < castings; i++) { const r = F.cast(); if (!r.flaws.length) continue; bad++; (r.flaws.length > 1 ? more : one)[Math.min(9, r.width) - 1]++;
    if (!fault && bad <= 20000) { const n = r.bars; let best = n; for (let s = 0; s < n; s++) for (let w = 1; w < best; w++) { let c = 0; for (let j = 0; j < w; j++) c += r.bad[(s + j) % n]; if (c === r.bad.reduce((a, b) => a + b)) best = w; } if (best !== r.width || !r.bad[r.start] || !r.bad[(r.start + r.width - 1) % n]) slow++; } }
  let chi = 0, df = -1; for (let i = 0; i < 9; i++) for (const [o, p] of [[one[i], (all[i] - two[i]) / R.BAD], [more[i], two[i] / R.BAD]]) { const e = p * bad; if (e > 5) { chi += (o - e) ** 2 / e; df++; } }
  const z = (chi - df) / Math.sqrt(2 * df), p = N.share_bad, zb = (bad - castings * p) / Math.sqrt(castings * p * (1 - p)); return { z, zb, slow, chi, df, bad, widest: (one[8] + more[8]) / bad * R.BAD };
}
const a = run("", 8e6); mark(`${a.bad} bad rotors, widths split by one or more flaws: chi-square ${a.chi.toFixed(1)} on ${a.df}, z ${a.z.toFixed(2)}; share bad z ${a.zb.toFixed(2)}; widest group ${a.widest.toFixed(1)} per 1,041 (exact ${all[8].toFixed(1)})`, a.z < LIMIT && Math.abs(a.zb) < LIMIT);
mark(`width and start against trying every stretch, 20,000 rotors: ${a.slow} differ`, a.slow === 0);
for (const f of ["ends", "place"]) { const b = run(f, 1e6); mark(`planted fault "${f}" is caught: z ${b.z.toFixed(1)}`, b.z > LIMIT); }
console.log(ok ? "all good" : "BAD"); process.exit(ok ? 0 : 1);
