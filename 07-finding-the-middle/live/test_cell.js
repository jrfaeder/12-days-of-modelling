// node test_cell.js : the page's own cell against the recorded 3-D runs of the first model (recorded.json), with a planted mistake it must catch.
// Seeds 11 to 14 (4.6 um) and 21, 22 (10 um), fixed beforehand and not used in compare.js. About a minute.
const { Sim, shape, quiet } = require("./cell.js"), fs = require("fs"), path = require("path"), R = JSON.parse(fs.readFileSync(path.join(__dirname, "recorded.json"))), REC = R.full_copies.mean, t0 = Date.now();
let bad = 0; const say = (w, ok) => { if (!ok) bad++; console.log((ok ? "PASS  " : "FAIL  ") + w); }, mean = a => a.reduce((x, y) => x + y, 0) / a.length;
function run(len, seed, T, opt) {
  const s = new Sim(len, seed, opt), sum = new Float64Array(s.S), up = []; let armed = false, kept = true, moved = 0;
  for (let t = .5; t <= T; t += .5) { s.run(t); if (Date.now() - t0 > 600000) { console.log("BAD: time limit"); process.exit(2); } const c = s.count(); kept = kept && c !== null && c.D === s.nD && c.E === s.nE;
    let v = 0; for (let i = 0; i < s.S; i++) { const m = s.d[i] + s.de[i]; if (i < s.S >> 1) v += m / s.nD; else if (i >= s.S - (s.S >> 1)) v -= m / s.nD; if (t > 60) sum[i] += m; } moved = Math.max(moved, Math.abs(v));
    if (t < 100) continue; if (v < -.15) armed = true; else if (v > .15 && armed) { up.push(t); armed = false; } }
  return { s, kept, periods: up.slice(1).map((x, i) => x - up[i]), dips: quiet(sum), moved };
}
for (const len of [3, 4.6, 7.4, 10]) { const g = shape(len, 2, []); let worst = 0; g.hop.forEach((o, a) => o.forEach(([b, r]) => { const back = g.hop[b].find(p => p[0] === a)[1]; worst = Math.max(worst, Math.abs(g.vol[a] * r / (g.vol[b] * back) - 1)); })); say(`${len} um: ${g.S} slices, hops balance, so an even spread stays even without reactions (off by ${worst.toExponential(0)})`, worst < 1e-12); }
{ const s = new Sim(4.6, 1); say(`4.6 um holds ${s.nD} MinD and ${s.nE} MinE, as recorded (${R.wt_a.MinD}, ${R.wt_a.MinE})`, s.nD === R.wt_a.MinD && s.nE === R.wt_a.MinE); const l = new Sim(10, 1); say(`10 um holds ${l.nD} and ${l.nE}, as recorded (${R.long_a.MinD}, ${R.long_a.MinE})`, l.nD === R.long_a.MinD && l.nE === R.long_a.MinE); }
{ const a = new Sim(4.6, 5), b = new Sim(4.6, 5); a.run(5); let n = 0; while (!b.run(5, 2)) n++; const c = b.count(); say(`stopping every 2 ms (${n} stops) loses no protein`, n > 0 && c.D === b.nD && c.E === b.nE && b.t === 5); }
const period = opt => { const A = [11, 12, 13, 14].map(q => run(4.6, q, 400, opt)); return { A, p: A.flatMap(c => c.periods) }; }, near = p => p.length >= 20 && Math.abs(mean(p) - REC) < 1.5;
{ const { A, p } = period(); say(`4.6 um: a swing takes ${mean(p).toFixed(1)} s on average (${p.length} swings), recorded ${REC.toFixed(1)}`, near(p)); say("no protein lost or made, every half second, in four cells", A.every(c => c.kept)); say("one quiet place in each, at " + A.map(c => c.dips.map(x => x.toFixed(2)).join("+")).join(", "), A.every(c => c.dips.length === 1 && Math.abs(c.dips[0] - .5) < .1)); }
{ const { p } = period({ mine: .8 }); say(`planted mistake (a fifth of the MinE is missing) is caught: ${p.length ? mean(p).toFixed(1) + " s" : "no swings"}, ${p.length} swings; the recorded run with that MinE: ${R.e08b.mean.toFixed(1)} s`, !(p.length >= 20 && Math.abs(mean(p) - REC) < 1.5)); }
{ const r = run(4.6, 11, 60, { leak: true }); say("planted mistake (one recharge in 1,000 loses the protein) is caught by the count", !r.kept); }
{ const A = [21, 22].map(q => run(10, q, 360)); say("10 um: two quiet places in each, at " + A.map(c => c.dips.map(x => x.toFixed(2)).join(" and ")).join("; ") + "; recorded 0.21 to 0.31 and 0.73 to 0.79", A.every(c => c.dips.length === 2 && c.dips[0] > .15 && c.dips[0] < .35 && c.dips[1] > .65 && c.dips[1] < .85)); say("no protein lost or made there", A.every(c => c.kept)); }
console.log(bad ? "BAD" : "all good"); process.exit(bad ? 1 : 0);
