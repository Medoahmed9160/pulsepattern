const fs = require('fs'), features = require('./features.js');
const root = process.argv[2]; // .../UCI-HAR-Dataset folder that holds Inertial-Signals/
if (!root) throw new Error('usage: node extract.js <dataset-folder>');
const rows = f => fs.readFileSync(`${root}/${f}`, 'utf8').trim().split('\n').map(l => l.trim().split(/\s+/).map(Number));
const out = {};
for (const s of ['train', 'test']) {
  const sig = n => ['x','y','z'].map(a => rows(`Inertial-Signals/${s}/${n}_${a}_${s}.txt`));
  const A = sig('total_acc'), W = sig('body_gyro');
  const y = rows(`y_${s}.txt`).map(r => r[0]), subj = rows(`subject_${s}.txt`).map(r => r[0]);
  const win = (S, i) => S[0][i].map((_, t) => [S[0][i][t], S[1][i][t], S[2][i][t]]);
  const ref = {};
  for (const id of new Set(subj)) {
    const sum = [0,0,0];
    y.forEach((c, i) => { if (c === 5 && subj[i] === id) win(A, i).forEach(v => v.forEach((x, k) => sum[k] += x)); });
    const n = Math.hypot(...sum); ref[id] = sum.map(v => v / n);
  }
  out[s] = { g: y.map((_, i) => [0,1,2].map(k => win(A, i).reduce((q, v) => q + v[k], 0) / 128)), ref, X: y.map((_, i) => features(win(A, i), win(W, i), ref[subj[i]])), y, subj };
}
fs.writeFileSync('feats.json', JSON.stringify(out));
