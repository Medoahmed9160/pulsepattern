// Orientation-independent features for one 128-sample window at 50 Hz.
// acc: [[x,y,z]] in g (gravity included), gyro: [[x,y,z]] in rad/s, ref: standing gravity vector
function features(acc, gyro, ref) {
  const n = acc.length;
  const dot = (a, b) => a[0]*b[0] + a[1]*b[1] + a[2]*b[2];
  const norm = a => Math.sqrt(dot(a, a));
  const mean = a => a.reduce((s, v) => s + v, 0) / a.length;
  const std = a => { const m = mean(a); return Math.sqrt(mean(a.map(v => (v-m)*(v-m)))); };
  const jerk = a => mean(a.slice(1).map((v, i) => Math.abs(v - a[i])));
  const g = [0,1,2].map(k => mean(acc.map(s => s[k])));
  const gn = norm(g) || 1, u = g.map(v => v / gn);
  const cos = Math.max(-1, Math.min(1, dot(u, ref) / (norm(ref) || 1)));
  const dyn = acc.map(s => [s[0]-g[0], s[1]-g[1], s[2]-g[2]]);
  const vert = dyn.map(d => dot(d, u));
  const horiz = dyn.map((d, i) => norm([d[0]-vert[i]*u[0], d[1]-vert[i]*u[1], d[2]-vert[i]*u[2]]));
  const mag = dyn.map(norm), w = gyro.map(norm);
  const spectrum = a => {
    const m = mean(a), p = [];
    for (let k = 1; k <= 26; k++) { // up to about 10 Hz
      let re = 0, im = 0;
      for (let t = 0; t < n; t++) { const x = 2*Math.PI*k*t/n; re += (a[t]-m)*Math.cos(x); im += (a[t]-m)*Math.sin(x); }
      p.push(re*re + im*im);
    }
    const tot = p.reduce((s, v) => s + v, 0) + 1e-12;
    const top = p.indexOf(Math.max(...p));
    const entropy = -p.reduce((s, v) => s + (v/tot) * Math.log(v/tot + 1e-12), 0);
    const bands = [[0,3],[3,7],[7,13],[13,26]].map(([a0,a1]) => p.slice(a0,a1).reduce((s,v)=>s+v,0)/tot);
    return [(top+1)*50/n, entropy, ...bands];
  };
  const skew = a => { const m = mean(a), s = std(a) + 1e-9; return mean(a.map(v => ((v-m)/s)**3)); };
  const sorted = a => [...a].sort((x, y) => x - y);
  const q = (a, f) => sorted(a)[Math.floor(f*(a.length-1))];
  const stats = a => [mean(a), std(a), q(a,0.05), q(a,0.95), jerk(a)];
  return [Math.acos(cos), cos, gn,
    ...stats(vert), skew(vert), ...spectrum(vert),
    ...stats(horiz), ...stats(mag), skew(mag), ...stats(w), ...spectrum(w),
    // log scale keeps still-posture noise levels comparable
    ...[std(vert), std(horiz), std(w), jerk(mag), jerk(w)].map(v => Math.log(v + 1e-4))];
}
if (typeof module !== 'undefined') module.exports = features;
