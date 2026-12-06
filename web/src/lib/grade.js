import * as THREE from 'three';

// The road export contains long triangles spanning entire blocks. Clip them at
// common 1 m northing intervals so the asphalt, paint and gutters follow the
// exact same piecewise linear surface. Interpolate the original texture UVs.
export function followGrade(geometry, elevation) {
  const { position: p, uv } = geometry.attributes;
  const index = geometry.index;
  const coords = [], tex = [];
  function point(i) {
    const n = index ? index.getX(i) : i;
    return [p.getX(n), p.getY(n), p.getZ(n), uv.getX(n), uv.getY(n)];
  }
  function section(a, b, z) {
    const t = (z - a[2]) / (b[2] - a[2]);
    return a.map((x, i) => x + t * (b[i] - x));
  }
  function triangle(a, b, c) {
    const up = (b[2] - a[2]) * (c[0] - a[0]) - (b[0] - a[0]) * (c[2] - a[2]);
    if (Math.abs(up) < 1e-10) return;
    for (const [x, y, z, u, v] of up > 0 ? [a, b, c] : [a, c, b]) {
      coords.push(x, y + elevation(z), z);
      tex.push(u, v);
    }
  }
  for (let i = 0; i < (index || p).count; i += 3) {
    const [a, b, c] = [point(i), point(i + 1), point(i + 2)].sort((l, r) => l[2] - r[2]);
    for (const [lo, hi] of [[a, b], [b, c]]) {
      for (let z = lo[2]; z < hi[2];) {
        const next = Math.min(hi[2], Math.floor(z) + 1);
        const l = section(a, c, z), r = section(lo, hi, z);
        const ln = section(a, c, next), rn = section(lo, hi, next);
        triangle(l, r, rn); triangle(l, rn, ln);
        z = next;
      }
    }
  }
  const out = new THREE.BufferGeometry();
  out.setAttribute('position', new THREE.Float32BufferAttribute(coords, 3));
  out.setAttribute('uv', new THREE.Float32BufferAttribute(tex, 2));
  out.computeVertexNormals();
  geometry.dispose();
  return out;
}
