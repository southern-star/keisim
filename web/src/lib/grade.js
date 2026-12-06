import * as THREE from 'three';

// The road export contains long triangles spanning entire blocks. Clip them at
// common 1 m northing intervals so the asphalt, paint and gutters follow the
// exact same piecewise linear surface. Interpolate the original texture UVs.
// Heights are linear between whole northings: a triangle is also cut at its
// middle vertex, and that cut's new vertex must lie on the neighbour's edge.
// Faces standing upright (a kerb's side) are cut the same way and keep facing
// the way they did; the others are turned to face up.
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
  function height(z) {
    const z0 = Math.floor(z), t = z - z0, h0 = elevation(z0);
    return t ? h0 + t * (elevation(z0 + 1) - h0) : h0;
  }
  const normal = (a, b, c) => [
    (b[1] - a[1]) * (c[2] - a[2]) - (b[2] - a[2]) * (c[1] - a[1]),
    (b[2] - a[2]) * (c[0] - a[0]) - (b[0] - a[0]) * (c[2] - a[2]),
    (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])];
  function triangle(a, b, c, facing) {
    const n = normal(a, b, c);
    let up = n[1];
    if (Math.abs(up) < 1e-10) {             // upright: the side it faced before the cut
      if (!facing) return;
      up = n[0] * facing[0] + n[1] * facing[1] + n[2] * facing[2];
      if (Math.abs(up) < 1e-12) return;
    }
    for (const [x, y, z, u, v] of up > 0 ? [a, b, c] : [a, c, b]) {
      coords.push(x, y + height(z), z);
      tex.push(u, v);
    }
  }
  for (let i = 0; i < (index || p).count; i += 3) {
    const corners = [point(i), point(i + 1), point(i + 2)];
    let facing = normal(...corners);
    if (Math.abs(facing[1]) > 1e-10) facing = null;       // not upright
    const [a, b, c] = [...corners].sort((l, r) => l[2] - r[2]);
    if (facing && a[2] === c[2]) { triangle(...corners, facing); continue; }   // upright, across the slope: one height
    for (const [lo, hi] of [[a, b], [b, c]]) {
      for (let z = lo[2]; z < hi[2];) {
        const next = Math.min(hi[2], Math.floor(z) + 1);
        const l = section(a, c, z), r = section(lo, hi, z);
        const ln = section(a, c, next), rn = section(lo, hi, next);
        triangle(l, r, rn, facing); triangle(l, rn, ln, facing);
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
