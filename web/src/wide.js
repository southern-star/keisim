// Real towns (札幌, 西大井: over a thousand buildings in a square kilometre), so that a view draws what can be seen in it.
//
// The houses are built in the order of the buildings, 150 lots to a set of meshes (src/world/houses.js), and batchStatic
// then merges the meshes by place. In a real town 150 lots in that order lie all over it: meshes that wide went into one
// mesh as wide as the town (西大井: 15 of the 38 million triangles), drawn whole in every view, even in the 50° camera's.
// The GPU was then busy with the drawing and the model waited for it (0.3-0.5 s a decision; README 「広い町の描画」).
//   * lotCutter: the houses' meshes cut by place, every lot in one piece. The pictures stay as they were.
//   * farCut: what lies far off is left out of the main view, behind the nearer houses for the most part. The model's
//     own camera images are drawn with all of it.
// Not in ego mode (KeiSim's training and evaluation pictures), and not in the other towns.
import * as THREE from 'three';

export const WIDE_CELL = 150;                               // m: the houses' cells, and batchStatic's away from the middle
const FAR = 250, FAR_TALL = 500, TALL = 16;                 // m: left out beyond FAR, with something TALL in it beyond FAR_TALL
const LOW = 4;                                              // m: a camera above this looks over the roofs, and sees it all

export const isWide = (town) => (town.buildings || []).length > 1000;

/** gb.flush for a wide town: mark(x, z) after every lot, flush() in place of gb.flush(root, name). */
export function lotCutter(gb, root, name, cell = WIDE_CELL) {
  let runs = new Map();                                     // bin -> [[cell, end of its vertices, end of its indices]], a run per lot
  /** The mesh in pieces, one per cell: every lot's vertices and indices are one run in a bin. */
  function cut(m, list) {
    const cells = new Map(), g = m.geometry;
    let v0 = 0, i0 = 0;
    for (const [key, v1, i1] of list) {
      if (v1 > v0) (cells.get(key) || cells.set(key, []).get(key)).push([v0, v1, i0, i1]);
      v0 = v1; i0 = i1;
    }
    if (cells.size < 2) return;
    for (const lots of cells.values()) {
      const part = new THREE.BufferGeometry();
      const nv = lots.reduce((n, l) => n + l[1] - l[0], 0), index = new Uint32Array(lots.reduce((n, l) => n + l[3] - l[2], 0));
      for (const [key, at] of Object.entries(g.attributes)) {
        const a = new Float32Array(nv * at.itemSize);
        let o = 0;
        for (const [a0, a1] of lots) { a.set(at.array.subarray(a0 * at.itemSize, a1 * at.itemSize), o); o += (a1 - a0) * at.itemSize; }
        part.setAttribute(key, new THREE.BufferAttribute(a, at.itemSize));
      }
      let o = 0, base = 0;
      for (const [a0, a1, b0, b1] of lots) { for (let k = b0; k < b1; k++) index[o++] = g.index.array[k] - a0 + base; base += a1 - a0; }
      part.setIndex(new THREE.BufferAttribute(index, 1));
      part.computeBoundingBox(); part.computeBoundingSphere();
      const p = new THREE.Mesh(part, m.material);
      p.name = m.name; p.castShadow = m.castShadow; p.receiveShadow = m.receiveShadow; p.layers.mask = m.layers.mask;
      Object.assign(p.userData, m.userData);
      root.add(p);
    }
    root.remove(m); g.dispose();
  }
  return {
    mark(x, z) {
      const key = `${Math.floor(x / cell)},${Math.floor(z / cell)}`;
      for (const b of gb.bins.values()) (runs.get(b) || runs.set(b, []).get(b)).push([key, b.vc, b.i.length]);
    },
    flush() {
      const bins = [...gb.bins.values()].filter((b) => b.vc);       // the ones gb.flush makes a mesh of, in its order
      gb.flush(root, name).forEach((m, i) => cut(m, runs.get(bins[i])));
      runs = new Map();
    },
  };
}

/** hide(camera) before and show() after a render: the static meshes of `root` beyond `far` m of the camera left out. */
export function farCut(root, far = FAR) {
  const items = [], hidden = [];
  root.updateMatrixWorld(true);
  root.traverse((m) => {
    if (!m.isMesh || m.isInstancedMesh || !m.frustumCulled) return;
    if (!m.geometry.boundingBox) m.geometry.computeBoundingBox();
    const b = m.geometry.boundingBox.clone().applyMatrix4(m.matrixWorld);
    if (Math.max(b.max.x - b.min.x, b.max.z - b.min.z) > 500) return;       // the roads and other things as wide as the town
    items.push({ m, b, tall: b.max.y > TALL });
  });
  return {
    far, items,
    hide(camera) {
      if (!this.far || camera.position.y > LOW) return;
      const { x, z } = camera.position, tall = Math.max(this.far, FAR_TALL);
      for (const it of items) {
        const { m, b } = it;
        const d = Math.hypot(Math.max(b.min.x - x, 0, x - b.max.x), Math.max(b.min.z - z, 0, z - b.max.z));
        if (d > (it.tall ? tall : this.far) && m.visible) { m.visible = false; hidden.push(m); }
      }
    },
    show() { for (const m of hidden) m.visible = true; hidden.length = 0; },
  };
}
