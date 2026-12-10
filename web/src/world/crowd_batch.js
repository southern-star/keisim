import * as THREE from 'three';

// Keep the original rigs as pose sources. Multi-draw submits their opaque parts together
// while Three still culls each part separately for the main, pilot and shadow cameras.
export function crowdBatch(root, materials) {
  const batches = [];
  const rigs = new Set();
  const relative = new THREE.Matrix4(), inverseRoot = new THREE.Matrix4();

  function clear() {
    for (const { mesh } of batches) { mesh.removeFromParent(); mesh.dispose(); }
    batches.length = 0;
    rigs.clear();
  }

  function rebuild(peds, bikes) {
    clear();
    const groups = new Map();
    for (const slots of [peds, bikes]) {
      for (const { g } of slots) {
        rigs.add(g);
        g.traverse(part => {
          // Fine bicycle parts have their own distance switch and outline layer.
          if (!part.isMesh || !part.castShadow) return;
          let parent = part;
          while (parent.userData.sem === undefined) parent = parent.parent;
          const sem = parent.userData.sem;
          const src = part.material;
          const mat = src.vertexColors ? src : materials.toon('#ffffff', { paint: src.userData.toon.paint });
          const key = [sem, mat.uuid, !!part.geometry.index].join('|');
          if (!groups.has(key)) groups.set(key, { sem, mat, parts: [] });
          groups.get(key).parts.push({ g, part });
        });
      }
    }
    for (const { sem, mat, parts } of groups.values()) {
      const ids = new Map(parts.map(({ part }) => [part.geometry, 0]));
      let vertices = 0, indices = 0;
      for (const geo of ids.keys()) {
        vertices += geo.attributes.position.count;
        indices += geo.index?.count ?? 0;
      }
      const mesh = new THREE.BatchedMesh(parts.length, vertices, indices, mat);
      mesh.castShadow = mesh.receiveShadow = true;
      mesh.frustumCulled = false; // the aggregate bounds change whenever someone moves
      mesh.sortObjects = false;   // all these surfaces are opaque
      mesh.userData.sem = sem;
      for (const geo of ids.keys()) ids.set(geo, mesh.addGeometry(geo));
      for (const entry of parts) {
        const part = entry.part;
        entry.id = mesh.addInstance(ids.get(part.geometry));
        if (!part.material.vertexColors) mesh.setColorAt(entry.id, part.material.color);
        part.visible = false;
      }
      root.add(mesh);
      batches.push({ mesh, parts });
    }
  }

  function update() {
    root.updateWorldMatrix(true, false);
    inverseRoot.copy(root.matrixWorld).invert();
    for (const g of rigs) if (g.visible) g.updateWorldMatrix(true, true);
    for (const { mesh, parts } of batches) {
      for (const { id, g, part } of parts) {
        mesh.setVisibleAt(id, g.visible);
        if (g.visible) mesh.setMatrixAt(id, relative.multiplyMatrices(inverseRoot, part.matrixWorld));
      }
    }
  }
  return { rebuild, update, clear };
}
