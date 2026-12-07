// 信号機 — KeiSim's far-side overhead signals (Japanese horizontal 3-lamp heads on mast arms).
// Lamp states follow KeiSim's junction timing exactly (split phases: green -> yellow -> all-red),
// so for any sim time t the lit lamp matches keisim/roadnet.py Junction.signal_state().
import * as THREE from 'three';

export const TL = { RED: 0, YELLOW: 1, GREEN: 2 };

/** Same as keisim.roadnet.Junction.signal_state(phase, t). */
export function signalState(J, phase, t) {
  if (!J.signalized) return TL.GREEN;
  const per = J.green + J.yellow + (J.arrow || 0) + J.allred, T = per * J.phases;
  const tau = (((t + J.offset) % T) + T) % T;
  const k = Math.floor(tau / per);
  if (k !== phase) return TL.RED;
  const r = tau - k * per;
  return r < J.green ? TL.GREEN : r < J.green + J.yellow ? TL.YELLOW : TL.RED;
}

/** Same as keisim.roadnet.Junction.arrow_on(phase, t): the right arrow (TownConfig.right_arrow) of `phase` is lit. */
export function arrowOn(J, phase, t) {
  if (!J.signalized || !J.arrow) return false;
  const per = J.green + J.yellow + J.arrow + J.allred, T = per * J.phases;
  const tau = (((t + J.offset) % T) + T) % T;
  const r = tau - phase * per;
  return r >= J.green + J.yellow && r < J.green + J.yellow + J.arrow;
}

// lamp slots left -> right as seen by the driver: 青 (blue-green), 黄, 赤
const SLOT = [TL.GREEN, TL.YELLOW, TL.RED];
const LIT = { [TL.GREEN]: [0.25, 1.95, 1.45], [TL.YELLOW]: [2.3, 1.45, 0.2], [TL.RED]: [2.5, 0.32, 0.22] };
const DIM = { [TL.GREEN]: [0.03, 0.055, 0.05], [TL.YELLOW]: [0.065, 0.052, 0.03], [TL.RED]: [0.065, 0.03, 0.03] };   // unlit: near-black, as real LED lamps in daylight
// Lamp directivity: a real lamp (LEDs behind a visor) is bright only for the traffic it faces. A lit lamp fades from
// full at 30 deg off its axis to the unlit look at 60 deg, and is labelled lit only within 45 deg, so heads facing
// other approaches do not look lit from the side (keisim/render/camera.py uses the same rule).
const COS_FULL = Math.cos(Math.PI / 6), COS_ZERO = Math.cos(Math.PI / 3), COS_LABEL = Math.cos(Math.PI / 4);

export function build(ctx) {
  const T = ctx.town;
  const jById = new Map(T.junctions.map(j => [j.id, j]));
  const SCALE = ctx.signalScale || 1;            // >1 in ego mode (legibility at low camera resolution)
  const mPole = ctx.mat.toon('#b4bbc1', { paint: 0.04 });
  const mHousing = ctx.mat.toon('#9aa3aa', { paint: 0.04 });
  const mFace = ctx.mat.toon('#3d3a48', { paint: 0.02 });
  const mBase = ctx.mat.toon('#bdbcb5', { paint: 0.05 });
  const root = new THREE.Group(); root.name = 'signals';
  const K = ctx.kit(root);
  const lamps = [];                                    // {signal, junction, slot, matrix}
  const arrows = [];                                   // right arrows: {J, phase, local, head}
  const up = new THREE.Vector3(0, 1, 0);

  for (const s of T.signals) {
    const J = jById.get(s.junction); if (!J) continue;
    const [px, pz] = s.poleP, [hx, hz] = s.headP;
    const g0 = ctx.L.heightAt(px, pz);
    const armY = s.z + 0.55, headY = s.z;
    // mast + footing
    K.cyl(0.26, 0.26, 0.12, mBase, [px, g0 + 0.06, pz], null, 12);
    K.cyl(0.095, 0.12, armY + 0.35 - g0, mPole, [px, g0 + (armY + 0.35 - g0) / 2, pz], null, 10);
    // mast arm: from the pole to just past the head, with a slight upward sweep
    const dx = hx - px, dz = hz - pz, len = Math.hypot(dx, dz);
    if (len > 0.3) {
      const arm = new THREE.Mesh(new THREE.CylinderGeometry(0.055, 0.075, len + 0.3, 8), mPole);
      arm.position.set((px + hx) / 2 + dx / len * 0.15, armY, (pz + hz) / 2 + dz / len * 0.15);
      arm.quaternion.setFromUnitVectors(up, new THREE.Vector3(dx / len, 0, dz / len));
      arm.castShadow = true; arm.receiveShadow = true; root.add(arm);
      K.box(0.06, armY - headY - 0.2, 0.06, mPole, [hx, (armY + headY + 0.2) / 2, hz]);   // hanger
    }
    // head: housing, face plate, three visors; local +Z faces the approaching traffic
    const head = K.group([hx, headY, hz], s.rotY);
    head.scale.setScalar(SCALE);
    const k = ctx.kit(head);
    k.rbox(1.28, 0.46, 0.2, 0.06, mHousing, [0, 0, 0]);
    k.box(1.2, 0.38, 0.02, mFace, [0, 0, 0.105]);
    for (let i = 0; i < 3; i++) {
      const x = (i - 1) * 0.4;
      k.box(0.34, 0.03, 0.22, mHousing, [x, 0.17, 0.2], [0.22, 0, 0]);             // visor (庇)
      for (const sx of [-1, 1]) k.box(0.02, 0.2, 0.18, mHousing, [x + sx * 0.165, 0.08, 0.19]);
      lamps.push({ J, phase: s.phase, slot: SLOT[i], local: new THREE.Vector3(x, 0, 0.118), head });
    }
    if (s.arrow) {          // right arrow (右折矢印): a small housing under the red lamp, a green arrow lamp
      k.rbox(0.44, 0.4, 0.2, 0.05, mHousing, [0.4, -0.45, 0]);
      k.box(0.38, 0.33, 0.02, mFace, [0.4, -0.45, 0.105]);
      arrows.push({ J, phase: s.phase, local: new THREE.Vector3(0.4, -0.45, 0.118), head });
    }
  }
  // 止まれ signs (real towns, keisim Town.stop_sign_posts): a red inverted triangle with a white rim on a post,
  // the same size as KeiSim's (0.75 m, rim 0.9 m) and unscaled; local +Z faces the approaching driver
  const mRed = ctx.mat.toon('#c8282d', { paint: 0.03 });
  const mWhite = ctx.mat.toon('#ebebe8', { paint: 0.03 });
  const mBack = ctx.mat.toon('#7d7d78', { paint: 0.03 });
  const tri = (a) => {
    const h = a * Math.sqrt(3) / 2, sh = new THREE.Shape();
    sh.moveTo(-a / 2, h / 3); sh.lineTo(a / 2, h / 3); sh.lineTo(0, -2 * h / 3); sh.closePath();
    return new THREE.ShapeGeometry(sh);
  };
  const gRim = tri(0.9), gRed = tri(0.75);
  const stopText = T.data.hills && ctx.mat.toon('#ffffff', {
    map: ctx.tex.draw(256, 96, (c) => {
      c.textAlign = 'center'; c.textBaseline = 'middle'; c.fillStyle = 'white';
      c.font = '900 82px "Noto Sans JP", sans-serif'; c.fillText('止まれ', 128, 46);
    }, { key: 'hills-stop' }), alphaTest: .45, paint: 0,
  });
  for (const s of T.stopSigns || []) {
    const [px, pz] = s.poleP;
    const g0 = ctx.L.heightAt(px, pz);
    K.cyl(0.035, 0.035, s.z + 0.2, mPole, [px, g0 + (s.z + 0.2) / 2, pz], null, 8);
    const sign = K.group([px, g0 + s.z, pz], s.rotY);
    if (stopText) ctx.noOutline(ctx.kit(sign).plane(.43, .16, stopText, [0, .067, .051]));
    for (const [geo, mat, z, ry] of [[gRim, mBack, 0.035, Math.PI], [gRim, mWhite, 0.04, 0], [gRed, mRed, 0.045, 0]]) {
      const m = new THREE.Mesh(geo, mat);
      m.position.set(0, 0, z); m.rotation.y = ry;
      m.castShadow = true; m.receiveShadow = true;
      sign.add(m);
    }
  }
  ctx.addStatic(root);

  // lamps: one instanced mesh, colours updated from the junction timing
  root.updateMatrixWorld(true);
  const disc = new THREE.CircleGeometry(0.15, 20);
  const mLamp = new THREE.MeshBasicMaterial({ color: '#ffffff', toneMapped: false });
  const inst = new THREE.InstancedMesh(disc, mLamp, Math.max(1, lamps.length));
  inst.name = 'signal-lamps';
  const m4 = new THREE.Matrix4(), col = new THREE.Color();
  const lampPos = [], lampNrm = [];
  lamps.forEach((l, i) => {
    const world = l.head.localToWorld(l.local.clone());
    m4.makeRotationY(l.head.rotation.y).scale(new THREE.Vector3(SCALE, SCALE, SCALE)).setPosition(world);
    inst.setMatrixAt(i, m4);
    inst.setColorAt(i, col.setRGB(...DIM[l.slot]));
    lampPos.push(world);
    lampNrm.push(new THREE.Vector3(0, 0, 1).applyQuaternion(l.head.getWorldQuaternion(new THREE.Quaternion())));
  });
  inst.count = lamps.length;
  // semantic label colours (src/ego.js): lit lamp -> tl_red / tl_yellow / tl_green, unlit -> pole
  const LABEL = { [TL.RED]: 8, [TL.YELLOW]: 9, [TL.GREEN]: 10 };
  const labelCol = new THREE.InstancedBufferAttribute(new Float32Array(Math.max(1, lamps.length) * 3), 3);
  for (let i = 0; i < lamps.length; i++) labelCol.setXYZ(i, 7 / 255, 0, 0);
  inst.userData.labelColors = labelCol;
  inst.castShadow = false; inst.receiveShadow = false;
  ctx.noOutline(inst);
  ctx.add(inst);
  // right arrows: an arrow shape pointing to the driver's right (head local +x: SLOT puts 赤 there), lit with the green
  // lamps' colour while arrowOn
  let ainst = null, aLabel = null;
  const aPos = [], aNrm = [];
  if (arrows.length) {
    const sh = new THREE.Shape();
    sh.moveTo(-0.12, -0.035); sh.lineTo(0.02, -0.035); sh.lineTo(0.02, -0.1); sh.lineTo(0.13, 0);
    sh.lineTo(0.02, 0.1); sh.lineTo(0.02, 0.035); sh.lineTo(-0.12, 0.035); sh.closePath();
    const geo = new THREE.ShapeGeometry(sh);
    ainst = new THREE.InstancedMesh(geo, mLamp, arrows.length);
    ainst.name = 'signal-arrows';
    arrows.forEach((a, i) => {
      const world = a.head.localToWorld(a.local.clone());
      m4.makeRotationY(a.head.rotation.y).scale(new THREE.Vector3(SCALE, SCALE, SCALE)).setPosition(world);
      ainst.setMatrixAt(i, m4);
      ainst.setColorAt(i, col.setRGB(...DIM[TL.GREEN]));
      aPos.push(world);
      aNrm.push(new THREE.Vector3(0, 0, 1).applyQuaternion(a.head.getWorldQuaternion(new THREE.Quaternion())));
    });
    aLabel = new THREE.InstancedBufferAttribute(new Float32Array(arrows.length * 3), 3);
    for (let i = 0; i < arrows.length; i++) aLabel.setXYZ(i, 7 / 255, 0, 0);
    ainst.userData.labelColors = aLabel;
    ainst.castShadow = false; ainst.receiveShadow = false;
    ctx.noOutline(ainst);
    ctx.add(ainst);
  }
  const cam = new THREE.Vector3(), toCam = new THREE.Vector3();
  ctx.onUpdate((dt, t) => {
    // colours follow the junction timing and, through the directivity, the camera position (every frame)
    ctx.camera.getWorldPosition(cam);
    for (let i = 0; i < lamps.length; i++) {
      const l = lamps[i];
      let f = 0, label = 7;
      if (signalState(l.J, l.phase, t) === l.slot) {
        toCam.subVectors(cam, lampPos[i]);
        const d = toCam.length();
        const c = d > 1e-6 ? toCam.dot(lampNrm[i]) / d : 1;
        f = Math.min(1, Math.max(0, (c - COS_ZERO) / (COS_FULL - COS_ZERO)));
        if (c >= COS_LABEL) label = LABEL[l.slot];
      }
      const lit = LIT[l.slot], dim = DIM[l.slot];
      inst.setColorAt(i, col.setRGB(dim[0] + f * (lit[0] - dim[0]), dim[1] + f * (lit[1] - dim[1]), dim[2] + f * (lit[2] - dim[2])));
      labelCol.setXYZ(i, label / 255, 0, 0);
    }
    if (inst.instanceColor) inst.instanceColor.needsUpdate = true;
    labelCol.needsUpdate = true;
    for (let i = 0; i < arrows.length; i++) {
      const a = arrows[i];
      let f = 0, label = 7;
      if (arrowOn(a.J, a.phase, t)) {
        toCam.subVectors(cam, aPos[i]);
        const d = toCam.length();
        const c = d > 1e-6 ? toCam.dot(aNrm[i]) / d : 1;
        f = Math.min(1, Math.max(0, (c - COS_ZERO) / (COS_FULL - COS_ZERO)));
        if (c >= COS_LABEL) label = LABEL[TL.GREEN];
      }
      const lit = LIT[TL.GREEN], dim = DIM[TL.GREEN];
      ainst.setColorAt(i, col.setRGB(dim[0] + f * (lit[0] - dim[0]), dim[1] + f * (lit[1] - dim[1]), dim[2] + f * (lit[2] - dim[2])));
      aLabel.setXYZ(i, label / 255, 0, 0);
    }
    if (ainst) { if (ainst.instanceColor) ainst.instanceColor.needsUpdate = true; aLabel.needsUpdate = true; }
  });
  ctx.services.signals = { count: T.signals.length, lamps: lamps.length, arrows: arrows.length,
                          stopSigns: (T.stopSigns || []).length };
}
