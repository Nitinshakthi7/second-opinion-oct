import * as T from './vendor/three/three.module.min.js';

const smooth = T.MathUtils.smoothstep;
const half = Math.PI / 2;
export function makeScene(host, maps) {
  const canvas = document.createElement('canvas');
  const context = canvas.getContext('webgl2', { alpha: true, antialias: true });
  if (!context) return null;
  const renderer = new T.WebGLRenderer({ canvas, context, alpha: true, antialias: true });
  const scene = new T.Scene();
  const camera = new T.PerspectiveCamera((2 * Math.atan(0.25) * 180) / Math.PI, 1, 0.05, 12);
  camera.position.z = 4;

  const iris = new T.Group(),
    globe = new T.Group(),
    layers = new T.Group();
  scene.add(iris, globe, layers);
  function mesh(parent, geometry, material) {
    const m = new T.Mesh(geometry, material);
    parent.add(m);
    return m;
  }
  const maps3D = maps.map((image) => {
    const map = new T.CanvasTexture(image);
    map.colorSpace = T.SRGBColorSpace;
    return map;
  });
  const print = (i) =>
    new T.MeshBasicMaterial({ map: maps3D[i], side: T.DoubleSide, transparent: true, depthWrite: false });
  const solid = (color, shine = 25) =>
    new T.MeshPhongMaterial({ color, shininess: shine, side: T.DoubleSide });
  const front = new T.RingGeometry(0.0001, 0.812, 160, 32);
  const pos = front.attributes.position,
    uv = front.attributes.uv;
  for (let i = 0; i < pos.count; i++) {
    const x = pos.getX(i) / 0.812,
      y = pos.getY(i) / 0.812;
    uv.setXY(i, 0.5 + x * 0.5, 0.5 + y * 0.5);
    pos.setZ(i, 0.107 * (1 - x * x - y * y));
  }
  mesh(iris, front, print(0)).renderOrder = 4;
  const cornea = mesh(
    iris,
    new T.SphereGeometry(1.07, 80, 32, 0, 2 * Math.PI, 0, 0.85),
    new T.MeshPhongMaterial({
      color: 0x000000,
      transparent: true,
      blending: T.AdditiveBlending,
      specular: 0xfff5de,
      shininess: 90,
      depthWrite: false,
    }),
  );
  cornea.rotation.x = half;
  cornea.position.z = -0.84;
  cornea.renderOrder = 5;
  const key = new T.DirectionalLight(0xfff9ef, 1.8);
  const fill = new T.DirectionalLight(0xffcca0, 0.8);
  fill.position.set(2, -2, 1);
  scene.add(key, fill, new T.AmbientLight(0xfff6e9, 1.26));

  // Sagittal cut. Each shell occupies the far half of the globe, with its
  // own visible annular edge. The lens and optic nerve follow the same axis.
  function shell(radius, inner, outer, rim) {
    const skin = mesh(
      globe,
      new T.SphereGeometry(radius, 96, 44, 0, Math.PI * 2, half, half),
      solid(outer),
    );
    skin.rotation.z = -half;
    const edge = mesh(globe, new T.RingGeometry(inner, radius, 128), solid(rim));
    edge.rotation.y = half;
  }
  shell(0.795, 0.744, 0xe9d8be, 0xffedd0);
  shell(0.743, 0.708, 0x702f20, 0x87321c);
  shell(0.707, 0.681, 0xd07c38, 0xf6bb60);
  // Project the vascular map across the inner bowl without wrapping the vessel centre.
  const bowl = new T.SphereGeometry(0.68, 96, 48, 0, 2 * Math.PI, half, half);
  const points = bowl.attributes.position;
  for (let i = 0; i < points.count; i++) {
    bowl.attributes.uv.setXY(i, 0.5 + points.getX(i) * 0.62, 0.5 + points.getZ(i) * 0.62);
  }
  mesh(globe, bowl, new T.MeshBasicMaterial({ map: maps3D[1], side: T.DoubleSide })).rotation.z = -half;
  const nerve = mesh(globe, new T.CylinderGeometry(0.101, 0.068, 0.51, 32), solid(0xe6b57b));
  nerve.rotation.x = half;
  nerve.position.set(-0.04, -0.033, -0.94);
  const lens = mesh(globe, new T.SphereGeometry(1, 48, 32), solid(0xe3dfc7, 95));
  lens.scale.set(0.235, 0.27, 0.102);
  lens.position.z = 0.49;
  const support = mesh(globe, new T.TorusGeometry(0.304, 0.037, 16, 80), solid(0x652e20));
  support.position.z = 0.567;
  const beam = mesh(
    globe,
    new T.PlaneGeometry(1.23, 1.33),
    new T.MeshBasicMaterial({
      color: 0xffd475,
      transparent: true,
      opacity: 0.22,
      side: T.DoubleSide,
      depthWrite: false,
    }),
  );
  beam.rotation.x = half;
  beam.add(
    new T.LineSegments(new T.EdgesGeometry(beam.geometry), new T.LineBasicMaterial({ color: 0xfff4bc })),
  );
  for (let i = 0; i < 7; i++) {
    const plane = mesh(layers, new T.PlaneGeometry(1.28, 0.92), print(2));
    plane.renderOrder = i;
  }
  // Fade only in the short handoff between the opaque cutaway and the scan.
  const materials = [];
  globe.traverse((m) => {
    if (m.material) materials.push([m.material, m.material.opacity, m.material.transparent]);
  });
  host.replaceChildren(canvas);
  let size = 0;
  return (t, dx, dy, turn, tilt, intro) => {
    const pixels = Math.max(1, Math.round(host.clientWidth * Math.min(devicePixelRatio, 1.7)));
    if (size !== pixels) {
      renderer.setSize(pixels, pixels, false);
      size = pixels;
    }
    key.position.set(-2 + dx * 1.1, 2.5 - dy, 2);
    const cut = smooth(t, 0.1, 0.91),
      fade = 1 - smooth(t, 1.21, 1.8);
    const angle = turn + dx * 0.038 - 0.94 * cut + 0.68 * intro;
    const pitch = tilt - dy * 0.035 - 0.12 * cut;
    const scale = 1 - 0.15 * cut;
    globe.rotation.set(pitch, angle, 0.08 * cut);
    globe.position.x = -0.075 * cut;
    globe.scale.setScalar(scale);
    globe.visible = t > 0.16 && fade > 0;
    globe.position.z = -(1 - smooth(t, 0.16, 0.74)) * 1.05;
    const opacity = smooth(t, 0.16, 0.65) * fade;
    for (const [mat, base, transparent] of materials) {
      mat.opacity = base * opacity;
      mat.transparent = transparent || opacity < 1;
    }
    beam.position.y = 0.45 - 0.87 * smooth(t, 0.69, 1.34);
    iris.visible = fade > 0;
    iris.scale.setScalar((1 - 0.602 * cut) * scale);
    iris.quaternion.copy(globe.quaternion);
    iris.position.set(0, 0, 0.664 * cut * scale).applyQuaternion(iris.quaternion);
    iris.position.x += globe.position.x;
    iris.children[0].material.opacity = fade;
    cornea.material.opacity = 0.22 * fade;
    layers.visible = t > 1.22 && t < 2.88;
    if (layers.visible) {
      const open = smooth(t, 1.22, 1.92) * (1 - smooth(t, 2.1, 2.78));
      layers.rotation.set(0.3 * open + tilt, -0.6 * open + turn + dx * 0.075, -0.08 * open);
      layers.children.forEach((plane, i) => {
        plane.position.z = (i - 3) * 0.155 * open;
        plane.material.opacity = (i === 6 ? 1 : 0.38) * smooth(t, 1.22, 1.81) * (1 - smooth(t, 2.44, 2.87));
      });
    }
    renderer.render(scene, camera);
  };
}
