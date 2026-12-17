import * as THREE from 'three';

export function createMaterials(textures) {
  const m = {};

  // Exterior paint: metallic graphite silver with clearcoat and metallic flake.
  m.paint = new THREE.MeshPhysicalMaterial({
    color: 0x8a919a,
    metalness: 0.82,
    roughness: 0.38,
    clearcoat: 0.85,
    clearcoatRoughness: 0.28,
    envMapIntensity: 1.12,
    normalMap: textures.flake,
    normalScale: new THREE.Vector2(0.018, 0.018),
  });

  m.paintDeep = new THREE.MeshPhysicalMaterial({
    color: 0x737a83,
    metalness: 0.82,
    roughness: 0.38,
    clearcoat: 0.85,
    clearcoatRoughness: 0.26,
    envMapIntensity: 1.12,
    normalMap: textures.flake,
    normalScale: new THREE.Vector2(0.018, 0.018),
  });

  m.chrome = new THREE.MeshStandardMaterial({
    color: 0xe9ecef,
    metalness: 1.0,
    roughness: 0.075,
    envMapIntensity: 1.35,
  });

  m.windowChrome = new THREE.MeshStandardMaterial({
    color: 0xcdd2d8,
    metalness: 1.0,
    roughness: 0.17,
    envMapIntensity: 1.1,
  });

  m.satin = new THREE.MeshStandardMaterial({
    color: 0xacb2b9,
    metalness: 0.95,
    roughness: 0.28,
    envMapIntensity: 1.15,
  });

  m.rail = new THREE.MeshStandardMaterial({
    color: 0x7b828a,
    metalness: 0.92,
    roughness: 0.3,
    envMapIntensity: 1.0,
  });

  m.rimSilver = new THREE.MeshStandardMaterial({
    color: 0xc1c6cd,
    metalness: 1.0,
    roughness: 0.2,
    envMapIntensity: 1.25,
  });

  m.rimDark = new THREE.MeshPhysicalMaterial({
    color: 0x0c0e11,
    metalness: 0.72,
    roughness: 0.24,
    clearcoat: 0.8,
    clearcoatRoughness: 0.16,
    envMapIntensity: 1.15,
  });

  m.glossBlack = new THREE.MeshPhysicalMaterial({
    color: 0x050608,
    metalness: 0.25,
    roughness: 0.1,
    clearcoat: 1.0,
    clearcoatRoughness: 0.025,
    envMapIntensity: 1.3,
  });

  m.matteBlack = new THREE.MeshStandardMaterial({
    color: 0x101214,
    metalness: 0.05,
    roughness: 0.82,
    envMapIntensity: 0.55,
  });

  m.cladding = new THREE.MeshStandardMaterial({
    color: 0x16181b,
    metalness: 0.05,
    roughness: 0.7,
    bumpMap: textures.fineGrain,
    bumpScale: 0.012,
    envMapIntensity: 0.65,
  });
  textures.fineGrain.repeat.set(5, 5);

  m.rubber = new THREE.MeshStandardMaterial({
    color: 0x0c0d0f,
    metalness: 0.0,
    roughness: 0.84,
    envMapIntensity: 0.4,
  });

  m.tire = new THREE.MeshStandardMaterial({
    color: 0x191a1d,
    metalness: 0.0,
    roughness: 0.8,
    bumpMap: textures.tread,
    bumpScale: 0.055,
    envMapIntensity: 0.45,
  });

  m.sidewall = new THREE.MeshStandardMaterial({
    map: textures.sidewall,
    color: 0xffffff,
    metalness: 0.05,
    roughness: 0.76,
    envMapIntensity: 0.45,
    polygonOffset: true,
    polygonOffsetFactor: -1,
    polygonOffsetUnits: -1,
  });

  m.brakeDisc = new THREE.MeshStandardMaterial({
    map: textures.brakeDisc,
    color: 0xffffff,
    metalness: 0.8,
    roughness: 0.38,
    envMapIntensity: 1.1,
  });

  m.caliper = new THREE.MeshStandardMaterial({
    color: 0x9aa1a8,
    metalness: 0.82,
    roughness: 0.34,
    envMapIntensity: 1.1,
  });

  m.well = new THREE.MeshStandardMaterial({
    color: 0x050607,
    metalness: 0.0,
    roughness: 0.95,
    side: THREE.DoubleSide,
  });

  // Glass variants.
  const glassBase = {
    color: 0x071017,
    metalness: 0.0,
    roughness: 0.03,
    clearcoat: 1.0,
    clearcoatRoughness: 0.018,
    envMapIntensity: 2.35,
    transparent: true,
    depthWrite: false,
    side: THREE.DoubleSide,
  };
  m.glass = new THREE.MeshPhysicalMaterial({ ...glassBase, opacity: 0.52 });
  m.windshield = new THREE.MeshPhysicalMaterial({ ...glassBase, color: 0x09131b, opacity: 0.33 });
  m.hatchGlass = new THREE.MeshPhysicalMaterial({ ...glassBase, color: 0x08121a, opacity: 0.5 });
  m.sunroof = new THREE.MeshPhysicalMaterial({
    ...glassBase,
    color: 0x08121a,
    opacity: 0.64,
    envMapIntensity: 2.4,
  });

  m.lensClear = new THREE.MeshPhysicalMaterial({
    color: 0xeaf1f7,
    metalness: 0.0,
    roughness: 0.025,
    clearcoat: 1.0,
    clearcoatRoughness: 0.02,
    envMapIntensity: 1.55,
    transparent: true,
    opacity: 0.15,
    depthWrite: false,
    side: THREE.DoubleSide,
  });

  m.lensTail = new THREE.MeshPhysicalMaterial({
    color: 0x4a070c,
    metalness: 0.15,
    roughness: 0.035,
    clearcoat: 1.0,
    clearcoatRoughness: 0.02,
    envMapIntensity: 1.7,
    transparent: true,
    opacity: 0.62,
    depthWrite: false,
    side: THREE.DoubleSide,
  });

  m.reflectorRed = new THREE.MeshStandardMaterial({
    color: 0x8a0c12,
    emissive: 0x2b0204,
    emissiveIntensity: 0.5,
    roughness: 0.25,
    metalness: 0.15,
  });

  // Luminaires (emissive intensity is animated by the light controls).
  m.headLED = new THREE.MeshStandardMaterial({
    color: 0x353a40,
    emissive: 0xe2efff,
    emissiveIntensity: 0.07,
    metalness: 0.25,
    roughness: 0.2,
  });
  m.drlLED = new THREE.MeshStandardMaterial({
    color: 0x3a4046,
    emissive: 0xe8f3ff,
    emissiveIntensity: 0.05,
    metalness: 0.2,
    roughness: 0.2,
  });
  m.tailLED = new THREE.MeshStandardMaterial({
    color: 0x4a0408,
    emissive: 0xff1622,
    emissiveIntensity: 0.07,
    metalness: 0.2,
    roughness: 0.22,
  });
  m.amberLED = new THREE.MeshStandardMaterial({
    color: 0x3a2a10,
    emissive: 0xff9a2e,
    emissiveIntensity: 0.05,
    metalness: 0.1,
    roughness: 0.3,
  });
  m.chromeDark = new THREE.MeshStandardMaterial({
    color: 0x4a4f56,
    metalness: 0.95,
    roughness: 0.22,
    envMapIntensity: 1.15,
  });

  // License plate / wordmark.
  m.plate = new THREE.MeshStandardMaterial({
    map: textures.plate,
    roughness: 0.36,
    metalness: 0.1,
  });
  textures.plate.wrapS = textures.plate.wrapT = THREE.ClampToEdgeWrapping;
  m.wordmark = new THREE.MeshBasicMaterial({
    map: textures.wordmark,
    transparent: true,
    depthWrite: false,
    polygonOffset: true,
    polygonOffsetFactor: -2,
    polygonOffsetUnits: -2,
  });

  // Interior.
  m.leather = new THREE.MeshPhysicalMaterial({
    color: 0x171413,
    metalness: 0.0,
    roughness: 0.5,
    sheen: 0.16,
    sheenColor: new THREE.Color(0x433a33),
    sheenRoughness: 0.65,
    bumpMap: textures.leatherBump,
    bumpScale: 0.008,
    envMapIntensity: 0.4,
  });
  textures.leatherBump.repeat.set(3, 3);

  m.leatherInsert = new THREE.MeshPhysicalMaterial({
    color: 0x25201d,
    metalness: 0.0,
    roughness: 0.62,
    sheen: 0.14,
    sheenColor: new THREE.Color(0x4c4138),
    sheenRoughness: 0.65,
    bumpMap: textures.perfBump,
    bumpScale: 0.014,
    envMapIntensity: 0.35,
  });
  textures.perfBump.repeat.set(4, 4);

  m.piping = new THREE.MeshStandardMaterial({
    color: 0x8c7962,
    roughness: 0.52,
    metalness: 0.05,
  });

  m.dash = new THREE.MeshPhysicalMaterial({
    color: 0x191a1c,
    metalness: 0.0,
    roughness: 0.58,
    bumpMap: textures.leatherBump,
    bumpScale: 0.004,
    envMapIntensity: 0.45,
  });

  m.doorTrim = new THREE.MeshPhysicalMaterial({
    color: 0x1d1b1a,
    metalness: 0.0,
    roughness: 0.55,
    sheen: 0.35,
    sheenColor: new THREE.Color(0x5c4b39),
    bumpMap: textures.leatherBump,
    bumpScale: 0.005,
    envMapIntensity: 0.4,
  });

  m.headliner = new THREE.MeshStandardMaterial({
    color: 0x2a2c30,
    metalness: 0.0,
    roughness: 0.94,
    envMapIntensity: 0.3,
  });

  m.carpet = new THREE.MeshStandardMaterial({
    color: 0x121315,
    metalness: 0.0,
    roughness: 0.97,
    envMapIntensity: 0.25,
  });

  m.plasticDark = new THREE.MeshStandardMaterial({
    color: 0x16181b,
    metalness: 0.05,
    roughness: 0.46,
    envMapIntensity: 0.55,
  });

  m.brushed = new THREE.MeshStandardMaterial({
    color: 0x8e949b,
    metalness: 0.85,
    roughness: 0.36,
    envMapIntensity: 0.85,
  });

  m.mirrorGlass = new THREE.MeshStandardMaterial({
    color: 0xb6c2cb,
    metalness: 1.0,
    roughness: 0.025,
    envMapIntensity: 1.5,
  });

  m.screenInfo = new THREE.MeshBasicMaterial({
    map: textures.infotainment,
    color: new THREE.Color().setScalar(1.12),
    toneMapped: false,
  });
  textures.infotainment.anisotropy = 16;

  m.screenCluster = new THREE.MeshBasicMaterial({
    map: textures.cluster,
    color: new THREE.Color().setScalar(1.08),
    toneMapped: false,
  });

  m.ambient = new THREE.MeshBasicMaterial({
    color: new THREE.Color().setRGB(0.42, 0.62, 1.0),
    toneMapped: false,
  });
  m.ambientWarm = new THREE.MeshBasicMaterial({
    color: new THREE.Color().setRGB(1.0, 0.62, 0.3),
    toneMapped: false,
  });
  m.lightLens = new THREE.MeshBasicMaterial({
    color: new THREE.Color().setRGB(1.3, 1.15, 0.9),
    toneMapped: false,
  });

  // Studio properties.
  m.platformTop = new THREE.MeshPhysicalMaterial({
    map: textures.floorDisc,
    color: 0xc9c8c4,
    roughness: 0.33,
    metalness: 0.0,
    clearcoat: 0.45,
    clearcoatRoughness: 0.24,
    envMapIntensity: 0.5,
  });
  m.platformEdge = new THREE.MeshStandardMaterial({
    color: 0x676c73,
    metalness: 0.88,
    roughness: 0.34,
    envMapIntensity: 0.9,
  });
  m.studioFloor = new THREE.MeshPhysicalMaterial({
    map: textures.studioFloor,
    color: 0xb8b7b3,
    roughness: 0.58,
    metalness: 0.0,
    clearcoat: 0.18,
    clearcoatRoughness: 0.42,
    envMapIntensity: 0.32,
  });
  textures.studioFloor.repeat.set(1, 1);

  return m;
}
