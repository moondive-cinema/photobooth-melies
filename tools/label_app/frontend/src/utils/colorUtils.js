// sRGB → Oklab conversion (matches src/compositing_proto/core/colorspace.py)
// Used for client-side pixel info readout (RightPanel).

function srgbToLinearChannel(c) {
  return c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4);
}

export function srgbToLinear(r, g, b) {
  return [
    srgbToLinearChannel(r),
    srgbToLinearChannel(g),
    srgbToLinearChannel(b),
  ];
}

// Oklab matrices (Björn Ottosson, https://bottosson.github.io/posts/oklab/)
const M1 = [
  [0.4122214708, 0.5363325363, 0.0514459929],
  [0.2119034982, 0.6806995451, 0.1073969566],
  [0.0883024619, 0.2817188376, 0.6299787005],
];
const M2 = [
  [0.2104542553, 0.7936177850, -0.0040720468],
  [1.9779984951, -2.4285922050, 0.4505937099],
  [0.0259040371, 0.7827717662, -0.8086757660],
];

function cbrt(x) {
  return x >= 0 ? Math.cbrt(x) : -Math.cbrt(-x);
}

export function linearToOklab(r, g, b) {
  const l = M1[0][0] * r + M1[0][1] * g + M1[0][2] * b;
  const m = M1[1][0] * r + M1[1][1] * g + M1[1][2] * b;
  const s = M1[2][0] * r + M1[2][1] * g + M1[2][2] * b;
  const lc = cbrt(Math.max(l, 0));
  const mc = cbrt(Math.max(m, 0));
  const sc = cbrt(Math.max(s, 0));
  return [
    M2[0][0] * lc + M2[0][1] * mc + M2[0][2] * sc,
    M2[1][0] * lc + M2[1][1] * mc + M2[1][2] * sc,
    M2[2][0] * lc + M2[2][1] * mc + M2[2][2] * sc,
  ];
}

export function srgbToOklab(r, g, b) {
  const [lr, lg, lb] = srgbToLinear(r, g, b);
  return linearToOklab(lr, lg, lb);
}

// 8-bit sRGB (0-255) → Oklab + chroma + Luma709
export function pixelInfoFromRgb255(r, g, b) {
  const r1 = r / 255, g1 = g / 255, b1 = b / 255;
  const [L, a, lb] = srgbToOklab(r1, g1, b1);
  const C = Math.sqrt(a * a + lb * lb);
  const luma709 = 0.2126 * r1 + 0.7152 * g1 + 0.0722 * b1;
  return { L, a, b: lb, C, luma709 };
}

export function rgbToHex(r, g, b) {
  const h = (n) => Math.max(0, Math.min(255, n | 0)).toString(16).padStart(2, "0");
  return `#${h(r)}${h(g)}${h(b)}`.toUpperCase();
}
