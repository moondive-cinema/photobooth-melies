// Validation rules — spec §4.2 / design guidelines §4.6 inline.
//
// Returns array of { kind: "ok" | "warn" | "fail", label, value, message }
// for inline display in LeftPanel aggregate area.

const WHITE_BOUNDS = [0.55, 0.95];
const BLACK_BOUNDS = [0.05, 0.40];
const MID_BOUNDS = [0.30, 0.70];
const L_STD_THRESHOLD = 0.05;
const C_MAX_THRESHOLD = 0.05;
const INLIER_THRESHOLD = 0.85;

function bounds(anchor) {
  if (anchor === "white") return WHITE_BOUNDS;
  if (anchor === "black") return BLACK_BOUNDS;
  return MID_BOUNDS;
}

/**
 * Validate aggregate + per-patch measurements for a single anchor.
 *
 * @param anchor "white" | "black" | "mid_gray"
 * @param aggregate {L, C, a, b, L_std_across_patches} | null
 * @param measurements [{L, C, inlier_ratio, pixel_count, ...}]
 */
export function validateAnchor(anchor, aggregate, measurements) {
  if (!aggregate || !measurements || measurements.length === 0) return [];
  const out = [];
  const [lo, hi] = bounds(anchor);

  // L bounds
  const L = aggregate.L;
  out.push({
    kind: L >= lo && L <= hi ? "ok" : "warn",
    label: "L",
    value: L.toFixed(3),
    message: L >= lo && L <= hi
      ? "in bounds"
      : `out of bounds [${lo}, ${hi}]`,
  });

  // L cross-patch consistency
  if (measurements.length > 1) {
    const std = aggregate.L_std_across_patches;
    out.push({
      kind: std < L_STD_THRESHOLD ? "ok" : "warn",
      label: "L_std",
      value: std.toFixed(3),
      message: std < L_STD_THRESHOLD
        ? "patches consistent"
        : "patches on different surfaces",
    });
  }

  // C max (white only)
  if (anchor === "white") {
    const cMax = Math.max(...measurements.map((m) => m.C || 0));
    out.push({
      kind: cMax < C_MAX_THRESHOLD ? "ok" : "warn",
      label: "C_max",
      value: cMax.toFixed(3),
      message: cMax < C_MAX_THRESHOLD
        ? "achromatic"
        : "colored surface suspected",
    });
  }

  // Per-patch inlier check (collapsed)
  const noisy = measurements.filter((m) => (m.inlier_ratio || 0) < INLIER_THRESHOLD).length;
  if (noisy > 0) {
    out.push({
      kind: "warn",
      label: "noise",
      value: `${noisy}/${measurements.length}`,
      message: "noisy patches detected",
    });
  }

  return out;
}

export function aggregateValidationKind(rules) {
  if (rules.some((r) => r.kind === "fail")) return "fail";
  if (rules.some((r) => r.kind === "warn")) return "warn";
  return "ok";
}
