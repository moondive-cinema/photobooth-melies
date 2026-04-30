#!/usr/bin/env python3
"""tools/verify_bg_catalog.py — Phase 1.5 8 BG 카탈로그 자동 검증.

작업 흐름
---------
1. 작업 시작 전: baseline 저장
       python -m tools.verify_bg_catalog baseline

2. Commit별 검증:
       python -m tools.verify_bg_catalog commit2
       python -m tools.verify_bg_catalog commit3

   (Commit 1 — confidence weight bug fix — deferred to v1.7+;
    §4.1 phase1_summary 참조.)

3. 전체 검증 (한 번에):
       python -m tools.verify_bg_catalog all

4. Phase 1.5 완료 후 표 갱신용 보고서 (phase1_summary §3.1, §3.4):
       python -m tools.verify_bg_catalog report

매핑 변경
---------
파일명이 변경되거나 sunset_beach 파일이 식별되면 BG_CATALOG dict 수정.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

# 프로젝트 import
from compositing_proto.core.color_analysis import analyze_bg


# ═══════════════════════════════════════════════════════════════════════════
# BG 카탈로그 매핑 — 파일명 변경 시 여기만 수정
# ═══════════════════════════════════════════════════════════════════════════

BG_ROOT = Path(__file__).parent.parent / "data" / "bg_candidates"

# Baseline (phase1_summary §3.1)와 매핑되는 파일 경로
# 확인 필요한 매핑은 # ⚠️ 주석으로 표기
BG_CATALOG: dict[str, str | None] = {
    "alpine_lake":
        "alpine-lake-2026-03-17-00-34-06-utc.jpg",
    "brick_gallery":
        "brick-gallery-interior-with-empty-wall-city-view-2026-03-26-04-52-41-utc.jpg",
    "garden_arch":  # ⚠️ "arbors in a courtyard" = garden arch 추정
        "a-view-of-arbors-in-a-courtyard-in-seatac-washing-2026-04-14-01-41-52-utc.jpg",
    "sunset_beach":
        "ab83195d-9db8-460d-8d52-26381e2f8b6b-2026-04-29.jpeg",
    "golden_landscape":  # ⚠️ "rolling green landscape" — golden hour인지 시각 확인 필요
        "rolling-green-landscape-with-mountains-and-blue-sk-2026-03-24-04-02-49-utc.jpg",
    "dining_room":
        "modern-dining-room-with-table-and-chairs-2026-03-18-12-12-03-utc.jpg",
    "xmas_tree":
        "christmas-tree-by-window-on-winter-day-2026-03-20-06-16-35-utc.JPG",
    "green_wall":
        "cabinet-for-tv-mockup-in-warm-tones-have-green-wal-2026-03-24-07-16-40-utc.jpg",
}


# ═══════════════════════════════════════════════════════════════════════════
# Phase 1 baseline 측정값 (phase1_summary §3.1)
# ═══════════════════════════════════════════════════════════════════════════

BASELINE_PHASE_1 = {
    "alpine_lake":      {"cast_a": -0.006, "cast_b": -0.012, "cast_confidence": 0.94},
    "brick_gallery":    {"cast_a": +0.013, "cast_b": +0.008, "cast_confidence": 0.27},
    "garden_arch":      {"cast_a": -0.014, "cast_b": +0.034, "cast_confidence": 0.41},
    "sunset_beach":     {"cast_a": +0.025, "cast_b": +0.067, "cast_confidence": 0.00},
    "golden_landscape": {"cast_a": -0.014, "cast_b": +0.045, "cast_confidence": 0.00},
    "dining_room":      {"cast_a": +0.023, "cast_b": +0.064, "cast_confidence": 0.00},
    "xmas_tree":        {"cast_a": +0.066, "cast_b": +0.071, "cast_confidence": 0.00},
    "green_wall":       {"cast_a": +0.002, "cast_b": +0.015, "cast_confidence": 0.36},
}


# ═══════════════════════════════════════════════════════════════════════════
# Commit별 합격 기준
# ═══════════════════════════════════════════════════════════════════════════

# Commit 1 (confidence weight bug fix) — deferred to v1.7+. 자세한 내용은
# phase1_summary §4.1 참조. 관련 검증 함수와 conf 범위 표 제거됨.

# 단일 cast 회귀 임계 (sub-cast/RGB zone 추가가 단일 cast 변경 안 함 검증)
CAST_REGRESSION_TOLERANCE = 0.005

# Commit 2: sub-cast 거리 임계
SUBCAST_DIVERGENCE_THRESHOLD = 0.02

# Commit 2: 각 BG의 sub-cast 기대 동작
COMMIT_2_EXPECTATIONS: dict[str, dict[str, bool]] = {
    "alpine_lake":      {"single_illuminant": True},   # ambient ≈ direct
    "green_wall":       {"single_illuminant": True},   # 거의 균일 D65
    "sunset_beach":     {"diverges": True},            # ambient ≠ direct
    "golden_landscape": {"diverges": True},
    "dining_room":      {"direct_nan": True},          # bright cue 비활성
    # brick_gallery, garden_arch, xmas_tree: 어느 패턴이든 OK (예측 어려움)
}


# ═══════════════════════════════════════════════════════════════════════════
# Helpers
# ═══════════════════════════════════════════════════════════════════════════

def _load_srgb(path: Path) -> np.ndarray:
    """JPEG/PNG → float32 sRGB [0, 1]."""
    img = Image.open(path).convert("RGB")
    return np.asarray(img, dtype=np.float32) / 255.0


def _resolve_path(filename: str | None) -> Path | None:
    """카탈로그 파일명 → 절대 경로. 미식별/미존재면 None."""
    if filename is None:
        return None
    path = BG_ROOT / filename
    if not path.exists():
        return None
    return path


def _format_pf(passed: bool, value: float, lo: float, hi: float, *, marker: str = "") -> str:
    mark = "✅" if passed else "❌"
    return f"{mark} {value:.3f}  expected [{lo:.2f}, {hi:.2f}]{marker}"


def _subcast_distance(bg) -> float | None:
    """ambient ↔ direct 거리. direct=NaN이면 None."""
    if np.isnan(bg.direct_cast_a) or np.isnan(bg.direct_cast_b):
        return None
    da = bg.ambient_cast_a - bg.direct_cast_a
    db = bg.ambient_cast_b - bg.direct_cast_b
    return float((da * da + db * db) ** 0.5)


# ═══════════════════════════════════════════════════════════════════════════
# Verification commands
# ═══════════════════════════════════════════════════════════════════════════

def verify_commit_2() -> bool:
    """Commit 2: ambient/direct sub-cast 합격 기준."""
    print("=" * 76)
    print("Commit 2 — Ambient/Direct Sub-cast Separation")
    print("=" * 76)

    all_passed = True
    for label in BG_CATALOG:
        path = _resolve_path(BG_CATALOG[label])
        if path is None:
            print(f"⏭️  {label:20s} SKIPPED (file not found)")
            continue

        bg = analyze_bg(_load_srgb(path))

        # 1. 단일 cast 회귀 (Commit 1과 동일한지)
        baseline = BASELINE_PHASE_1[label]
        cast_a_drift = abs(bg.cast_a - baseline["cast_a"])
        cast_b_drift = abs(bg.cast_b - baseline["cast_b"])
        regression_ok = (
            cast_a_drift < CAST_REGRESSION_TOLERANCE
            and cast_b_drift < CAST_REGRESSION_TOLERANCE
        )

        # 2. Sub-cast 출력
        amb = f"({bg.ambient_cast_a:+.4f}, {bg.ambient_cast_b:+.4f})  c={bg.ambient_confidence:.2f}"
        if np.isnan(bg.direct_cast_a):
            dir_str = f"NaN  c={bg.direct_confidence:.3f}"
            dist_str = ""
        else:
            dir_str = f"({bg.direct_cast_a:+.4f}, {bg.direct_cast_b:+.4f})  c={bg.direct_confidence:.2f}"
            dist = _subcast_distance(bg)
            dist_str = f"  dist={dist:.4f}"

        # 3. Expectation 체크
        exp = COMMIT_2_EXPECTATIONS.get(label, {})
        check_marks = []

        if not regression_ok:
            check_marks.append(
                f"❌ cast regression (Δa={cast_a_drift:.4f}, Δb={cast_b_drift:.4f})"
            )
            all_passed = False

        if exp.get("direct_nan"):
            if not np.isnan(bg.direct_cast_a):
                check_marks.append("❌ Expected direct=NaN")
                all_passed = False
            else:
                check_marks.append("✅ direct=NaN as expected")

        if exp.get("single_illuminant"):
            dist = _subcast_distance(bg)
            if dist is None:
                check_marks.append("⚠️  single illuminant expected, but direct=NaN")
            elif dist > SUBCAST_DIVERGENCE_THRESHOLD:
                check_marks.append(f"❌ Expected ambient ≈ direct, dist={dist:.4f}")
                all_passed = False
            else:
                check_marks.append(f"✅ ambient ≈ direct, dist={dist:.4f}")

        if exp.get("diverges"):
            dist = _subcast_distance(bg)
            if dist is None:
                check_marks.append("⚠️  divergence expected, but direct=NaN")
            elif dist < SUBCAST_DIVERGENCE_THRESHOLD:
                check_marks.append(f"❌ Expected divergence, dist={dist:.4f}")
                all_passed = False
            else:
                check_marks.append(f"✅ diverges, dist={dist:.4f}")

        # 출력
        print(f"  {label:20s} ambient={amb}")
        print(f"  {'':20s} direct ={dir_str}{dist_str}")
        for mark in check_marks:
            print(f"  {'':20s}   {mark}")

    print()
    summary = "✅ Commit 2 PASS" if all_passed else "❌ Commit 2 FAIL — 위 ❌ 항목 확인"
    print(summary)
    return all_passed


def verify_commit_3() -> bool:
    """Commit 3: RGB zone cast 합격 기준."""
    print("=" * 76)
    print("Commit 3 — RGB Zone Cast")
    print("=" * 76)

    all_passed = True
    for label in BG_CATALOG:
        path = _resolve_path(BG_CATALOG[label])
        if path is None:
            print(f"⏭️  {label:20s} SKIPPED (file not found)")
            continue

        bg = analyze_bg(_load_srgb(path))

        # 9 RGB zone 값 정상 범위 + NaN 없음
        rgb_values = [
            bg.shadow_r, bg.shadow_g, bg.shadow_b,
            bg.midtone_r, bg.midtone_g, bg.midtone_b,
            bg.highlight_r, bg.highlight_g, bg.highlight_b,
        ]
        in_range = all(0.0 <= v <= 1.0 for v in rgb_values)
        no_nan = not any(np.isnan(v) for v in rgb_values)

        if not (in_range and no_nan):
            print(f"  ❌ {label:20s} invalid RGB zone values (range/NaN)")
            all_passed = False
            continue

        # Zone luminance 단조성 sanity (shadow_avg < midtone_avg < highlight_avg)
        s_gray = (bg.shadow_r + bg.shadow_g + bg.shadow_b) / 3
        m_gray = (bg.midtone_r + bg.midtone_g + bg.midtone_b) / 3
        h_gray = (bg.highlight_r + bg.highlight_g + bg.highlight_b) / 3
        monotonic = s_gray < m_gray < h_gray

        # 단일 cast 회귀 (Commit 2와 같은 결과여야 함)
        baseline = BASELINE_PHASE_1[label]
        cast_a_drift = abs(bg.cast_a - baseline["cast_a"])
        regression_ok = cast_a_drift < CAST_REGRESSION_TOLERANCE

        all_passed = all_passed and monotonic and regression_ok

        mark = "✅" if (monotonic and regression_ok) else "❌"
        print(
            f"  {mark} {label:20s} "
            f"S={s_gray:.3f}  M={m_gray:.3f}  H={h_gray:.3f}  "
            f"shadow=({bg.shadow_r:.2f},{bg.shadow_g:.2f},{bg.shadow_b:.2f})  "
            f"highlight=({bg.highlight_r:.2f},{bg.highlight_g:.2f},{bg.highlight_b:.2f})"
        )
        if not monotonic:
            print(f"  {'':22s} ❌ zone luminance not monotonic")
        if not regression_ok:
            print(f"  {'':22s} ❌ cast regression: Δa={cast_a_drift:.4f}")

    print()
    summary = "✅ Commit 3 PASS" if all_passed else "❌ Commit 3 FAIL"
    print(summary)
    return all_passed


def dump_baseline(output_path: Path) -> None:
    """현재 분석 결과를 baseline JSON으로 저장. 작업 시작 전 1회 실행."""
    baseline = {}
    for label, filename in BG_CATALOG.items():
        path = _resolve_path(filename)
        if path is None:
            print(f"⏭️  {label}: file not found, skipping")
            continue

        bg = analyze_bg(_load_srgb(path))
        # dataclass의 모든 필드를 JSON으로 직렬화 (NaN은 None으로)
        from dataclasses import asdict
        d = asdict(bg)
        for k, v in d.items():
            if isinstance(v, float) and np.isnan(v):
                d[k] = None
        baseline[label] = {"file": filename, **d}

    output_path.write_text(json.dumps(baseline, indent=2))
    print(f"Baseline saved to {output_path}")
    print(f"({len(baseline)} BGs analyzed)")


def report_all() -> None:
    """phase1_summary §3.1 / §3.3 / §3.4 갱신용 표 출력."""
    print()
    print("=" * 100)
    print("§3.1 Cast / Sub-cast 측정")
    print("=" * 100)
    print(f"{'BG':22s} {'cast(a,b)':>18s} {'conf':>6s} "
          f"{'amb(a,b)':>18s} {'amb_c':>6s} {'dir(a,b)':>20s} {'dir_c':>6s}")
    print("-" * 100)

    for label, filename in BG_CATALOG.items():
        path = _resolve_path(filename)
        if path is None:
            print(f"{label:22s} ⏭️ file not found")
            continue
        bg = analyze_bg(_load_srgb(path))

        cast_str = f"({bg.cast_a:+.4f},{bg.cast_b:+.4f})"
        amb_str = f"({bg.ambient_cast_a:+.4f},{bg.ambient_cast_b:+.4f})"
        if np.isnan(bg.direct_cast_a):
            dir_str = "NaN"
        else:
            dir_str = f"({bg.direct_cast_a:+.4f},{bg.direct_cast_b:+.4f})"

        print(f"{label:22s} {cast_str:>18s} {bg.cast_confidence:6.2f} "
              f"{amb_str:>18s} {bg.ambient_confidence:6.2f} "
              f"{dir_str:>20s} {bg.direct_confidence:6.3f}")

    print()
    print("=" * 100)
    print("§3.3 5-point Tone Anchor")
    print("=" * 100)
    print(f"{'BG':22s} {'L_black':>8s} {'L_shadow':>9s} {'L_mid':>7s} {'L_highlight':>12s} {'L_white':>8s}")
    print("-" * 100)

    for label, filename in BG_CATALOG.items():
        path = _resolve_path(filename)
        if path is None:
            continue
        bg = analyze_bg(_load_srgb(path))
        print(f"{label:22s} {bg.L_black:8.3f} {bg.L_shadow:9.3f} {bg.L_mid:7.3f} "
              f"{bg.L_highlight:12.3f} {bg.L_white:8.3f}")

    print()
    print("=" * 100)
    print("§3.4 RGB Zone Cast (sRGB 0~1, diagnostic)")
    print("=" * 100)
    print(f"{'BG':22s} {'shadow (R,G,B)':>22s} {'midtone (R,G,B)':>22s} {'highlight (R,G,B)':>22s}")
    print("-" * 100)

    for label, filename in BG_CATALOG.items():
        path = _resolve_path(filename)
        if path is None:
            continue
        bg = analyze_bg(_load_srgb(path))
        s_str = f"({bg.shadow_r:.3f},{bg.shadow_g:.3f},{bg.shadow_b:.3f})"
        m_str = f"({bg.midtone_r:.3f},{bg.midtone_g:.3f},{bg.midtone_b:.3f})"
        h_str = f"({bg.highlight_r:.3f},{bg.highlight_g:.3f},{bg.highlight_b:.3f})"
        print(f"{label:22s} {s_str:>22s} {m_str:>22s} {h_str:>22s}")


# ═══════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════

def main() -> int:
    parser = argparse.ArgumentParser(
        description="Phase 1.5 8 BG 카탈로그 자동 검증",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "command",
        choices=["commit1", "commit2", "commit3", "all", "baseline", "report", "list"],
        help="Verification command (commit1 deprecated — see phase1_summary §4.1)",
    )
    parser.add_argument(
        "--baseline-path",
        type=Path,
        default=Path("/tmp/phase_1_baseline.json"),
        help="Baseline JSON path (default: /tmp/phase_1_baseline.json)",
    )
    args = parser.parse_args()

    if args.command == "list":
        # 매핑 확인용
        print("BG Catalog Mapping:")
        print("=" * 76)
        for label, filename in BG_CATALOG.items():
            path = _resolve_path(filename)
            status = "✅" if path else "❌"
            display = filename if filename else "(unmapped)"
            print(f"  {status} {label:22s} → {display}")
        print()
        unmapped = [k for k, v in BG_CATALOG.items() if v is None]
        if unmapped:
            print(f"⚠️  Unmapped: {', '.join(unmapped)}")
            print(f"   BG_CATALOG dict 수정 필요 (line ~38).")
        return 0

    if args.command == "baseline":
        dump_baseline(args.baseline_path)
        return 0

    if args.command == "report":
        report_all()
        return 0

    if args.command == "commit1":
        print("⚠️  Commit 1 (confidence weight bug fix) is deferred to v1.7+.")
        print("   See phase1_summary §4.1 for rationale.")
        return 0

    results = []
    if args.command in ("commit2", "all"):
        results.append(("Commit 2", verify_commit_2()))
    if args.command in ("commit3", "all"):
        if results:
            print()
        results.append(("Commit 3", verify_commit_3()))

    print()
    print("=" * 76)
    print("종합 결과")
    print("=" * 76)
    for name, passed in results:
        mark = "✅" if passed else "❌"
        print(f"  {mark} {name}")

    return 0 if all(p for _, p in results) else 1


if __name__ == "__main__":
    sys.exit(main())
