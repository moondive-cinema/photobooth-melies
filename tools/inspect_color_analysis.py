"""실제 이미지로 color_analysis 결과 검증.

사용법:
    python inspect_color_analysis.py BG_IMAGE
    python inspect_color_analysis.py BG_IMAGE --fg FG_IMAGE --alpha ALPHA_IMAGE
    python inspect_color_analysis.py BG_IMAGE --fg FG_RGBA  # alpha 채널이 FG에 포함된 경우
    python inspect_color_analysis.py BG_IMAGE --grid 4
    python inspect_color_analysis.py BG_IMAGE --cues
    python inspect_color_analysis.py BG_IMAGE --rgb-zones
    python inspect_color_analysis.py BG_IMAGE --sample 'floor:1500,2700'

요구사항: numpy, Pillow.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

from compositing_proto.core.color_analysis import (
    BgColorAnalysis,
    FgColorAnalysis,
    analyze_bg,
    analyze_fg,
)


# ---------------------------------------------------------------------------
# Image I/O
# ---------------------------------------------------------------------------


def load_srgb(path: Path) -> np.ndarray:
    """이미지 → sRGB float [0,1] H×W×3."""
    img = Image.open(path).convert("RGB")
    return np.asarray(img, dtype=np.float32) / 255.0


def load_alpha_or_rgba(
    fg_path: Path, alpha_path: Path | None
) -> tuple[np.ndarray, np.ndarray]:
    """FG sRGB와 alpha를 함께 로드. alpha_path가 None이면 FG의 alpha 채널 사용."""
    if alpha_path is None:
        img = Image.open(fg_path)
        if img.mode != "RGBA":
            sys.exit(f"FG가 RGBA가 아님 ({img.mode}). --alpha로 매팅 파일 별도 지정 필요.")
        rgba = np.asarray(img, dtype=np.float32) / 255.0
        return rgba[..., :3], rgba[..., 3]

    fg = load_srgb(fg_path)
    alpha_img = Image.open(alpha_path)
    if alpha_img.mode == "RGBA":
        alpha = np.asarray(alpha_img.split()[-1], dtype=np.float32) / 255.0
    else:
        alpha = np.asarray(alpha_img.convert("L"), dtype=np.float32) / 255.0

    if fg.shape[:2] != alpha.shape:
        sys.exit(f"FG ({fg.shape[:2]})와 alpha ({alpha.shape}) 해상도 불일치.")
    return fg, alpha


# ---------------------------------------------------------------------------
# Pretty print
# ---------------------------------------------------------------------------


def _describe_axis(value: float, eps: float, pos: str, neg: str) -> str:
    if value > eps:
        return pos
    if value < -eps:
        return neg
    return "중성"


def _strength_label(magnitude: float) -> str:
    if magnitude > 0.06:
        return "매우 강함"
    if magnitude > 0.03:
        return "강함"
    if magnitude > 0.015:
        return "보통"
    if magnitude > 0.005:
        return "약함"
    return "거의 없음"


def _confidence_label(c: float) -> str:
    if c > 0.75:
        return "높음 — 자동 입력 신뢰 가능"
    if c > 0.5:
        return "보통 — 검토 후 사용"
    if c > 0.3:
        return "낮음 — 수동 override 권장"
    return "매우 낮음 — cue 충돌, 수동 결정 필요"


def _variance_label(v: float) -> str:
    if v < 1e-4:
        return "거의 단색 — dominant cue 매우 강력"
    if v < 1e-3:
        return "낮은 다양성 — 단조로운 BG"
    if v < 5e-3:
        return "중간 다양성"
    return "높은 다양성 — 다양한 색조"


def print_bg(r: BgColorAnalysis) -> None:
    chroma = (r.cast_a ** 2 + r.cast_b ** 2) ** 0.5
    a_desc = _describe_axis(r.cast_a, 0.005, "마젠타", "그린")
    b_desc = _describe_axis(r.cast_b, 0.005, "옐로우(따뜻)", "블루(차가움)")

    print("─" * 60)
    print("BG Color Analysis")
    print("─" * 60)
    print(f"  Cast (Oklab):       a={r.cast_a:+.4f}  b={r.cast_b:+.4f}")
    print(f"    a축 ({a_desc}), b축 ({b_desc})")
    print(f"    크기 = {chroma:.4f}  ({_strength_label(chroma)})")
    print()
    print(f"  Cast confidence:    {r.cast_confidence:.3f}")
    print(f"    {_confidence_label(r.cast_confidence)}")
    print()
    print("  Sub-casts (Ultimatte ambient/direct insight, measurement only):")
    print(f"    Ambient        : ({r.ambient_cast_a:+.4f}, {r.ambient_cast_b:+.4f})  "
          f"conf {r.ambient_confidence:.3f}")
    if np.isnan(r.direct_cast_a):
        print(f"    Direct         : unavailable "
              f"(bright cue weight {r.direct_confidence:.3f} < 0.1)")
    else:
        print(f"    Direct         : ({r.direct_cast_a:+.4f}, {r.direct_cast_b:+.4f})  "
              f"conf {r.direct_confidence:.3f}")
    print()
    print(f"  Tone anchor (5-point Oklab L):")
    print(f"    L_black     (p1)  = {r.L_black:.3f}")
    print(f"    L_shadow    (p20) = {r.L_shadow:.3f}")
    print(f"    L_mid       (p50) = {r.L_mid:.3f}")
    print(f"    L_highlight (p80) = {r.L_highlight:.3f}")
    print(f"    L_white     (p99) = {r.L_white:.3f}")
    print(f"    동적 범위 (white-black) = {r.L_white - r.L_black:.3f}")
    print()
    print(f"  Chroma variance:    {r.chroma_variance:.6f}")
    print(f"    {_variance_label(r.chroma_variance)}")


def print_rgb_zones(r: BgColorAnalysis) -> None:
    """RGB zone cast (split-toning diagnostic)."""
    print("─" * 60)
    print("RGB zone cast (sRGB 0~1, diagnostic)")
    print("─" * 60)
    print(f"  Shadow         : R {r.shadow_r:.3f}  G {r.shadow_g:.3f}  B {r.shadow_b:.3f}")
    print(f"  Midtone        : R {r.midtone_r:.3f}  G {r.midtone_g:.3f}  B {r.midtone_b:.3f}")
    print(f"  Highlight      : R {r.highlight_r:.3f}  G {r.highlight_g:.3f}  B {r.highlight_b:.3f}")


def print_fg(r: FgColorAnalysis) -> None:
    print("─" * 60)
    print("FG Color Analysis")
    print("─" * 60)
    print(f"  Tone anchor (5-point Oklab L, alpha-masked):")
    print(f"    L_black     (p1)  = {r.L_black:.3f}")
    print(f"    L_shadow    (p20) = {r.L_shadow:.3f}")
    print(f"    L_mid       (p50) = {r.L_mid:.3f}")
    print(f"    L_highlight (p80) = {r.L_highlight:.3f}")
    print(f"    L_white     (p99) = {r.L_white:.3f}")
    print(f"    동적 범위 (white-black) = {r.L_white - r.L_black:.3f}")


def print_tone_match_preview(fg: FgColorAnalysis, bg: BgColorAnalysis) -> None:
    """Phase 2 tone_match가 받을 5-point control points 미리보기."""
    print("─" * 60)
    print("Tone match preview (Phase 2에서 5-point spline 생성 시 사용 예정)")
    print("─" * 60)
    pairs = [
        ("Black     ", fg.L_black, bg.L_black),
        ("Shadow    ", fg.L_shadow, bg.L_shadow),
        ("Mid       ", fg.L_mid, bg.L_mid),
        ("Highlight ", fg.L_highlight, bg.L_highlight),
        ("White     ", fg.L_white, bg.L_white),
    ]
    for name, src, dst in pairs:
        shift = dst - src
        arrow = "↑" if shift > 0.01 else "↓" if shift < -0.01 else "→"
        print(f"  {name}:  FG {src:.3f} → BG {dst:.3f}   ({shift:+.3f}) {arrow}")

    # 콘트라스트 매칭 미리보기 (5-point의 핵심 이점)
    fg_dr = fg.L_white - fg.L_black
    bg_dr = bg.L_white - bg.L_black
    print()
    print(f"  Dynamic range:  FG {fg_dr:.3f}  BG {bg_dr:.3f}  "
          f"({'BG가 더 넓음' if bg_dr > fg_dr else 'FG가 더 넓음'})")

    # Shadow / highlight 곡률 미리보기
    fg_shadow_curve = (fg.L_shadow - fg.L_black) / max(1e-6, fg.L_mid - fg.L_black)
    bg_shadow_curve = (bg.L_shadow - bg.L_black) / max(1e-6, bg.L_mid - bg.L_black)
    fg_high_curve = (fg.L_white - fg.L_highlight) / max(1e-6, fg.L_white - fg.L_mid)
    bg_high_curve = (bg.L_white - bg.L_highlight) / max(1e-6, bg.L_white - bg.L_mid)
    print(f"  Shadow 곡률:    FG {fg_shadow_curve:.2f}  BG {bg_shadow_curve:.2f}  "
          f"(높을수록 shadow가 mid에 가까움 = 콘트라스트 낮음)")
    print(f"  Highlight 곡률: FG {fg_high_curve:.2f}  BG {bg_high_curve:.2f}")


# ---------------------------------------------------------------------------
# Sample (영역 측정)
# ---------------------------------------------------------------------------


def _parse_sample_spec(spec: str, img_shape: tuple) -> tuple[str, int, int, int, int]:
    """'label:x,y' 또는 'label:x,y,w,h' 파싱."""
    H, W = img_shape[:2]
    label, _, coords = spec.partition(":")
    if not coords:
        sys.exit(f"잘못된 sample 포맷: {spec!r}. 예: 'floor:1500,2700'")
    parts = [int(v.strip()) for v in coords.split(",")]
    if len(parts) == 2:
        x, y = parts
        w = h = 50
    elif len(parts) == 4:
        x, y, w, h = parts
    else:
        sys.exit(f"잘못된 sample 포맷: {spec!r}. x,y 또는 x,y,w,h 형식.")

    x0 = max(0, x - w // 2)
    y0 = max(0, y - h // 2)
    x1 = min(W, x0 + w)
    y1 = min(H, y0 + h)
    return label.strip() or "sample", x0, y0, x1, y1


def print_samples(bg_srgb: np.ndarray, specs: list[str]) -> None:
    """좌표 박스의 평균 RGB와 Oklab (a,b) 측정."""
    from compositing_proto.core import colorspace

    print("─" * 60)
    print("Sample regions (sRGB 평균 + Oklab cast)")
    print("─" * 60)
    print(f"  {'label':<15} {'box':<25} {'sRGB (0-255)':<22} "
          f"{'Oklab a,b':<18} chroma")
    print(f"  {'-' * 15} {'-' * 25} {'-' * 22} {'-' * 18} {'-' * 6}")

    for spec in specs:
        label, x0, y0, x1, y1 = _parse_sample_spec(spec, bg_srgb.shape)
        patch = bg_srgb[y0:y1, x0:x1]
        if patch.size == 0:
            print(f"  {label:<15} (out of bounds)")
            continue

        rgb_mean = patch.mean(axis=(0, 1))
        rgb_255 = (rgb_mean * 255).astype(int)

        patch_oklab = colorspace.srgb_to_oklab(patch)
        a_mean = float(patch_oklab[..., 1].mean())
        b_mean = float(patch_oklab[..., 2].mean())
        chroma = (a_mean ** 2 + b_mean ** 2) ** 0.5

        if chroma < 0.005:
            tag = " ← 무채색"
        elif chroma < 0.015:
            tag = " ← 약한 cast"
        else:
            tag = " ← 명확한 cast"

        box_str = f"({x0},{y0})-({x1},{y1})"
        rgb_str = f"R={rgb_255[0]:3d} G={rgb_255[1]:3d} B={rgb_255[2]:3d}"
        ab_str = f"a={a_mean:+.4f} b={b_mean:+.4f}"
        print(f"  {label:<15} {box_str:<25} {rgb_str:<22} {ab_str:<18} {chroma:.4f}{tag}")


# ---------------------------------------------------------------------------
# Grid 분석
# ---------------------------------------------------------------------------


def print_grid(bg_srgb: np.ndarray, n: int) -> None:
    """이미지를 N×N grid로 나눠 각 셀의 평균 RGB와 Oklab cast 출력."""
    from compositing_proto.core import colorspace

    H, W = bg_srgb.shape[:2]
    bg_oklab = colorspace.srgb_to_oklab(bg_srgb)

    cell_h = H // n
    cell_w = W // n

    rgb_grid = np.zeros((n, n, 3), dtype=np.float32)
    ab_grid = np.zeros((n, n, 2), dtype=np.float32)

    for i in range(n):
        for j in range(n):
            y0, y1 = i * cell_h, (i + 1) * cell_h if i < n - 1 else H
            x0, x1 = j * cell_w, (j + 1) * cell_w if j < n - 1 else W
            patch_rgb = bg_srgb[y0:y1, x0:x1]
            patch_oklab = bg_oklab[y0:y1, x0:x1]
            rgb_grid[i, j] = patch_rgb.mean(axis=(0, 1))
            ab_grid[i, j, 0] = patch_oklab[..., 1].mean()
            ab_grid[i, j, 1] = patch_oklab[..., 2].mean()

    print("─" * 60)
    print(f"Grid {n}×{n} — sRGB 평균 (셀 크기 약 {cell_w}×{cell_h}px)")
    print("─" * 60)
    cell_str_w = 17
    print("       " + "".join(f"col {j:<{cell_str_w - 4}}" for j in range(n)))
    for i in range(n):
        row = f"row {i}  "
        for j in range(n):
            r, g, b = (rgb_grid[i, j] * 255).astype(int)
            row += f"R={r:3d} G={g:3d} B={b:3d} "
        print(row)
    print()

    print("─" * 60)
    print(f"Grid {n}×{n} — Oklab cast (a, b) + chroma")
    print("─" * 60)
    cast_str_w = 17
    print("       " + "".join(f"col {j:<{cast_str_w - 4}}" for j in range(n)))
    for i in range(n):
        row = f"row {i}  "
        for j in range(n):
            a, b = ab_grid[i, j]
            chroma = (a * a + b * b) ** 0.5
            if chroma > 0.05:
                marker = "■"
            elif chroma > 0.02:
                marker = "▣"
            elif chroma > 0.005:
                marker = "□"
            else:
                marker = "·"
            row += f"a={a:+.3f} b={b:+.3f}{marker} "
        print(row)
    print()
    print("  마커: · 무채(<0.005)  □ 약한(<0.02)  ▣ 명확(<0.05)  ■ 강한(≥0.05)")


# ---------------------------------------------------------------------------
# Cue breakdown (debug)
# ---------------------------------------------------------------------------


def print_cues(bg_srgb: np.ndarray) -> None:
    """WB 추정 4-cue의 내부 동작 출력 (debug)."""
    from compositing_proto.core import colorspace
    from compositing_proto.core.color_analysis import (
        _BRIGHT_NEUTRAL_CHROMA_REF,
        _CAST_AGREEMENT_REF,
        _DOMINANT_FRACTION_REF,
        _GRAY_WORLD_WEIGHT,
        _cue_bright_neutral,
        _cue_dominant,
        _cue_gray_world,
    )

    oklab = colorspace.srgb_to_oklab(bg_srgb)
    L = oklab[..., 0]
    a = oklab[..., 1]
    b = oklab[..., 2]

    gw_a, gw_b, gw_w = _cue_gray_world(a, b)
    bn_a, bn_b, bn_w = _cue_bright_neutral(L, a, b)
    dom_a, dom_b, dom_w, chroma_var = _cue_dominant(a, b)

    print("─" * 76)
    print("WB cue breakdown (debug)")
    print("─" * 76)

    rows = [
        ("Gray-world",      gw_a,  gw_b,  gw_w,
         f"항상 활성, fixed weight {_GRAY_WORLD_WEIGHT}"),
        ("Bright-neutral",  bn_a,  bn_b,  bn_w,
         _bn_explanation(bn_a, bn_b, _BRIGHT_NEUTRAL_CHROMA_REF)),
        ("Dominant",        dom_a, dom_b, dom_w,
         _dom_explanation(dom_w, _DOMINANT_FRACTION_REF)),
    ]

    print(f"  {'cue':<16} {'a':>8} {'b':>8} {'chroma':>8} {'weight':>8}   reason")
    print(f"  {'-' * 16} {'-' * 8} {'-' * 8} {'-' * 8} {'-' * 8}   {'-' * 30}")
    for name, ax, bx, wx, reason in rows:
        chroma = (ax * ax + bx * bx) ** 0.5
        print(f"  {name:<16} {ax:+.4f} {bx:+.4f} {chroma:>8.4f} {wx:>8.3f}   {reason}")

    total_w = gw_w + bn_w + dom_w
    cast_a = (gw_a * gw_w + bn_a * bn_w + dom_a * dom_w) / total_w
    cast_b = (gw_b * gw_w + bn_b * bn_w + dom_b * dom_w) / total_w

    print(f"  {'-' * 16} {'-' * 8} {'-' * 8}")
    print(f"  {'weighted final':<16} {cast_a:+.4f} {cast_b:+.4f}")
    print()

    print("  Cue 간 (a,b) 거리 (confidence 산출 근거):")
    pairs = [
        ("gray_world  ↔ bright", gw_a, gw_b, bn_a, bn_b, gw_w, bn_w),
        ("gray_world  ↔ dom   ", gw_a, gw_b, dom_a, dom_b, gw_w, dom_w),
        ("bright      ↔ dom   ", bn_a, bn_b, dom_a, dom_b, bn_w, dom_w),
    ]
    active_dists = []
    for name, a1, b1, a2, b2, w1, w2 in pairs:
        if w1 > 0 and w2 > 0:
            d = ((a1 - a2) ** 2 + (b1 - b2) ** 2) ** 0.5
            active_dists.append(d)
            tag = "✓ 활성"
        else:
            d = float("nan")
            tag = "(비활성 cue 포함)"
        d_str = f"{d:.4f}" if not np.isnan(d) else "  -   "
        print(f"    {name}   거리 = {d_str}   {tag}")

    if active_dists:
        avg_dist = sum(active_dists) / len(active_dists)
        confidence = max(0.0, 1.0 - avg_dist / _CAST_AGREEMENT_REF)
        print(f"  활성 쌍 평균 거리: {avg_dist:.4f}  "
              f"(임계 {_CAST_AGREEMENT_REF}) → confidence {confidence:.3f}")
    else:
        print("  활성 cue 1개 이하 → confidence 0.5 (default)")

    print(f"\n  chroma_variance: {chroma_var:.6f}  (단색 BG 검출 보조 지표)")

    # Phase 1.5 sub-cast 산출 근거
    from compositing_proto.core.color_analysis import (
        _DIRECT_MIN_WEIGHT,
        _MAX_AMBIENT_WEIGHT,
    )

    print()
    print("  Sub-cast computation:")
    ambient_w_sum = gw_w + dom_w
    if ambient_w_sum > 1e-6:
        amb_a = (gw_a * gw_w + dom_a * dom_w) / ambient_w_sum
        amb_b = (gw_b * gw_w + dom_b * dom_w) / ambient_w_sum
    else:
        amb_a = amb_b = 0.0
    amb_conf = min(1.0, ambient_w_sum / _MAX_AMBIENT_WEIGHT)
    print(f"    Ambient = gw + dom weighted average")
    print(f"      gw  weight: {gw_w:.3f},  contribution: ({gw_a:+.4f}, {gw_b:+.4f})")
    print(f"      dom weight: {dom_w:.3f},  contribution: ({dom_a:+.4f}, {dom_b:+.4f})")
    print(f"      → ambient: ({amb_a:+.4f}, {amb_b:+.4f}), conf {amb_conf:.3f}")

    print(f"    Direct = bn cue")
    if bn_w >= _DIRECT_MIN_WEIGHT:
        print(f"      bn weight: {bn_w:.3f}  → direct: ({bn_a:+.4f}, {bn_b:+.4f}), "
              f"conf {bn_w:.3f}")
    else:
        print(f"      bn weight: {bn_w:.3f}  → BELOW _DIRECT_MIN_WEIGHT "
              f"({_DIRECT_MIN_WEIGHT}) → unavailable")


def _bn_explanation(a: float, b: float, ref: float) -> str:
    chroma = (a * a + b * b) ** 0.5
    if chroma == 0:
        return "highlight 영역 무채색 → cue 비활성"
    pct = min(100, chroma / ref * 100)
    return f"highlight chroma {chroma:.4f} / 임계 {ref} = {pct:.0f}%"


def _dom_explanation(weight: float, ref: float) -> str:
    pct = weight * 100
    fraction = weight * ref
    return f"peak bin이 전체의 {fraction * 100:.2f}% (full at {ref * 100:.0f}%) → {pct:.0f}%"


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    p = argparse.ArgumentParser(description="color_analysis 실제 이미지 검증")
    p.add_argument("bg", type=Path, help="BG 이미지 경로 (sRGB)")
    p.add_argument("--fg", type=Path, help="FG 이미지 경로 (sRGB 또는 RGBA)")
    p.add_argument("--alpha", type=Path, help="alpha 이미지 경로 (FG가 RGB인 경우)")
    p.add_argument("--bench", type=int, default=0, help="N회 반복 분석으로 처리 시간 측정")
    p.add_argument(
        "--sample",
        action="append",
        metavar="LABEL:X,Y[,W,H]",
        help=(
            "BG 특정 영역의 평균 색 측정. 좌표는 픽셀 기준. "
            "W,H 생략 시 50×50 박스 사용. 여러 번 사용 가능. "
            "예: --sample 'floor:1500,2700' --sample 'window:200,500,400,400'"
        ),
    )
    p.add_argument(
        "--grid",
        type=int,
        metavar="N",
        help="이미지를 N×N grid로 나눠 각 셀의 평균 색 측정 (예: --grid 8)",
    )
    p.add_argument(
        "--cues",
        action="store_true",
        help="WB 추정의 4-cue 내부 동작 출력 (debug)",
    )
    p.add_argument(
        "--rgb-zones",
        action="store_true",
        help="RGB zone cast 측정값 출력 (split-toning diagnostic)",
    )
    args = p.parse_args()

    print(f"\nLoading BG: {args.bg}")
    bg = load_srgb(args.bg)
    print(f"  shape={bg.shape}, range=[{bg.min():.3f}, {bg.max():.3f}]\n")

    bg_result = analyze_bg(bg)
    print_bg(bg_result)
    print()

    if args.rgb_zones:
        print_rgb_zones(bg_result)
        print()

    if args.cues:
        print_cues(bg)
        print()

    if args.sample:
        print_samples(bg, args.sample)
        print()

    if args.grid:
        if args.grid < 2 or args.grid > 16:
            sys.exit(f"--grid는 2~16 사이여야 함 (받음: {args.grid})")
        print_grid(bg, args.grid)

    if args.fg:
        print(f"Loading FG: {args.fg}")
        fg, alpha = load_alpha_or_rgba(args.fg, args.alpha)
        print(f"  FG shape={fg.shape}, alpha range=[{alpha.min():.3f}, {alpha.max():.3f}]")
        coverage = (alpha > 0.5).mean()
        print(f"  alpha coverage (>0.5): {coverage * 100:.1f}%\n")

        fg_result = analyze_fg(fg, alpha)
        print_fg(fg_result)
        print()
        print_tone_match_preview(fg_result, bg_result)
        print()

    if args.bench > 0:
        print("─" * 60)
        print(f"Performance (N={args.bench})")
        print("─" * 60)
        t0 = time.perf_counter()
        for _ in range(args.bench):
            analyze_bg(bg)
        bg_ms = (time.perf_counter() - t0) / args.bench * 1000
        print(f"  analyze_bg:  {bg_ms:6.1f} ms/run  (image {bg.shape[1]}×{bg.shape[0]})")

        if args.fg:
            t0 = time.perf_counter()
            for _ in range(args.bench):
                analyze_fg(fg, alpha)
            fg_ms = (time.perf_counter() - t0) / args.bench * 1000
            print(f"  analyze_fg:  {fg_ms:6.1f} ms/run")


if __name__ == "__main__":
    main()
