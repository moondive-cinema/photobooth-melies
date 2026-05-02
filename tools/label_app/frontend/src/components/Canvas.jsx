import { useEffect, useRef, useState, useCallback, useMemo } from "react";
import {
  ANCHOR_COLORS, BG_PRIMARY, TEXT_LIGHT, TEXT_MUTED,
  ZOOM_MIN, ZOOM_MAX,
} from "../utils/constants.js";
import { pixelInfoFromRgb255, rgbToHex, srgbToOklab } from "../utils/colorUtils.js";

/**
 * Canvas — 이미지 + patch overlay + 인터랙션.
 *
 * Props:
 *   imageUrl, imageWidth, imageHeight  : 표시 대상
 *   patches: { white: [...], black: [...], mid_gray: [...] }
 *   activeAnchor: "white" | "black" | "mid_gray"
 *   patchMode: "circle" | "box"
 *   patchRadius: number (circle 모드)
 *   selectedPatch: {anchor, index} | null
 *   onAddPatch(anchor, patch)
 *   onRemovePatch(anchor, index)
 *   onSelectPatch(anchor, index)
 *   onPixelHover({x, y, r, g, b, ...} | null)
 *   onZoomChange(zoom)
 *   zoom, pan: 외부 상태 (Toolbar zoom 컨트롤과 연동)
 *   onPanChange({x, y})
 *   showPatches : 전체 patch overlay 토글
 *   overlays: { clipping, saturation }
 */
export default function Canvas({
  imageUrl,
  imageWidth,
  imageHeight,
  patches,
  activeAnchor,
  patchMode,
  patchRadius,
  selectedPatch,
  onAddPatch,
  onRemovePatch,
  onSelectPatch,
  onPixelHover,
  zoom,
  onZoomChange,
  pan,
  onPanChange,
  showPatches = true,
  overlays = { clipping: false, saturation: false },
}) {
  const containerRef = useRef(null);
  const imgRef = useRef(null);
  const offCanvasRef = useRef(null);
  const overlayCanvasRef = useRef(null);
  const overlayMaskCanvasRef = useRef(null);

  const [imageLoaded, setImageLoaded] = useState(false);
  const [containerSize, setContainerSize] = useState({ w: 0, h: 0 });
  const [overlayMaskUrl, setOverlayMaskUrl] = useState(null);

  const [drag, setDrag] = useState(null);
  // drag state shapes:
  //   { kind: "box", startImg, currentImg }
  //   { kind: "pan", startMouse, startPan }

  const [spaceHeld, setSpaceHeld] = useState(false);

  // ── Container resize observer ──────────────────────────────────────────
  useEffect(() => {
    if (!containerRef.current) return;
    const ro = new ResizeObserver(() => {
      const rect = containerRef.current.getBoundingClientRect();
      setContainerSize({ w: rect.width, h: rect.height });
    });
    ro.observe(containerRef.current);
    return () => ro.disconnect();
  }, []);

  // ── Image load → draw to off-canvas for pixel access ───────────────────
  useEffect(() => {
    if (!imageUrl) return;
    const img = new Image();
    img.crossOrigin = "anonymous";
    img.onload = () => {
      imgRef.current = img;
      const off = document.createElement("canvas");
      off.width = img.naturalWidth;
      off.height = img.naturalHeight;
      const ctx = off.getContext("2d", { willReadFrequently: true });
      ctx.drawImage(img, 0, 0);
      offCanvasRef.current = { canvas: off, ctx };
      setImageLoaded(true);
    };
    img.onerror = () => {
      setImageLoaded(false);
      console.error("failed to load image:", imageUrl);
    };
    img.src = imageUrl;
    return () => {
      offCanvasRef.current = null;
      setImageLoaded(false);
    };
  }, [imageUrl]);

  // ── Space hold for pan ────────────────────────────────────────────────
  useEffect(() => {
    function down(e) {
      if (e.code === "Space" && !e.repeat) {
        // textarea/input focus 안에서는 무시
        const t = e.target;
        if (t && (t.tagName === "INPUT" || t.tagName === "TEXTAREA")) return;
        e.preventDefault();
        setSpaceHeld(true);
      }
    }
    function up(e) {
      if (e.code === "Space") setSpaceHeld(false);
    }
    window.addEventListener("keydown", down);
    window.addEventListener("keyup", up);
    return () => {
      window.removeEventListener("keydown", down);
      window.removeEventListener("keyup", up);
    };
  }, []);

  // ── Coordinate transforms ─────────────────────────────────────────────
  const screenToImage = useCallback(
    (sx, sy) => {
      const rect = containerRef.current?.getBoundingClientRect();
      if (!rect) return { x: 0, y: 0 };
      const lx = sx - rect.left;
      const ly = sy - rect.top;
      const cx = rect.width / 2 + pan.x;
      const cy = rect.height / 2 + pan.y;
      return {
        x: Math.round((lx - cx) / zoom + imageWidth / 2),
        y: Math.round((ly - cy) / zoom + imageHeight / 2),
      };
    },
    [pan, zoom, imageWidth, imageHeight],
  );

  const imageToScreen = useCallback(
    (ix, iy) => {
      const cw = containerSize.w;
      const ch = containerSize.h;
      const cx = cw / 2 + pan.x;
      const cy = ch / 2 + pan.y;
      return {
        x: cx + (ix - imageWidth / 2) * zoom,
        y: cy + (iy - imageHeight / 2) * zoom,
      };
    },
    [pan, zoom, imageWidth, imageHeight, containerSize],
  );

  // ── Wheel zoom (cursor centered) ──────────────────────────────────────
  function handleWheel(e) {
    if (!imageLoaded) return;
    e.preventDefault();
    const factor = e.deltaY < 0 ? 1.15 : 1 / 1.15;
    const nextZoom = Math.max(ZOOM_MIN, Math.min(ZOOM_MAX, zoom * factor));
    if (nextZoom === zoom) return;

    const rect = containerRef.current.getBoundingClientRect();
    const mx = e.clientX - rect.left;
    const my = e.clientY - rect.top;
    const ratio = nextZoom / zoom;
    const cw = rect.width;
    const ch = rect.height;
    const cx = cw / 2 + pan.x;
    const cy = ch / 2 + pan.y;
    const newPanX = pan.x + (mx - cx) * (1 - ratio);
    const newPanY = pan.y + (my - cy) * (1 - ratio);
    onZoomChange(nextZoom);
    onPanChange({ x: newPanX, y: newPanY });
  }

  // ── Mouse interactions ─────────────────────────────────────────────────

  function findPatchAt(imgX, imgY) {
    // 검색 우선순위: 활성 anchor → 다른 anchor
    const order = [activeAnchor, ...["white", "black", "mid_gray"].filter((a) => a !== activeAnchor)];
    for (const anchor of order) {
      const list = patches[anchor] || [];
      for (let i = list.length - 1; i >= 0; i--) {
        const p = list[i];
        if (p.type === "circle") {
          const dx = imgX - p.x;
          const dy = imgY - p.y;
          if (dx * dx + dy * dy <= p.r * p.r) return { anchor, index: i, patch: p };
        } else if (p.type === "box") {
          if (imgX >= p.x && imgX < p.x + p.w && imgY >= p.y && imgY < p.y + p.h) {
            return { anchor, index: i, patch: p };
          }
        }
      }
    }
    return null;
  }

  function handleMouseDown(e) {
    if (!imageLoaded) return;
    if (e.button === 2) return; // right click handled separately

    const imgPt = screenToImage(e.clientX, e.clientY);

    // Pan mode (Alt held or Space held)
    if (e.altKey || spaceHeld) {
      e.preventDefault();
      setDrag({
        kind: "pan",
        startMouse: { x: e.clientX, y: e.clientY },
        startPan: { ...pan },
      });
      return;
    }

    // Image bounds 확인
    if (imgPt.x < 0 || imgPt.y < 0 || imgPt.x >= imageWidth || imgPt.y >= imageHeight) return;

    // Existing patch 클릭 → select (current anchor patch만)
    const hit = findPatchAt(imgPt.x, imgPt.y);
    if (hit && hit.anchor === activeAnchor) {
      onSelectPatch(hit.anchor, hit.index);
      return;
    }

    if (patchMode === "box") {
      setDrag({ kind: "box", startImg: imgPt, currentImg: imgPt });
    } else {
      // circle: 즉시 patch 추가
      onAddPatch(activeAnchor, {
        type: "circle",
        x: imgPt.x,
        y: imgPt.y,
        r: patchRadius,
      });
    }
  }

  function handleMouseMove(e) {
    if (!imageLoaded) return;
    const imgPt = screenToImage(e.clientX, e.clientY);

    // Pixel hover 갱신 (image 범위 안에서만)
    if (offCanvasRef.current && onPixelHover) {
      if (imgPt.x >= 0 && imgPt.y >= 0 && imgPt.x < imageWidth && imgPt.y < imageHeight) {
        try {
          const data = offCanvasRef.current.ctx.getImageData(imgPt.x, imgPt.y, 1, 1).data;
          const r = data[0], g = data[1], b = data[2];
          const info = pixelInfoFromRgb255(r, g, b);
          onPixelHover({
            x: imgPt.x, y: imgPt.y,
            r, g, b,
            hex: rgbToHex(r, g, b),
            ...info,
          });
        } catch {
          onPixelHover(null);
        }
      } else {
        onPixelHover(null);
      }
    }

    if (!drag) return;

    if (drag.kind === "pan") {
      const dx = e.clientX - drag.startMouse.x;
      const dy = e.clientY - drag.startMouse.y;
      onPanChange({ x: drag.startPan.x + dx, y: drag.startPan.y + dy });
    } else if (drag.kind === "box") {
      setDrag({ ...drag, currentImg: imgPt });
    }
  }

  function handleMouseUp(e) {
    if (!drag) return;
    if (drag.kind === "box" && imageLoaded) {
      const a = drag.startImg;
      const b = drag.currentImg;
      const x = Math.round(Math.min(a.x, b.x));
      const y = Math.round(Math.min(a.y, b.y));
      const w = Math.round(Math.abs(b.x - a.x));
      const h = Math.round(Math.abs(b.y - a.y));
      if (w >= 4 && h >= 4) {
        onAddPatch(activeAnchor, { type: "box", x, y, w, h });
      }
    }
    setDrag(null);
  }

  function handleMouseLeave() {
    if (onPixelHover) onPixelHover(null);
  }

  function handleContextMenu(e) {
    e.preventDefault();
    if (!imageLoaded) return;
    const imgPt = screenToImage(e.clientX, e.clientY);
    const hit = findPatchAt(imgPt.x, imgPt.y);
    if (hit) onRemovePatch(hit.anchor, hit.index);
  }

  // ── Overlay mask (clipping / saturation) ─────────────────────────────
  useEffect(() => {
    if (!imageLoaded || !offCanvasRef.current) {
      setOverlayMaskUrl(null);
      return;
    }
    if (!overlays.clipping && !overlays.saturation) {
      setOverlayMaskUrl(null);
      return;
    }

    const handle = setTimeout(() => {
      const off = offCanvasRef.current;
      if (!off) return;
      const W = off.canvas.width;
      const H = off.canvas.height;
      const src = off.ctx.getImageData(0, 0, W, H).data;

      // 출력 mask canvas. 원본 해상도 유지.
      const maskC = document.createElement("canvas");
      maskC.width = W;
      maskC.height = H;
      const mctx = maskC.getContext("2d");
      const mImg = mctx.createImageData(W, H);
      const out = mImg.data;

      const clipR = 255, clipG = 92, clipB = 92, clipA = 115;   // ~0.45 alpha
      const satR = 217, satG = 70, satB = 239, satA = 90;       // ~0.35 alpha

      for (let i = 0; i < W * H; i++) {
        const o = i * 4;
        const r = src[o] / 255, g = src[o + 1] / 255, b = src[o + 2] / 255;
        // sRGB → Oklab on demand. Hot loop, but ~24M ops on a 6000x4000.
        const [L, a, lb] = srgbToOklab(r, g, b);
        if (overlays.clipping && L > 0.99) {
          out[o] = clipR; out[o + 1] = clipG; out[o + 2] = clipB; out[o + 3] = clipA;
          continue;
        }
        if (overlays.saturation) {
          const C = Math.sqrt(a * a + lb * lb);
          if (C > 0.05) {
            out[o] = satR; out[o + 1] = satG; out[o + 2] = satB; out[o + 3] = satA;
            continue;
          }
        }
        out[o + 3] = 0;
      }
      mctx.putImageData(mImg, 0, 0);
      setOverlayMaskUrl(maskC.toDataURL("image/png"));
    }, 50);
    return () => clearTimeout(handle);
  }, [imageLoaded, overlays.clipping, overlays.saturation, imageUrl]);

  // ── Patch overlay rendering ────────────────────────────────────────────

  useEffect(() => {
    const cv = overlayCanvasRef.current;
    if (!cv || !containerSize.w || !containerSize.h) return;
    const dpr = window.devicePixelRatio || 1;
    cv.width = containerSize.w * dpr;
    cv.height = containerSize.h * dpr;
    cv.style.width = containerSize.w + "px";
    cv.style.height = containerSize.h + "px";
    const ctx = cv.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, containerSize.w, containerSize.h);

    if (!showPatches) {
      // drag preview만 그림
      drawDragPreview(ctx);
      return;
    }

    // patches: 비활성 → 활성 순서 (활성이 위로)
    const drawOrder = ["white", "black", "mid_gray", "mid_gray", "black", "white"]
      .filter((a, i, arr) => i === arr.indexOf(a)); // unique
    // 비활성 먼저
    for (const anchor of drawOrder) {
      if (anchor === activeAnchor) continue;
      drawAnchorPatches(ctx, anchor, false);
    }
    drawAnchorPatches(ctx, activeAnchor, true);
    drawDragPreview(ctx);

    function drawAnchorPatches(ctx, anchor, isActive) {
      const color = ANCHOR_COLORS[anchor];
      const list = patches[anchor] || [];
      for (let i = 0; i < list.length; i++) {
        const p = list[i];
        const isSelected = isActive && selectedPatch && selectedPatch.anchor === anchor && selectedPatch.index === i;

        ctx.save();
        if (isActive) {
          ctx.strokeStyle = color;
          ctx.lineWidth = 1.5;
          ctx.fillStyle = color + "26"; // alpha 0.15
        } else {
          ctx.strokeStyle = color + "4D"; // alpha 0.3
          ctx.lineWidth = 0.5;
          ctx.fillStyle = "transparent";
        }
        if (isSelected) {
          ctx.setLineDash([4, 3]);
          ctx.fillStyle = color + "4D"; // alpha 0.30
        }

        if (p.type === "circle") {
          const c = imageToScreen(p.x, p.y);
          const r = p.r * zoom;
          ctx.beginPath();
          ctx.arc(c.x, c.y, r, 0, 2 * Math.PI);
          ctx.fill();
          ctx.stroke();
          if (isActive) {
            ctx.setLineDash([]);
            ctx.fillStyle = color;
            ctx.beginPath();
            ctx.arc(c.x, c.y, 2.5, 0, 2 * Math.PI);
            ctx.fill();
          }
        } else if (p.type === "box") {
          const tl = imageToScreen(p.x, p.y);
          const w = p.w * zoom;
          const h = p.h * zoom;
          ctx.fillRect(tl.x, tl.y, w, h);
          ctx.strokeRect(tl.x, tl.y, w, h);
        }
        ctx.restore();

        // 패치 번호 표시 (active anchor만)
        if (isActive) {
          ctx.save();
          const labelPt = p.type === "circle"
            ? imageToScreen(p.x + p.r, p.y - p.r)
            : imageToScreen(p.x + p.w, p.y);
          ctx.fillStyle = "#000C";
          ctx.fillRect(labelPt.x + 2, labelPt.y - 12, 14, 12);
          ctx.fillStyle = color;
          ctx.font = "10px ui-monospace, Menlo, monospace";
          ctx.fillText(`#${i + 1}`, labelPt.x + 4, labelPt.y - 3);
          ctx.restore();
        }
      }
    }

    function drawDragPreview(ctx) {
      if (!drag || drag.kind !== "box") return;
      const a = imageToScreen(drag.startImg.x, drag.startImg.y);
      const b = imageToScreen(drag.currentImg.x, drag.currentImg.y);
      const x = Math.min(a.x, b.x);
      const y = Math.min(a.y, b.y);
      const w = Math.abs(b.x - a.x);
      const h = Math.abs(b.y - a.y);
      ctx.save();
      ctx.strokeStyle = ANCHOR_COLORS[activeAnchor];
      ctx.lineWidth = 1.5;
      ctx.setLineDash([5, 4]);
      ctx.fillStyle = ANCHOR_COLORS[activeAnchor] + "26";
      ctx.fillRect(x, y, w, h);
      ctx.strokeRect(x, y, w, h);
      ctx.restore();
    }
  }, [
    patches, activeAnchor, selectedPatch, drag, zoom, pan,
    containerSize, imageWidth, imageHeight, showPatches,
    imageToScreen,
  ]);

  // ── Image transform inline ─────────────────────────────────────────────

  const imgScreen = imageLoaded
    ? imageToScreen(imageWidth / 2, imageHeight / 2)
    : null;

  let cursor = "default";
  if (drag?.kind === "pan" || spaceHeld) cursor = "grabbing";
  else if (e_alt_held()) cursor = "grab";
  else if (imageLoaded && patchMode === "circle") cursor = "crosshair";
  else if (imageLoaded && patchMode === "box") cursor = "crosshair";

  return (
    <div
      ref={containerRef}
      onWheel={handleWheel}
      onMouseDown={handleMouseDown}
      onMouseMove={handleMouseMove}
      onMouseUp={handleMouseUp}
      onMouseLeave={handleMouseLeave}
      onContextMenu={handleContextMenu}
      style={{
        position: "relative",
        flex: 1,
        background: BG_PRIMARY,
        overflow: "hidden",
        cursor,
      }}
    >
      {imageLoaded && imgScreen && (
        <img
          src={imageUrl}
          alt=""
          draggable={false}
          style={{
            position: "absolute",
            left: imgScreen.x - (imageWidth * zoom) / 2,
            top: imgScreen.y - (imageHeight * zoom) / 2,
            width: imageWidth * zoom,
            height: imageHeight * zoom,
            pointerEvents: "none",
            imageRendering: zoom > 2 ? "pixelated" : "auto",
          }}
        />
      )}

      {/* Clipping/saturation mask overlay (computed once on toggle) */}
      {imageLoaded && imgScreen && overlayMaskUrl && (overlays.clipping || overlays.saturation) && (
        <img
          src={overlayMaskUrl}
          alt=""
          draggable={false}
          style={{
            position: "absolute",
            left: imgScreen.x - (imageWidth * zoom) / 2,
            top: imgScreen.y - (imageHeight * zoom) / 2,
            width: imageWidth * zoom,
            height: imageHeight * zoom,
            pointerEvents: "none",
            mixBlendMode: "normal",
            opacity: 1,
          }}
        />
      )}

      <canvas
        ref={overlayCanvasRef}
        style={{
          position: "absolute",
          top: 0,
          left: 0,
          pointerEvents: "none",
        }}
      />

      {!imageLoaded && imageUrl && (
        <div
          style={{
            position: "absolute",
            inset: 0,
            display: "flex",
            alignItems: "center",
            justifyContent: "center",
            color: TEXT_MUTED,
            fontFamily: "system-ui, sans-serif",
          }}
        >
          loading…
        </div>
      )}
      {!imageUrl && (
        <div
          style={{
            position: "absolute",
            inset: 0,
            display: "flex",
            alignItems: "center",
            justifyContent: "center",
            color: TEXT_MUTED,
            fontFamily: "system-ui, sans-serif",
          }}
        >
          Select a BG to begin
        </div>
      )}
    </div>
  );
}

// Tiny helper — Alt key hold detection without managing extra state.
let _altHeld = false;
if (typeof window !== "undefined") {
  window.addEventListener("keydown", (e) => { if (e.key === "Alt") _altHeld = true; });
  window.addEventListener("keyup", (e) => { if (e.key === "Alt") _altHeld = false; });
  window.addEventListener("blur", () => { _altHeld = false; });
}
function e_alt_held() { return _altHeld; }

