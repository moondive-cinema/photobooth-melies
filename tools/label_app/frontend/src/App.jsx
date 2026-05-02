import { useEffect, useState, useCallback, useMemo } from "react";
import Canvas from "./components/Canvas.jsx";
import { Btn, MBtn, Sld, Tip } from "./components/ui.jsx";
import {
  THEME, BG_PANEL, BG_SECTION, BG_PRIMARY, BORDER, BORDER_SOFT,
  TEXT_LIGHT, TEXT_MUTED, ANCHOR_COLORS,
  PATCH_RADIUS_DEFAULT, PATCH_RADIUS_MIN, PATCH_RADIUS_MAX,
  LS_BG_FOLDER, LS_PATCH_RADIUS, LS_PATCH_MODE,
} from "./utils/constants.js";
import * as api from "./utils/api.js";

const ANCHOR_KEYS = ["white", "black", "mid_gray"];

function lsGet(k, fallback) {
  try {
    const v = localStorage.getItem(k);
    return v == null ? fallback : v;
  } catch {
    return fallback;
  }
}
function lsSet(k, v) {
  try { localStorage.setItem(k, String(v)); } catch {}
}

export default function App() {
  // ── Folder & BG list ──────────────────────────────────────────────────
  const [bgFolder, setBgFolder] = useState(() => lsGet(LS_BG_FOLDER, ""));
  const [folderInput, setFolderInput] = useState(() => lsGet(LS_BG_FOLDER, ""));
  const [bgList, setBgList] = useState([]);
  const [currentIndex, setCurrentIndex] = useState(0);
  const [imageDims, setImageDims] = useState({ w: 0, h: 0 });

  // ── Active anchor / patches ───────────────────────────────────────────
  const [activeAnchor, setActiveAnchor] = useState("white");
  const [patches, setPatches] = useState({ white: [], black: [], mid_gray: [] });
  const [selectedPatch, setSelectedPatch] = useState(null);

  // ── Mode ──────────────────────────────────────────────────────────────
  const [patchMode, setPatchMode] = useState(() => lsGet(LS_PATCH_MODE, "circle"));
  const [patchRadius, setPatchRadius] = useState(
    () => parseInt(lsGet(LS_PATCH_RADIUS, String(PATCH_RADIUS_DEFAULT)), 10) || PATCH_RADIUS_DEFAULT,
  );

  // ── Canvas view ───────────────────────────────────────────────────────
  const [zoom, setZoom] = useState(1.0);
  const [pan, setPan] = useState({ x: 0, y: 0 });

  // ── Pixel hover (used by RightPanel in Commit 4) ──────────────────────
  const [hoverPixel, setHoverPixel] = useState(null);

  // Persist localStorage
  useEffect(() => { lsSet(LS_BG_FOLDER, bgFolder); }, [bgFolder]);
  useEffect(() => { lsSet(LS_PATCH_RADIUS, patchRadius); }, [patchRadius]);
  useEffect(() => { lsSet(LS_PATCH_MODE, patchMode); }, [patchMode]);

  // ── Load BG folder ───────────────────────────────────────────────────
  const refreshBgList = useCallback(async (dir) => {
    if (!dir) return;
    try {
      const res = await api.listBgs(dir);
      setBgList(res.bgs || []);
      setCurrentIndex(0);
    } catch (e) {
      console.error("listBgs failed:", e);
      setBgList([]);
    }
  }, []);

  useEffect(() => {
    if (bgFolder) refreshBgList(bgFolder);
  }, [bgFolder, refreshBgList]);

  // ── Current BG / image dimensions ─────────────────────────────────────
  const currentBg = bgList[currentIndex] || null;
  const imageUrl = currentBg ? api.loadImageUrl(currentBg.path) : null;

  useEffect(() => {
    if (!currentBg) {
      setImageDims({ w: 0, h: 0 });
      return;
    }
    setPatches({ white: [], black: [], mid_gray: [] });
    setSelectedPatch(null);
    setZoom(1.0);
    setPan({ x: 0, y: 0 });
    // Histogram → also yields dimensions (cheap server roundtrip)
    api.histogram(currentBg.path).then((h) => {
      setImageDims({ w: h.width, h: h.height });
    }).catch((e) => console.error("histogram failed:", e));
  }, [currentBg]);

  // ── Patch operations ──────────────────────────────────────────────────
  const handleAddPatch = useCallback((anchor, patch) => {
    setPatches((prev) => ({
      ...prev,
      [anchor]: [...prev[anchor], patch],
    }));
  }, []);

  const handleRemovePatch = useCallback((anchor, index) => {
    setPatches((prev) => ({
      ...prev,
      [anchor]: prev[anchor].filter((_, i) => i !== index),
    }));
    setSelectedPatch((sel) => {
      if (!sel) return null;
      if (sel.anchor === anchor && sel.index === index) return null;
      if (sel.anchor === anchor && sel.index > index) return { ...sel, index: sel.index - 1 };
      return sel;
    });
  }, []);

  const handleSelectPatch = useCallback((anchor, index) => {
    setSelectedPatch({ anchor, index });
  }, []);

  // ── Keyboard shortcuts ────────────────────────────────────────────────
  useEffect(() => {
    function handler(e) {
      const t = e.target;
      if (t && (t.tagName === "INPUT" || t.tagName === "TEXTAREA")) return;
      if (e.key === "w" || e.key === "W") { setActiveAnchor("white"); return; }
      if (e.key === "b" || e.key === "B") { setActiveAnchor("black"); return; }
      if (e.key === "m" || e.key === "M") { setActiveAnchor("mid_gray"); return; }
      if (e.key === "c" || e.key === "C") { setPatchMode("circle"); return; }
      if (e.key === "x" || e.key === "X") { setPatchMode("box"); return; }
      if (e.key === "[") { setPatchRadius((r) => Math.max(PATCH_RADIUS_MIN, r - 5)); return; }
      if (e.key === "]") { setPatchRadius((r) => Math.min(PATCH_RADIUS_MAX, r + 5)); return; }
      if (e.key === "Escape") { setSelectedPatch(null); return; }
      if (e.key === "Delete" || e.key === "Backspace") {
        if (selectedPatch) {
          handleRemovePatch(selectedPatch.anchor, selectedPatch.index);
          e.preventDefault();
        }
        return;
      }
      if (e.key === "ArrowLeft") {
        setCurrentIndex((i) => Math.max(0, i - 1));
        return;
      }
      if (e.key === "ArrowRight") {
        setCurrentIndex((i) => Math.min(bgList.length - 1, i + 1));
        return;
      }
      if (e.key === "f" || e.key === "F") {
        setZoom(1.0);
        setPan({ x: 0, y: 0 });
        return;
      }
    }
    window.addEventListener("keydown", handler);
    return () => window.removeEventListener("keydown", handler);
  }, [selectedPatch, handleRemovePatch, bgList.length]);

  // ── UI ────────────────────────────────────────────────────────────────
  function applyFolder() {
    setBgFolder(folderInput.trim());
  }

  return (
    <div style={{ display: "flex", flexDirection: "column", height: "100vh", background: BG_PRIMARY }}>
      {/* Toolbar */}
      <div style={{
        display: "flex", alignItems: "center", gap: 10,
        padding: "10px 14px", borderBottom: `1px solid ${BORDER}`,
        background: BG_PANEL,
      }}>
        <span style={{
          color: THEME, fontWeight: 700, letterSpacing: 2, fontSize: 13,
          fontFamily: "system-ui, sans-serif",
        }}>
          ▶ BG ANCHOR LABELER
        </span>
        <input
          type="text"
          placeholder="/path/to/data/bg_candidates"
          value={folderInput}
          onChange={(e) => setFolderInput(e.target.value)}
          onKeyDown={(e) => { if (e.key === "Enter") applyFolder(); }}
          style={{ width: 320 }}
        />
        <Btn onClick={applyFolder}>Load</Btn>

        {bgList.length > 0 && (
          <select
            value={currentIndex}
            onChange={(e) => setCurrentIndex(parseInt(e.target.value, 10))}
            style={{
              background: BG_SECTION,
              color: TEXT_LIGHT,
              border: `1px solid ${BORDER_SOFT}`,
              padding: "4px 6px",
              fontFamily: "ui-monospace, Menlo, monospace",
              fontSize: 11,
            }}
          >
            {bgList.map((bg, i) => {
              const status = bg.has_label
                ? (bg.white_labeled && bg.black_labeled ? "🟢" : "🟡")
                : "⚪";
              return (
                <option key={bg.path} value={i}>
                  {status} {bg.filename}
                </option>
              );
            })}
          </select>
        )}

        <span style={{ flex: 1 }} />

        <span style={{ color: TEXT_MUTED, fontSize: 10 }}>
          {currentBg ? `${imageDims.w}×${imageDims.h}` : ""}
        </span>
      </div>

      {/* Body: scaffold for Commit 3 — full LeftPanel/RightPanel arrives in
          Commit 4. For Commit 3 we expose the minimum controls necessary for
          Canvas verification (active anchor toggle + mode + radius). */}
      <div style={{ display: "flex", flex: 1, minHeight: 0 }}>
        <ScaffoldLeftPanel
          activeAnchor={activeAnchor}
          setActiveAnchor={setActiveAnchor}
          patchMode={patchMode}
          setPatchMode={setPatchMode}
          patchRadius={patchRadius}
          setPatchRadius={setPatchRadius}
          patches={patches}
          onClear={(anchor) => setPatches((p) => ({ ...p, [anchor]: [] }))}
        />

        <Canvas
          imageUrl={imageUrl}
          imageWidth={imageDims.w}
          imageHeight={imageDims.h}
          patches={patches}
          activeAnchor={activeAnchor}
          patchMode={patchMode}
          patchRadius={patchRadius}
          selectedPatch={selectedPatch}
          onAddPatch={handleAddPatch}
          onRemovePatch={handleRemovePatch}
          onSelectPatch={handleSelectPatch}
          onPixelHover={setHoverPixel}
          zoom={zoom}
          onZoomChange={setZoom}
          pan={pan}
          onPanChange={setPan}
        />

        <ScaffoldRightPanel hoverPixel={hoverPixel} zoom={zoom} setZoom={setZoom} />
      </div>
    </div>
  );
}

// ── Minimal LeftPanel scaffold (Commit 3 only). Full panel in Commit 4. ──

function ScaffoldLeftPanel({
  activeAnchor, setActiveAnchor,
  patchMode, setPatchMode,
  patchRadius, setPatchRadius,
  patches, onClear,
}) {
  return (
    <div style={{
      width: 224, background: BG_PANEL, borderRight: `1px solid ${BORDER}`,
      display: "flex", flexDirection: "column", overflow: "auto",
    }}>
      <ScaffoldSection label="ANCHOR">
        <div style={{ display: "flex", gap: 4 }}>
          {ANCHOR_KEYS.map((a) => (
            <MBtn
              key={a}
              active={activeAnchor === a}
              activeColor={ANCHOR_COLORS[a]}
              onClick={() => setActiveAnchor(a)}
              style={{ flex: 1, fontSize: 10, padding: "4px 6px" }}
            >
              {a === "mid_gray" ? "MID" : a.toUpperCase()}
            </MBtn>
          ))}
        </div>
        <div style={{ marginTop: 6, fontSize: 9, color: TEXT_MUTED, fontFamily: "system-ui, sans-serif" }}>
          Shortcut: W / B / M
        </div>
      </ScaffoldSection>

      <ScaffoldSection label="MODE">
        <div style={{ display: "flex", gap: 4, marginBottom: 8 }}>
          <MBtn active={patchMode === "circle"} onClick={() => setPatchMode("circle")} style={{ flex: 1 }}>
            ○ Circle
          </MBtn>
          <MBtn active={patchMode === "box"} onClick={() => setPatchMode("box")} style={{ flex: 1 }}>
            □ Box
          </MBtn>
        </div>
        {patchMode === "circle" && (
          <Sld
            value={patchRadius}
            min={PATCH_RADIUS_MIN}
            max={PATCH_RADIUS_MAX}
            step={1}
            onChange={setPatchRadius}
            unit="px"
            label="Radius"
          />
        )}
      </ScaffoldSection>

      {ANCHOR_KEYS.map((a) => {
        const list = patches[a] || [];
        const color = ANCHOR_COLORS[a];
        return (
          <ScaffoldSection
            key={a}
            label={`${a.toUpperCase().replace("_", "-")} (${list.length})`}
            accent={color}
          >
            {list.length === 0 ? (
              <div style={{ color: TEXT_MUTED, fontSize: 10 }}>No patches</div>
            ) : (
              <div style={{ fontSize: 10 }}>
                {list.map((p, i) => (
                  <div key={i} style={{ color, padding: "2px 0" }}>
                    #{i + 1} {p.type === "circle" ? `r=${p.r}` : `${p.w}×${p.h}`}
                  </div>
                ))}
                <Btn small style={{ marginTop: 6 }} onClick={() => onClear(a)}>Clear</Btn>
              </div>
            )}
          </ScaffoldSection>
        );
      })}
    </div>
  );
}

function ScaffoldRightPanel({ hoverPixel, zoom, setZoom }) {
  return (
    <div style={{
      width: 280, background: BG_PANEL, borderLeft: `1px solid ${BORDER}`,
      padding: 11, fontFamily: "ui-monospace, Menlo, monospace", fontSize: 11,
      overflow: "auto",
    }}>
      <div style={{ color: TEXT_MUTED, fontSize: 9, letterSpacing: 1.5, marginBottom: 4 }}>ZOOM</div>
      <div style={{ marginBottom: 11 }}>
        <span style={{ color: THEME, fontSize: 13 }}>{Math.round(zoom * 100)}%</span>
        <span style={{ marginLeft: 8 }}>
          <Btn small onClick={() => setZoom((z) => Math.max(0.1, z / 1.5))}>−</Btn>
          <Btn small style={{ marginLeft: 4 }} onClick={() => setZoom(1.0)}>FIT</Btn>
          <Btn small style={{ marginLeft: 4 }} onClick={() => setZoom((z) => Math.min(8, z * 1.5))}>+</Btn>
        </span>
      </div>

      <div style={{ color: TEXT_MUTED, fontSize: 9, letterSpacing: 1.5, marginBottom: 4 }}>PIXEL INFO</div>
      {hoverPixel ? (
        <div>
          <div>Position: ({hoverPixel.x}, {hoverPixel.y})</div>
          <div>RGB: ({hoverPixel.r}, {hoverPixel.g}, {hoverPixel.b})</div>
          <div>Hex: {hoverPixel.hex}</div>
          <div>L (Oklab): {hoverPixel.L.toFixed(3)}</div>
          <div>C (Oklab): {hoverPixel.C.toFixed(3)}</div>
          <div>a, b: {hoverPixel.a.toFixed(3)}, {hoverPixel.b.toFixed(3)}</div>
          <div>Luma709: {hoverPixel.luma709.toFixed(3)}</div>
        </div>
      ) : (
        <div style={{ color: TEXT_MUTED }}>(hover over canvas)</div>
      )}

      <div style={{
        marginTop: 16, padding: 8, background: BG_SECTION, fontSize: 10,
        color: TEXT_MUTED, fontFamily: "system-ui, sans-serif",
      }}>
        Commit 3 scaffold — Histogram, Validation, JSON preview, Save flow
        arrive in Commits 4–5. Click/drag to add patches. Right-click to delete.
        Shortcuts: W/B/M to switch anchor, C/X for mode, [/] for radius.
      </div>
    </div>
  );
}

function ScaffoldSection({ label, children, accent }) {
  return (
    <div style={{
      borderBottom: `1px solid ${BORDER_SOFT}`,
      borderLeft: accent ? `2px solid ${accent}` : "none",
      padding: "8px 11px",
    }}>
      <div style={{
        color: TEXT_MUTED, fontSize: 9, letterSpacing: 1.5,
        marginBottom: 6, fontFamily: "system-ui, sans-serif", fontWeight: 600,
      }}>
        {label}
      </div>
      {children}
    </div>
  );
}
