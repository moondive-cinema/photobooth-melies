import { useEffect, useState, useCallback, useMemo, useRef } from "react";
import Canvas from "./components/Canvas.jsx";
import Toolbar from "./components/Toolbar.jsx";
import LeftPanel from "./components/LeftPanel.jsx";
import RightPanel from "./components/RightPanel.jsx";
import { Modal } from "./components/ui.jsx";
import {
  BG_PRIMARY, ERROR, SUCCESS, TEXT_LIGHT, BG_PANEL,
  PATCH_RADIUS_DEFAULT, PATCH_RADIUS_MIN, PATCH_RADIUS_MAX,
  SCHEMA_VERSION,
  LS_BG_FOLDER, LS_PATCH_RADIUS, LS_PATCH_MODE,
} from "./utils/constants.js";
import { validateAnchor, aggregateValidationKind } from "./utils/validation.js";
import * as api from "./utils/api.js";

const ANCHOR_KEYS = ["white", "black", "mid_gray"];
const EMPTY_AGG = { white: null, black: null, mid_gray: null };
const EMPTY_MEAS = { white: [], black: [], mid_gray: [] };
const EMPTY_PATCHES = { white: [], black: [], mid_gray: [] };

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
  const [bgList, setBgList] = useState([]);
  const [currentIndex, setCurrentIndex] = useState(0);
  const [imageDims, setImageDims] = useState({ w: 0, h: 0 });
  const [histogramData, setHistogramData] = useState(null);

  // ── Active anchor / patches ───────────────────────────────────────────
  const [activeAnchor, setActiveAnchor] = useState("white");
  const [patches, setPatches] = useState(EMPTY_PATCHES);
  const [measurements, setMeasurements] = useState(EMPTY_MEAS);
  const [aggregates, setAggregates] = useState(EMPTY_AGG);
  const [selectedPatch, setSelectedPatch] = useState(null);

  // ── Mode ──────────────────────────────────────────────────────────────
  const [patchMode, setPatchMode] = useState(() => lsGet(LS_PATCH_MODE, "circle"));
  const [patchRadius, setPatchRadius] = useState(
    () => parseInt(lsGet(LS_PATCH_RADIUS, String(PATCH_RADIUS_DEFAULT)), 10) || PATCH_RADIUS_DEFAULT,
  );

  // ── Canvas view ───────────────────────────────────────────────────────
  const [zoom, setZoom] = useState(1.0);
  const [pan, setPan] = useState({ x: 0, y: 0 });

  // ── UI state ─────────────────────────────────────────────────────────
  const [hoverPixel, setHoverPixel] = useState(null);
  const [showPatches, setShowPatches] = useState(true);
  const [overlays, setOverlays] = useState({ clipping: false, saturation: false });

  // ── Save tracking ─────────────────────────────────────────────────────
  const [dirty, setDirty] = useState(false);

  // localStorage persistence
  useEffect(() => { lsSet(LS_BG_FOLDER, bgFolder); }, [bgFolder]);
  useEffect(() => { lsSet(LS_PATCH_RADIUS, patchRadius); }, [patchRadius]);
  useEffect(() => { lsSet(LS_PATCH_MODE, patchMode); }, [patchMode]);

  // ── BG list ──────────────────────────────────────────────────────────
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

  // ── Current BG transition ────────────────────────────────────────────
  const currentBg = bgList[currentIndex] || null;
  const imageUrl = currentBg ? api.loadImageUrl(currentBg.path) : null;

  useEffect(() => {
    if (!currentBg) {
      setImageDims({ w: 0, h: 0 });
      setHistogramData(null);
      setPatches(EMPTY_PATCHES);
      setMeasurements(EMPTY_MEAS);
      setAggregates(EMPTY_AGG);
      setSelectedPatch(null);
      setDirty(false);
      return;
    }
    setSelectedPatch(null);
    setZoom(1.0);
    setPan({ x: 0, y: 0 });
    setDirty(false);
    setOverlays({ clipping: false, saturation: false });

    // Histogram + dimensions
    api.histogram(currentBg.path)
      .then((h) => {
        setImageDims({ w: h.width, h: h.height });
        setHistogramData(h);
      })
      .catch((e) => console.error("histogram failed:", e));

    // Existing label load
    api.loadPreset(currentBg.label_path)
      .then((res) => {
        if (res.preset) {
          loadPatchesFromPreset(res.preset);
        } else {
          setPatches(EMPTY_PATCHES);
          setMeasurements(EMPTY_MEAS);
          setAggregates(EMPTY_AGG);
        }
      })
      .catch((e) => {
        console.error("loadPreset failed:", e);
        setPatches(EMPTY_PATCHES);
        setMeasurements(EMPTY_MEAS);
        setAggregates(EMPTY_AGG);
      });
  }, [currentBg]); // eslint-disable-line

  function loadPatchesFromPreset(preset) {
    const next = { white: [], black: [], mid_gray: [] };
    for (const a of ANCHOR_KEYS) {
      const entry = preset.anchors?.[a];
      if (entry && Array.isArray(entry.patches)) {
        next[a] = entry.patches;
      }
    }
    setPatches(next);
  }

  // ── Debounced /measure_patches whenever patches change ────────────────
  const measureTimerRef = useRef(null);
  useEffect(() => {
    if (!currentBg) return;
    if (measureTimerRef.current) clearTimeout(measureTimerRef.current);
    measureTimerRef.current = setTimeout(async () => {
      const newMeas = { white: [], black: [], mid_gray: [] };
      const newAgg = { white: null, black: null, mid_gray: null };
      for (const a of ANCHOR_KEYS) {
        if (!patches[a] || patches[a].length === 0) continue;
        try {
          const res = await api.measurePatches(currentBg.path, patches[a]);
          newMeas[a] = res.measurements;
          newAgg[a] = res.aggregate;
        } catch (e) {
          console.error("measurePatches failed:", e);
        }
      }
      setMeasurements(newMeas);
      setAggregates(newAgg);
    }, 80);
    return () => {
      if (measureTimerRef.current) clearTimeout(measureTimerRef.current);
    };
  }, [patches, currentBg]);

  // ── Patch ops (mark dirty) ────────────────────────────────────────────
  const handleAddPatch = useCallback((anchor, patch) => {
    setPatches((prev) => ({ ...prev, [anchor]: [...prev[anchor], patch] }));
    setDirty(true);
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
    setDirty(true);
  }, []);

  const handleSelectPatch = useCallback((anchor, index) => {
    setSelectedPatch({ anchor, index });
  }, []);

  const handleClearAnchor = useCallback((anchor) => {
    setPatches((prev) => ({ ...prev, [anchor]: [] }));
    setDirty(true);
  }, []);

  // ── BG navigation (with dirty warning) ────────────────────────────────
  const handleSelectBg = useCallback((idx) => {
    if (dirty) {
      const ok = window.confirm("Unsaved changes will be lost. Continue?");
      if (!ok) return;
    }
    setCurrentIndex(idx);
  }, [dirty]);

  // ── Build full preset JSON for save / preview ────────────────────────
  const presetJson = useMemo(() => {
    if (!currentBg) return null;
    const buildEntry = (anchor) => {
      const ps = patches[anchor];
      const agg = aggregates[anchor];
      if (!ps || ps.length === 0 || !agg) return null;
      return {
        patches: ps,
        L: agg.L,
        C: agg.C,
        a: agg.a,
        b: agg.b,
        L_std_across_patches: agg.L_std_across_patches,
        source: "manual",
        confidence: null,
        predicted_at: null,
        verified_at: new Date().toISOString(),
      };
    };
    return {
      schema_version: SCHEMA_VERSION,
      bg_id: currentBg.filename.replace(/\.[^.]+$/, ""),
      bg_path: currentBg.path,
      anchors: {
        white: buildEntry("white"),
        black: buildEntry("black"),
        mid_gray: buildEntry("mid_gray"),
      },
      context: null,
      composition: null,
    };
  }, [currentBg, patches, aggregates]);

  const anchorAverages = useMemo(() => ({
    white: aggregates.white?.L ?? null,
    black: aggregates.black?.L ?? null,
    mid_gray: aggregates.mid_gray?.L ?? null,
  }), [aggregates]);

  // ── Save (with validation confirm + toast feedback) ──────────────────
  const [saving, setSaving] = useState(false);
  const [saveConfirm, setSaveConfirm] = useState(null);  // {warnings: [...]} | null
  const [toast, setToast] = useState(null);  // {kind: "ok"|"err", text}

  const showToast = useCallback((kind, text) => {
    setToast({ kind, text });
    setTimeout(() => setToast(null), 2500);
  }, []);

  const performSave = useCallback(async () => {
    if (!currentBg || !presetJson) return;
    setSaving(true);
    try {
      await api.savePreset(currentBg.label_path, presetJson);
      setDirty(false);
      // refresh list to update status indicators
      const res = await api.listBgs(bgFolder);
      const sameIdx = res.bgs.findIndex((b) => b.path === currentBg.path);
      setBgList(res.bgs);
      if (sameIdx >= 0) setCurrentIndex(sameIdx);
      showToast("ok", `Saved: ${currentBg.filename}`);
    } catch (e) {
      showToast("err", `Save failed: ${e.message}`);
    } finally {
      setSaving(false);
      setSaveConfirm(null);
    }
  }, [currentBg, presetJson, bgFolder, showToast]);

  const handleSave = useCallback(() => {
    if (!currentBg || !presetJson) return;

    // 라벨이 하나도 없으면 막음
    const hasAny = ANCHOR_KEYS.some((a) => (patches[a]?.length || 0) > 0);
    if (!hasAny) {
      showToast("err", "No patches to save. Add at least one anchor.");
      return;
    }

    // validation warning 수집
    const warnings = [];
    for (const a of ANCHOR_KEYS) {
      if (!patches[a] || patches[a].length === 0) continue;
      const rules = validateAnchor(a, aggregates[a], measurements[a]);
      const kind = aggregateValidationKind(rules);
      if (kind === "warn" || kind === "fail") {
        for (const r of rules) {
          if (r.kind === "warn" || r.kind === "fail") {
            warnings.push({ anchor: a, ...r });
          }
        }
      }
    }

    if (warnings.length > 0) {
      setSaveConfirm({ warnings });
    } else {
      performSave();
    }
  }, [currentBg, presetJson, patches, aggregates, measurements, performSave, showToast]);

  // beforeunload warning
  useEffect(() => {
    function onBeforeUnload(e) {
      if (dirty) {
        e.preventDefault();
        e.returnValue = "";
      }
    }
    window.addEventListener("beforeunload", onBeforeUnload);
    return () => window.removeEventListener("beforeunload", onBeforeUnload);
  }, [dirty]);

  // ── Keyboard shortcuts ────────────────────────────────────────────────
  useEffect(() => {
    function handler(e) {
      const t = e.target;
      if (t && (t.tagName === "INPUT" || t.tagName === "TEXTAREA")) return;

      // Ctrl/Cmd+S → save
      if ((e.ctrlKey || e.metaKey) && (e.key === "s" || e.key === "S")) {
        e.preventDefault();
        handleSave();
        return;
      }

      if (e.key === "w" || e.key === "W") { setActiveAnchor("white"); return; }
      if (e.key === "b" || e.key === "B") { setActiveAnchor("black"); return; }
      if (e.key === "m" || e.key === "M") { setActiveAnchor("mid_gray"); return; }
      if (e.key === "c" || e.key === "C") { setPatchMode("circle"); return; }
      if (e.key === "x" || e.key === "X") { setPatchMode("box"); return; }
      if (e.key === "h" || e.key === "H") { setShowPatches((v) => !v); return; }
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
        if (currentIndex > 0) handleSelectBg(currentIndex - 1);
        return;
      }
      if (e.key === "ArrowRight") {
        if (currentIndex < bgList.length - 1) handleSelectBg(currentIndex + 1);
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
  }, [
    selectedPatch, handleRemovePatch, currentIndex, bgList.length,
    handleSelectBg, handleSave,
  ]);

  // ── Render ────────────────────────────────────────────────────────────
  return (
    <div style={{ display: "flex", flexDirection: "column", height: "100vh", background: BG_PRIMARY }}>
      <Toolbar
        bgFolder={bgFolder}
        onSetFolder={setBgFolder}
        bgList={bgList}
        currentIndex={currentIndex}
        onSelectBg={handleSelectBg}
        onSave={handleSave}
        dirty={dirty}
        saving={saving}
        imageDims={imageDims}
      />

      <div style={{ display: "flex", flex: 1, minHeight: 0 }}>
        <LeftPanel
          activeAnchor={activeAnchor}
          setActiveAnchor={setActiveAnchor}
          patchMode={patchMode}
          setPatchMode={setPatchMode}
          patchRadius={patchRadius}
          setPatchRadius={setPatchRadius}
          patches={patches}
          measurements={measurements}
          aggregates={aggregates}
          selectedPatch={selectedPatch}
          onSelectPatch={handleSelectPatch}
          onRemovePatch={handleRemovePatch}
          onClearAnchor={handleClearAnchor}
          showPatches={showPatches}
          setShowPatches={setShowPatches}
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
          showPatches={showPatches}
          overlays={overlays}
        />

        <RightPanel
          zoom={zoom}
          onZoomChange={setZoom}
          onFit={() => { setZoom(1.0); setPan({ x: 0, y: 0 }); }}
          hoverPixel={hoverPixel}
          histogramData={histogramData}
          anchorAverages={anchorAverages}
          overlays={overlays}
          setOverlays={setOverlays}
          jsonPreview={presetJson}
        />
      </div>

      {/* Save confirm dialog (validation warnings) */}
      <Modal
        open={saveConfirm != null}
        onClose={() => setSaveConfirm(null)}
        title="Save with warnings?"
        onConfirm={performSave}
        confirmLabel="Save anyway"
      >
        <div style={{ marginBottom: 8 }}>
          {(saveConfirm?.warnings.length || 0)} validation warning(s) detected:
        </div>
        <ul style={{ margin: 0, paddingLeft: 18, fontSize: 11 }}>
          {saveConfirm?.warnings.map((w, i) => (
            <li key={i} style={{ marginBottom: 2 }}>
              <strong>{w.anchor.toUpperCase()}</strong> {w.label}: {w.value} — {w.message}
            </li>
          ))}
        </ul>
      </Modal>

      {/* Toast */}
      {toast && (
        <div style={{
          position: "fixed",
          bottom: 20,
          left: "50%",
          transform: "translateX(-50%)",
          background: BG_PANEL,
          color: TEXT_LIGHT,
          padding: "8px 14px",
          border: `1px solid ${toast.kind === "ok" ? SUCCESS : ERROR}`,
          fontSize: 11,
          fontFamily: "system-ui, sans-serif",
          zIndex: 3000,
        }}>
          <span style={{
            color: toast.kind === "ok" ? SUCCESS : ERROR,
            marginRight: 6,
          }}>
            {toast.kind === "ok" ? "✓" : "✗"}
          </span>
          {toast.text}
        </div>
      )}
    </div>
  );
}
