import { useState, useMemo } from "react";
import Histogram from "./Histogram.jsx";
import { Btn, Sec, Toggle, Sld } from "./ui.jsx";
import {
  ANCHOR_COLORS, BG_PANEL, BG_SECTION, BORDER, BORDER_SOFT,
  TEXT_LIGHT, TEXT_MUTED, TEXT_DIM, THEME, ZOOM_STEPS,
} from "../utils/constants.js";

export default function RightPanel({
  zoom, onZoomChange, onFit,
  hoverPixel,
  histogramData, anchorAverages,
  overlays, setOverlays,
  jsonPreview,
}) {
  return (
    <div style={{
      width: 280,
      background: BG_PANEL,
      borderLeft: `1px solid ${BORDER}`,
      display: "flex",
      flexDirection: "column",
      overflow: "auto",
    }}>
      <Sec label="ZOOM">
        <ZoomControl zoom={zoom} onZoomChange={onZoomChange} onFit={onFit} />
      </Sec>

      <Sec label="PIXEL INFO">
        <PixelInfoBlock pixel={hoverPixel} />
      </Sec>

      <Sec label="HISTOGRAM (L)">
        <Histogram
          data={histogramData}
          hoverL={hoverPixel?.L}
          anchorAverages={anchorAverages}
        />
        {histogramData?.clip_ratio !== undefined && (
          <div style={{
            marginTop: 4, fontSize: 9, color: TEXT_MUTED,
            fontFamily: "system-ui, sans-serif",
          }}>
            clip ratio (L &gt; 0.99): {(histogramData.clip_ratio * 100).toFixed(2)}%
          </div>
        )}
      </Sec>

      <Sec label="OVERLAY">
        <div style={{ display: "flex", flexDirection: "column", gap: 4 }}>
          <Toggle
            checked={overlays.clipping}
            onChange={(v) => setOverlays((o) => ({ ...o, clipping: v }))}
            label="Clipping (L > 0.99)"
          />
          <Toggle
            checked={overlays.saturation}
            onChange={(v) => setOverlays((o) => ({ ...o, saturation: v }))}
            label="Saturation (C > 0.05)"
          />
        </div>
      </Sec>

      <JsonPreviewSection json={jsonPreview} />
    </div>
  );
}

function ZoomControl({ zoom, onZoomChange, onFit }) {
  return (
    <div>
      <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
        <span style={{ color: THEME, fontSize: 14, fontWeight: 600, minWidth: 40 }}>
          {Math.round(zoom * 100)}%
        </span>
        <Btn small onClick={() => onZoomChange(Math.max(0.1, zoom / 1.5))}>−</Btn>
        <Btn small onClick={onFit}>FIT</Btn>
        <Btn small onClick={() => onZoomChange(Math.min(8, zoom * 1.5))}>+</Btn>
      </div>
      <div style={{ marginTop: 6, display: "flex", flexWrap: "wrap", gap: 4 }}>
        {ZOOM_STEPS.map((z) => (
          <Btn
            key={z}
            small
            onClick={() => onZoomChange(z)}
            style={{
              fontSize: 9,
              padding: "1px 5px",
              color: Math.abs(zoom - z) < 0.01 ? "#000" : TEXT_LIGHT,
              background: Math.abs(zoom - z) < 0.01 ? THEME : "transparent",
              borderColor: Math.abs(zoom - z) < 0.01 ? THEME : BORDER_SOFT,
            }}
          >
            {Math.round(z * 100)}%
          </Btn>
        ))}
      </div>
    </div>
  );
}

function PixelInfoBlock({ pixel }) {
  if (!pixel) {
    return (
      <div style={{
        color: TEXT_DIM,
        fontFamily: "system-ui, sans-serif",
        fontSize: 10,
      }}>
        (hover over canvas)
      </div>
    );
  }
  const fmt = (n) => (n >= 0 ? "+" : "") + n.toFixed(3);
  const swatch = (
    <span
      style={{
        display: "inline-block",
        width: 10,
        height: 10,
        background: pixel.hex,
        border: `1px solid ${BORDER_SOFT}`,
        marginLeft: 6,
        verticalAlign: "middle",
      }}
    />
  );
  return (
    <div style={{ fontSize: 10, fontFamily: "ui-monospace, Menlo, monospace" }}>
      <Line label="Position" value={`(${pixel.x}, ${pixel.y})`} />
      <Line
        label="RGB"
        value={(
          <span>
            ({pixel.r}, {pixel.g}, {pixel.b}) {swatch}
          </span>
        )}
      />
      <Line label="Hex" value={pixel.hex} />
      <Line label="L (Oklab)" value={pixel.L.toFixed(3)} />
      <Line label="C (Oklab)" value={pixel.C.toFixed(3)} />
      <Line label="a, b" value={`${fmt(pixel.a)}, ${fmt(pixel.b)}`} />
      <Line label="Luma709" value={pixel.luma709.toFixed(3)} />
    </div>
  );
}

function Line({ label, value }) {
  return (
    <div style={{ display: "flex", padding: "1px 0" }}>
      <span style={{ color: TEXT_MUTED, minWidth: 76 }}>{label}:</span>
      <span style={{ color: TEXT_LIGHT, flex: 1 }}>{value}</span>
    </div>
  );
}

function JsonPreviewSection({ json }) {
  const [expanded, setExpanded] = useState(false);
  const text = useMemo(() => {
    if (!json) return "(empty)";
    try {
      return JSON.stringify(json, null, 2);
    } catch {
      return "(invalid)";
    }
  }, [json]);

  return (
    <Sec
      label="JSON PREVIEW"
      action={(
        <Btn small onClick={(e) => { e.stopPropagation(); setExpanded((v) => !v); }}>
          {expanded ? "Collapse" : "Expand"}
        </Btn>
      )}
    >
      <pre style={{
        margin: 0,
        background: BG_SECTION,
        border: `1px solid ${BORDER_SOFT}`,
        padding: 6,
        fontSize: 10,
        fontFamily: "ui-monospace, Menlo, monospace",
        color: TEXT_LIGHT,
        whiteSpace: "pre",
        overflow: "auto",
        maxHeight: expanded ? 360 : 80,
        lineHeight: 1.4,
      }}>
        {text}
      </pre>
    </Sec>
  );
}
