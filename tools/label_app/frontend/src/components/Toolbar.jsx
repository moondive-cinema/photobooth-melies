import { useState, useEffect } from "react";
import { Btn, Modal } from "./ui.jsx";
import {
  THEME, BG_PANEL, BG_SECTION, BORDER, BORDER_SOFT,
  TEXT_LIGHT, TEXT_MUTED, TEXT_DIM,
} from "../utils/constants.js";
import * as api from "../utils/api.js";

export default function Toolbar({
  bgFolder, onSetFolder,
  bgList, currentIndex, onSelectBg,
  onSave, dirty, saving,
  imageDims,
}) {
  const [browserOpen, setBrowserOpen] = useState(false);

  return (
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

      <Btn onClick={() => setBrowserOpen(true)} title="Choose BG folder">
        📁 {bgFolder ? truncate(bgFolder, 32) : "BG FOLDER"}
      </Btn>

      {bgList.length > 0 && (
        <select
          value={currentIndex}
          onChange={(e) => onSelectBg(parseInt(e.target.value, 10))}
          style={{
            background: BG_SECTION,
            color: TEXT_LIGHT,
            border: `1px solid ${BORDER_SOFT}`,
            padding: "4px 6px",
            fontFamily: "ui-monospace, Menlo, monospace",
            fontSize: 11,
            minWidth: 240,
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
        {imageDims?.w ? `${imageDims.w}×${imageDims.h}` : ""}
      </span>

      <Btn disabled title="DL prediction (v1.7)">
        ⚡ AUTO PREDICT
      </Btn>

      <Btn primary onClick={onSave} disabled={!dirty || saving}>
        {saving ? "Saving…" : "↓ SAVE"}
      </Btn>

      {browserOpen && (
        <FolderBrowser
          initialPath={bgFolder}
          onSelect={(p) => { onSetFolder(p); setBrowserOpen(false); }}
          onClose={() => setBrowserOpen(false)}
        />
      )}
    </div>
  );
}

function truncate(s, n) {
  if (!s) return "";
  if (s.length <= n) return s;
  return "…" + s.slice(s.length - n + 1);
}

function FolderBrowser({ initialPath, onSelect, onClose }) {
  const [path, setPath] = useState(initialPath || "");
  const [data, setData] = useState(null);
  const [error, setError] = useState(null);

  async function navigate(p) {
    try {
      setError(null);
      const res = await api.browse(p);
      setData(res);
      setPath(res.path);
    } catch (e) {
      setError(String(e));
    }
  }

  useEffect(() => { navigate(initialPath || null); }, []); // eslint-disable-line

  return (
    <Modal open={true} onClose={onClose} title="Choose BG Folder" onConfirm={() => onSelect(path)} confirmLabel="Select">
      <div style={{ marginBottom: 10 }}>
        <input
          type="text"
          value={path}
          onChange={(e) => setPath(e.target.value)}
          onKeyDown={(e) => { if (e.key === "Enter") navigate(path); }}
          style={{ width: "100%" }}
        />
      </div>
      <div style={{ display: "flex", gap: 6, marginBottom: 10 }}>
        {data?.parent && (
          <Btn small onClick={() => navigate(data.parent)}>↑ Up</Btn>
        )}
        <Btn small onClick={() => navigate(path)}>Refresh</Btn>
      </div>
      {error && (
        <div style={{ color: "#FF5C5C", marginBottom: 10, fontSize: 10 }}>{error}</div>
      )}
      {data && (
        <div style={{
          maxHeight: 280, overflow: "auto",
          background: "#0d0d0d", border: `1px solid ${BORDER_SOFT}`,
          padding: 6, fontFamily: "ui-monospace, Menlo, monospace", fontSize: 11,
        }}>
          {data.subdirs.length === 0 && data.images.length === 0 && (
            <div style={{ color: TEXT_DIM }}>(empty)</div>
          )}
          {data.subdirs.map((d) => (
            <div
              key={`d-${d}`}
              onClick={() => navigate(`${data.path}/${d}`)}
              style={{
                padding: "2px 4px",
                cursor: "pointer",
                color: TEXT_LIGHT,
              }}
              onMouseEnter={(e) => (e.currentTarget.style.background = "#252525")}
              onMouseLeave={(e) => (e.currentTarget.style.background = "transparent")}
            >
              📁 {d}
            </div>
          ))}
          {data.images.map((f) => (
            <div key={`f-${f}`} style={{ padding: "2px 4px", color: TEXT_MUTED }}>
              🖼 {f}
            </div>
          ))}
        </div>
      )}
      <div style={{ marginTop: 8, fontSize: 9, color: TEXT_MUTED, fontFamily: "system-ui, sans-serif" }}>
        Select the folder containing BG images. JSON labels save as siblings.
      </div>
    </Modal>
  );
}
