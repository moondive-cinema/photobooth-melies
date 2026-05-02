import { useState, useRef, useEffect } from "react";
import {
  THEME, BG_PANEL, BG_SECTION, BG_HOVER,
  BORDER, BORDER_SOFT, TEXT_LIGHT, TEXT_MUTED, TEXT_DIM,
} from "../utils/constants.js";

// ── Tip — tooltip wrapper (display:contents to avoid layout shift) ───────────

export function Tip({ tip, children }) {
  const [show, setShow] = useState(false);
  const [pos, setPos] = useState({ x: 0, y: 0 });
  const ref = useRef(null);

  function handleEnter(e) {
    const rect = e.currentTarget.getBoundingClientRect();
    setPos({ x: rect.left + rect.width / 2, y: rect.bottom + 4 });
    setShow(true);
  }

  if (!tip) return children;

  return (
    <span
      style={{ display: "contents" }}
      onMouseEnter={handleEnter}
      onMouseLeave={() => setShow(false)}
      onMouseDown={() => setShow(false)}
    >
      {children}
      {show && (
        <span
          style={{
            position: "fixed",
            left: pos.x,
            top: pos.y,
            transform: "translateX(-50%)",
            background: "#000",
            color: TEXT_LIGHT,
            padding: "4px 6px",
            fontFamily: "system-ui, sans-serif",
            fontSize: 9,
            border: `1px solid ${BORDER}`,
            zIndex: 1000,
            whiteSpace: "nowrap",
            pointerEvents: "none",
          }}
        >
          {tip}
        </span>
      )}
    </span>
  );
}

// ── Sec — section wrapper (label + content) ─────────────────────────────────

export function Sec({ label, children, action, foldable, defaultOpen = true, accentColor }) {
  const [open, setOpen] = useState(defaultOpen);
  const isOpen = foldable ? open : true;
  const headerStyle = {
    display: "flex",
    justifyContent: "space-between",
    alignItems: "center",
    padding: "8px 11px",
    fontFamily: "system-ui, sans-serif",
    fontSize: 9,
    fontWeight: 600,
    letterSpacing: 1.5,
    color: TEXT_MUTED,
    cursor: foldable ? "pointer" : "default",
    borderLeft: accentColor ? `2px solid ${accentColor}` : "none",
  };

  return (
    <div style={{ borderBottom: `1px solid ${BORDER_SOFT}` }}>
      <div
        style={headerStyle}
        onClick={() => foldable && setOpen((v) => !v)}
      >
        <span>
          {foldable && (
            <span style={{ marginRight: 4, color: TEXT_DIM }}>
              {isOpen ? "▼" : "▶"}
            </span>
          )}
          {label}
        </span>
        {action}
      </div>
      {isOpen && <div style={{ padding: "0 11px 11px" }}>{children}</div>}
    </div>
  );
}

// ── Sld — range slider with numeric display ─────────────────────────────────

export function Sld({ value, min, max, step = 1, onChange, unit = "", label }) {
  return (
    <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
      {label && (
        <span style={{ fontFamily: "system-ui, sans-serif", color: TEXT_MUTED, minWidth: 50 }}>
          {label}
        </span>
      )}
      <input
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        onChange={(e) => onChange(parseFloat(e.target.value))}
        style={{ flex: 1 }}
      />
      <span style={{ minWidth: 32, textAlign: "right", color: TEXT_LIGHT }}>
        {value}{unit}
      </span>
    </div>
  );
}

// ── Btn — generic button ────────────────────────────────────────────────────

export function Btn({ onClick, disabled, children, primary, danger, small, style, title }) {
  const bg = primary ? THEME : "transparent";
  const color = primary ? "#000" : (danger ? "#FF5C5C" : TEXT_LIGHT);
  const borderColor = primary ? THEME : (danger ? "#FF5C5C" : BORDER_SOFT);
  return (
    <button
      onClick={onClick}
      disabled={disabled}
      title={title}
      style={{
        background: bg,
        color,
        border: `1px solid ${borderColor}`,
        padding: small ? "2px 6px" : "4px 10px",
        fontWeight: primary ? 600 : 400,
        fontFamily: "system-ui, sans-serif",
        ...style,
      }}
    >
      {children}
    </button>
  );
}

// ── MBtn — mode toggle button ───────────────────────────────────────────────

export function MBtn({ active, activeColor = THEME, onClick, children, style }) {
  return (
    <button
      onClick={onClick}
      style={{
        background: active ? activeColor : "transparent",
        color: active ? "#000" : TEXT_LIGHT,
        border: `1px solid ${active ? activeColor : BORDER_SOFT}`,
        padding: "4px 10px",
        fontFamily: "system-ui, sans-serif",
        fontWeight: active ? 600 : 400,
        ...style,
      }}
    >
      {children}
    </button>
  );
}

// ── IconBtn — small square icon button ─────────────────────────────────────

export function IconBtn({ onClick, children, title, danger, style }) {
  return (
    <button
      onClick={onClick}
      title={title}
      style={{
        width: 18,
        height: 18,
        padding: 0,
        display: "inline-flex",
        alignItems: "center",
        justifyContent: "center",
        fontSize: 10,
        color: danger ? "#FF5C5C" : TEXT_MUTED,
        border: `1px solid ${BORDER_SOFT}`,
        background: "transparent",
        ...style,
      }}
    >
      {children}
    </button>
  );
}

// ── Checkbox toggle ─────────────────────────────────────────────────────────

export function Toggle({ checked, onChange, label }) {
  return (
    <label
      style={{
        display: "flex",
        alignItems: "center",
        gap: 6,
        cursor: "pointer",
        fontFamily: "system-ui, sans-serif",
        color: TEXT_LIGHT,
      }}
    >
      <span
        style={{
          display: "inline-block",
          width: 12,
          height: 12,
          border: `1px solid ${BORDER_SOFT}`,
          background: checked ? THEME : "transparent",
          color: "#000",
          textAlign: "center",
          lineHeight: "10px",
          fontSize: 9,
        }}
      >
        {checked ? "✓" : ""}
      </span>
      <input
        type="checkbox"
        checked={checked}
        onChange={(e) => onChange(e.target.checked)}
        style={{ display: "none" }}
      />
      <span>{label}</span>
    </label>
  );
}

// ── Modal (confirm dialog) ─────────────────────────────────────────────────

export function Modal({ open, onClose, title, children, onConfirm, confirmLabel = "Confirm" }) {
  useEffect(() => {
    if (!open) return;
    function key(e) {
      if (e.key === "Escape") onClose();
      else if (e.key === "Enter" && onConfirm) onConfirm();
    }
    window.addEventListener("keydown", key);
    return () => window.removeEventListener("keydown", key);
  }, [open, onClose, onConfirm]);

  if (!open) return null;
  return (
    <div
      style={{
        position: "fixed", inset: 0, background: "rgba(0,0,0,0.65)",
        display: "flex", alignItems: "center", justifyContent: "center", zIndex: 2000,
      }}
      onClick={onClose}
    >
      <div
        style={{
          minWidth: 320,
          maxWidth: 420,
          background: BG_PANEL,
          border: `1px solid ${THEME}`,
          padding: "16px 18px",
          fontFamily: "system-ui, sans-serif",
        }}
        onClick={(e) => e.stopPropagation()}
      >
        {title && (
          <div style={{ fontWeight: 600, marginBottom: 10, color: TEXT_LIGHT, fontSize: 13 }}>
            {title}
          </div>
        )}
        <div style={{ marginBottom: 14, color: TEXT_LIGHT }}>{children}</div>
        <div style={{ display: "flex", justifyContent: "flex-end", gap: 6 }}>
          <Btn onClick={onClose}>Cancel</Btn>
          {onConfirm && <Btn primary onClick={onConfirm}>{confirmLabel}</Btn>}
        </div>
      </div>
    </div>
  );
}
