import { Btn, MBtn, Sld, Sec, IconBtn, Toggle } from "./ui.jsx";
import {
  ANCHOR_COLORS, BG_HOVER, BG_PANEL, BG_SECTION, BORDER, BORDER_SOFT,
  ERROR, SUCCESS, TEXT_LIGHT, TEXT_MUTED, WARNING,
  PATCH_RADIUS_MIN, PATCH_RADIUS_MAX,
} from "../utils/constants.js";
import {
  validateAnchor, aggregateValidationKind,
} from "../utils/validation.js";

const ANCHOR_LABEL = {
  white: "WHITE ANCHOR",
  black: "BLACK ANCHOR",
  mid_gray: "MID-GRAY",
};

const ANCHOR_OPEN_DEFAULT = {
  white: true,
  black: true,
  mid_gray: false,
};

export default function LeftPanel({
  activeAnchor, setActiveAnchor,
  patchMode, setPatchMode,
  patchRadius, setPatchRadius,
  patches,
  measurements, aggregates,
  selectedPatch, onSelectPatch, onRemovePatch, onClearAnchor,
  showPatches, setShowPatches,
}) {
  return (
    <div style={{
      width: 224,
      background: BG_PANEL,
      borderRight: `1px solid ${BORDER}`,
      display: "flex",
      flexDirection: "column",
      overflow: "auto",
    }}>
      <Sec label="MODE">
        <div style={{ display: "flex", gap: 4, marginBottom: 8 }}>
          <MBtn
            active={patchMode === "circle"}
            onClick={() => setPatchMode("circle")}
            style={{ flex: 1 }}
          >
            ○ Circle
          </MBtn>
          <MBtn
            active={patchMode === "box"}
            onClick={() => setPatchMode("box")}
            style={{ flex: 1 }}
          >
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
      </Sec>

      <Sec label="OVERLAY">
        <Toggle
          checked={showPatches}
          onChange={setShowPatches}
          label="Show patches (H)"
        />
      </Sec>

      {["white", "black", "mid_gray"].map((anchor) => (
        <AnchorSection
          key={anchor}
          anchor={anchor}
          isActive={activeAnchor === anchor}
          onActivate={() => setActiveAnchor(anchor)}
          patches={patches[anchor] || []}
          measurements={measurements[anchor] || []}
          aggregate={aggregates[anchor] || null}
          selectedPatch={selectedPatch}
          onSelectPatch={onSelectPatch}
          onRemovePatch={(i) => onRemovePatch(anchor, i)}
          onClear={() => onClearAnchor(anchor)}
        />
      ))}
    </div>
  );
}

function AnchorSection({
  anchor, isActive, onActivate,
  patches, measurements, aggregate,
  selectedPatch, onSelectPatch, onRemovePatch,
  onClear,
}) {
  const color = ANCHOR_COLORS[anchor];
  const validation = validateAnchor(anchor, aggregate, measurements);
  const overall = aggregateValidationKind(validation);
  const indicatorColor = patches.length === 0 ? TEXT_MUTED
    : overall === "fail" ? ERROR
    : overall === "warn" ? WARNING
    : SUCCESS;

  const action = (
    <span style={{
      display: "inline-flex", alignItems: "center", gap: 4,
      fontFamily: "ui-monospace, Menlo, monospace", fontSize: 10,
    }}>
      <span style={{ color: indicatorColor }}>●</span>
      <span style={{ color: TEXT_MUTED }}>{patches.length}</span>
    </span>
  );

  return (
    <Sec
      label={ANCHOR_LABEL[anchor]}
      foldable
      defaultOpen={ANCHOR_OPEN_DEFAULT[anchor]}
      accentColor={isActive ? color : null}
      action={action}
    >
      <div style={{ marginBottom: 8 }}>
        <MBtn
          active={isActive}
          activeColor={color}
          onClick={onActivate}
          style={{ width: "100%", padding: "4px 6px", fontSize: 10 }}
        >
          {isActive ? "● Active" : "Activate"}
        </MBtn>
      </div>

      {patches.length === 0 ? (
        <div style={{ color: TEXT_MUTED, fontSize: 10 }}>
          (No patches — click on canvas to add)
        </div>
      ) : (
        <>
          <div style={{
            maxHeight: 132,
            overflow: "auto",
            border: `1px solid ${BORDER_SOFT}`,
            background: BG_SECTION,
            marginBottom: 8,
          }}>
            {patches.map((p, i) => (
              <PatchRow
                key={i}
                index={i}
                patch={p}
                measurement={measurements[i]}
                color={color}
                isSelected={isActive && selectedPatch?.anchor === anchor && selectedPatch?.index === i}
                onClick={() => onSelectPatch(anchor, i)}
                onRemove={() => onRemovePatch(i)}
              />
            ))}
          </div>
          <Btn small onClick={onClear} danger>
            Clear {anchor.replace("_", "-")}
          </Btn>
        </>
      )}

      {aggregate && patches.length > 0 && (
        <AggregateDisplay aggregate={aggregate} validation={validation} />
      )}
    </Sec>
  );
}

function PatchRow({ index, patch, measurement, color, isSelected, onClick, onRemove }) {
  return (
    <div
      onClick={onClick}
      style={{
        display: "flex",
        alignItems: "center",
        padding: "3px 4px 3px 0",
        borderLeft: `2px solid ${isSelected ? color : "transparent"}`,
        background: isSelected ? BG_HOVER : "transparent",
        cursor: "pointer",
        fontSize: 10,
      }}
      onMouseEnter={(e) => {
        if (!isSelected) e.currentTarget.style.background = BG_HOVER;
      }}
      onMouseLeave={(e) => {
        if (!isSelected) e.currentTarget.style.background = "transparent";
      }}
    >
      <span style={{ color, paddingLeft: 6, minWidth: 22 }}>#{index + 1}</span>
      <span style={{ color: TEXT_LIGHT, flex: 1 }}>
        {measurement ? `L=${measurement.L.toFixed(3)}` : "…"}
      </span>
      <IconBtn
        onClick={(e) => { e.stopPropagation(); onRemove(); }}
        title="Remove patch"
        danger
        style={{ marginRight: 4 }}
      >
        ✕
      </IconBtn>
    </div>
  );
}

function AggregateDisplay({ aggregate, validation }) {
  return (
    <div style={{
      marginTop: 10,
      padding: "8px 8px",
      background: BG_SECTION,
      border: `1px solid ${BORDER_SOFT}`,
      fontSize: 10,
      fontFamily: "ui-monospace, Menlo, monospace",
    }}>
      <div style={{
        color: TEXT_MUTED, fontSize: 9, letterSpacing: 1.5, marginBottom: 4,
        fontFamily: "system-ui, sans-serif", fontWeight: 600,
      }}>
        AGGREGATE
      </div>
      <Row label="L" value={aggregate.L.toFixed(3)} kind={kindFor(validation, "L")} message={messageFor(validation, "L")} />
      <Row label="C" value={aggregate.C.toFixed(3)} kind={kindFor(validation, "C_max")} message={messageFor(validation, "C_max")} />
      <Row label="a, b" value={`${aggregate.a >= 0 ? "+" : ""}${aggregate.a.toFixed(3)}, ${aggregate.b >= 0 ? "+" : ""}${aggregate.b.toFixed(3)}`} />
      <Row label="L_std" value={aggregate.L_std_across_patches.toFixed(3)} kind={kindFor(validation, "L_std")} message={messageFor(validation, "L_std")} />
      {validation.find((v) => v.label === "noise") && (
        <Row
          label="noise"
          value={validation.find((v) => v.label === "noise").value}
          kind="warn"
          message={validation.find((v) => v.label === "noise").message}
        />
      )}
    </div>
  );
}

function kindFor(validation, label) {
  return validation.find((v) => v.label === label)?.kind;
}
function messageFor(validation, label) {
  return validation.find((v) => v.label === label)?.message;
}

function Row({ label, value, kind, message }) {
  const icon = kind === "ok" ? "✓" : kind === "warn" ? "⚠" : kind === "fail" ? "✗" : "";
  const color = kind === "ok" ? SUCCESS : kind === "warn" ? WARNING : kind === "fail" ? ERROR : TEXT_MUTED;
  return (
    <div
      title={message}
      style={{
        display: "flex",
        alignItems: "center",
        gap: 6,
        padding: "1px 0",
      }}
    >
      <span style={{ color: TEXT_MUTED, minWidth: 36 }}>{label}:</span>
      <span style={{ color: TEXT_LIGHT, flex: 1 }}>{value}</span>
      {icon && <span style={{ color, minWidth: 10, textAlign: "right" }}>{icon}</span>}
    </div>
  );
}
