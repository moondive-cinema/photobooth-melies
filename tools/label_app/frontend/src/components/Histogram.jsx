import { useMemo } from "react";
import {
  ANCHOR_COLORS, BG_SECTION, ERROR, TEXT_DIM, TEXT_LIGHT, TEXT_MUTED,
} from "../utils/constants.js";

/**
 * Histogram — 256-bin L channel SVG bar chart.
 *
 * Markers:
 *   - hover bin (▼)
 *   - anchor averages (●)
 *   - clip area (L > 0.99) red highlight
 */
export default function Histogram({ data, hoverL, anchorAverages, height = 80 }) {
  const width = 260;
  const padTop = 10;
  const padBottom = 14;
  const chartH = height - padTop - padBottom;

  const bars = useMemo(() => {
    if (!data || !data.counts) return null;
    const counts = data.counts;
    const max = Math.max(...counts);
    if (!max) return null;
    const w = width / counts.length;
    return counts.map((c, i) => ({
      x: i * w,
      h: (c / max) * chartH,
      i,
    }));
  }, [data, chartH]);

  if (!data || !bars) {
    return (
      <div style={{
        height,
        background: BG_SECTION,
        display: "flex", alignItems: "center", justifyContent: "center",
        color: TEXT_DIM, fontSize: 10,
      }}>
        (loading)
      </div>
    );
  }

  const binWidth = width / data.counts.length;
  const lToX = (l) => l * width;

  return (
    <svg width={width} height={height} style={{ display: "block", background: BG_SECTION }}>
      {/* Bars */}
      {bars.map((b) => {
        const lAt = b.i / 256;
        const isClipped = lAt > 0.99;
        return (
          <rect
            key={b.i}
            x={b.x}
            y={padTop + (chartH - b.h)}
            width={binWidth + 0.5}
            height={b.h}
            fill={isClipped ? ERROR : "#444"}
            opacity={isClipped ? 0.85 : 0.85}
          />
        );
      })}

      {/* Clip area (L > 0.99) highlight */}
      <rect
        x={lToX(0.99)}
        y={padTop}
        width={width - lToX(0.99)}
        height={chartH}
        fill={ERROR}
        opacity={0.15}
      />

      {/* Anchor average markers */}
      {anchorAverages && Object.entries(anchorAverages).map(([anchor, val]) => {
        if (val == null) return null;
        const x = lToX(val);
        return (
          <g key={anchor}>
            <line
              x1={x} x2={x}
              y1={padTop} y2={padTop + chartH}
              stroke={ANCHOR_COLORS[anchor]}
              strokeWidth={1.2}
              strokeDasharray="2,2"
              opacity={0.85}
            />
            <circle
              cx={x}
              cy={padTop + chartH + 4}
              r={3}
              fill={ANCHOR_COLORS[anchor]}
            />
          </g>
        );
      })}

      {/* Hover marker (▼) */}
      {hoverL != null && (
        <g>
          <line
            x1={lToX(hoverL)} x2={lToX(hoverL)}
            y1={padTop} y2={padTop + chartH}
            stroke={TEXT_LIGHT}
            strokeWidth={1}
            opacity={0.9}
          />
          <polygon
            points={`${lToX(hoverL) - 4},${padTop - 2} ${lToX(hoverL) + 4},${padTop - 2} ${lToX(hoverL)},${padTop + 4}`}
            fill={TEXT_LIGHT}
          />
        </g>
      )}

      {/* X-axis ticks */}
      {[0, 0.25, 0.5, 0.75, 1.0].map((l) => (
        <text
          key={l}
          x={lToX(l)}
          y={height - 2}
          fill={TEXT_MUTED}
          fontSize={8}
          textAnchor={l === 0 ? "start" : l === 1 ? "end" : "middle"}
          fontFamily="ui-monospace, Menlo, monospace"
        >
          {l.toFixed(2)}
        </text>
      ))}
    </svg>
  );
}
