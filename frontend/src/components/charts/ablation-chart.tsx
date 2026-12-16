import type { AblationRow } from "@/lib/model-summary";
import { tone } from "@/lib/utils";

const W = 640;
const H = 280;
const M = { top: 16, right: 96, bottom: 40, left: 44 };

const SERIES: { key: keyof AblationRow; label: string; color: string; dash?: string }[] = [
  { key: "test_macro_f1", label: "Test macro-F1", color: tone("accent") },
  { key: "val_macro_f1", label: "Validation macro-F1", color: tone("ink-muted"), dash: "5 4" },
  { key: "test_f1_n1", label: "Test F1, N1 only", color: tone("stage-n1") },
];

/** Context length vs. score. Categorical x axis (L = 1, 3, 5, 9, 15). */
export function AblationChart({ rows, selected }: { rows: AblationRow[]; selected: number }) {
  const lo = 0.3;
  const hi = 0.9;
  const pw = W - M.left - M.right;
  const ph = H - M.top - M.bottom;
  const x = (i: number) => M.left + (i / (rows.length - 1)) * pw;
  const y = (v: number) => M.top + (1 - (v - lo) / (hi - lo)) * ph;
  const selIdx = rows.findIndex((r) => r.seq_len === selected);
  return (
    <svg
      viewBox={`0 0 ${W} ${H}`}
      className="h-auto w-full"
      role="img"
      aria-labelledby="ablation-desc"
    >
      <desc id="ablation-desc">
        Line chart of macro-F1 against context length. Test macro-F1 rises from{" "}
        {rows[0].test_macro_f1.toFixed(3)} at one epoch to between 0.83 and 0.84 from three epochs
        on; N1 F1 rises from {rows[0].test_f1_n1.toFixed(2)} to between 0.50 and 0.55. The table
        lists every value.
      </desc>
      {[0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9].map((t) => (
        <g key={t}>
          <line
            x1={M.left}
            x2={M.left + pw}
            y1={y(t)}
            y2={y(t)}
            style={{ stroke: tone("line", 0.1) }}
          />
          <text
            x={M.left - 8}
            y={y(t)}
            dy="0.35em"
            textAnchor="end"
            className="num text-xs"
            style={{ fill: tone("ink-muted") }}
          >
            {t.toFixed(1)}
          </text>
        </g>
      ))}
      {selIdx >= 0 && (
        <g>
          <rect
            x={x(selIdx) - 16}
            width={32}
            y={M.top}
            height={ph}
            rx={6}
            style={{ fill: tone("accent", 0.12) }}
          />
          <text
            x={x(selIdx)}
            y={M.top + 12}
            textAnchor="middle"
            className="text-xs"
            style={{ fill: tone("ink-muted") }}
          >
            selected
          </text>
        </g>
      )}
      {rows.map((r, i) => (
        <text
          key={r.seq_len}
          x={x(i)}
          y={H - M.bottom + 20}
          textAnchor="middle"
          className="num text-xs"
          style={{ fill: tone("ink-muted") }}
        >
          L = {r.seq_len}
        </text>
      ))}
      <text
        x={M.left + pw / 2}
        y={H - 4}
        textAnchor="middle"
        className="text-xs"
        style={{ fill: tone("ink-muted") }}
      >
        Epochs of context (one epoch is 30 s)
      </text>
      {SERIES.map((s) => {
        const pts = rows.map((r, i) => [x(i), y(r[s.key] as number)] as const);
        const last = pts[pts.length - 1];
        return (
          <g key={s.key}>
            <path
              d={pts.map(([px, py], i) => `${i ? "L" : "M"}${px},${py}`).join("")}
              fill="none"
              strokeWidth={2}
              strokeDasharray={s.dash}
              style={{ stroke: s.color }}
            />
            {pts.map(([px, py], i) => (
              <circle key={i} cx={px} cy={py} r={3.5} style={{ fill: s.color }} />
            ))}
            <text
              x={last[0] + 10}
              y={last[1]}
              dy="0.35em"
              className="text-xs"
              style={{ fill: s.color }}
            >
              {s.label.replace(", N1 only", " N1").replace("Validation", "Val.")}
            </text>
          </g>
        );
      })}
    </svg>
  );
}
