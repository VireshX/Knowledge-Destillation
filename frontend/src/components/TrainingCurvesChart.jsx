import React, { useState } from 'react';
import { Activity, History, ScatterChart } from 'lucide-react';

const SERIES_META = {
  teacher: { label: 'Teacher CNN', color: '#818cf8' },
  student_kd: { label: 'Student (Distilled)', color: '#10b981' },
  student_baseline: { label: 'Student (Baseline)', color: '#f59e0b' },
};

function LineChartSVG({ histories, mode = 'val_acc', title, yLabel }) {
  const [hoverEpoch, setHoverEpoch] = useState(null);

  const width = 560;
  const height = 250;
  const pad = { top: 20, right: 20, bottom: 34, left: 50 };
  const plotW = width - pad.left - pad.right;
  const plotH = height - pad.top - pad.bottom;

  const keys = Object.keys(SERIES_META).filter((k) => (histories?.[k] || []).length > 0);
  const maxEpochs = Math.max(1, ...keys.map((k) => histories[k].length));

  let allVals = [];
  keys.forEach((k) => {
    histories[k].forEach((pt) => {
      const val = pt[mode];
      if (typeof val === 'number' && !Number.isNaN(val)) allVals.push(val);
    });
  });
  if (mode === 'train_loss') {
    (histories?.student_kd || []).forEach((pt) => {
      if (typeof pt.kd_loss === 'number') allVals.push(pt.kd_loss);
    });
  }

  let yMin = allVals.length ? Math.min(...allVals) : 0;
  let yMax = allVals.length ? Math.max(...allVals) : 100;
  if (mode.includes('acc')) {
    yMin = Math.max(0, Math.floor(yMin - 2));
    yMax = 100;
  } else {
    yMin = 0;
    yMax = Math.max(0.2, yMax * 1.1);
  }
  const ySpan = Math.max(yMax - yMin, 1e-4);

  const xScale = (epoch) => {
    if (maxEpochs === 1) return pad.left + plotW / 2;
    return pad.left + ((epoch - 1) / (maxEpochs - 1)) * plotW;
  };
  const yScale = (val) => pad.top + plotH - ((val - yMin) / ySpan) * plotH;

  const yTicks = 5;
  const tickValues = Array.from({ length: yTicks + 1 }, (_, i) => yMin + (i / yTicks) * ySpan);

  const buildPath = (pts, field) =>
    pts
      .map((pt, idx) => {
        const val = pt[field];
        if (typeof val !== 'number') return null;
        return `${idx === 0 ? 'M' : 'L'} ${xScale(pt.epoch).toFixed(1)} ${yScale(val).toFixed(1)}`;
      })
      .filter(Boolean)
      .join(' ');

  return (
    <div className="card">
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 8 }}>
        <h3 className="section-title" style={{ margin: 0 }}>
          <Activity size={16} color="#38bdf8" />
          {title}
        </h3>
        <div className="legend">
          {keys.map((k) => (
            <span key={k} className="legend-item">
              <span className="swatch" style={{ background: SERIES_META[k].color }} />
              {SERIES_META[k].label}
            </span>
          ))}
        </div>
      </div>

      {keys.length === 0 ? (
        <div style={{ padding: '48px 16px', textAlign: 'center', color: 'var(--text-muted)', fontSize: '0.84rem' }}>
          No training curve data yet. Run an experiment to visualize epoch curves.
        </div>
      ) : (
        <div style={{ position: 'relative' }}>
          <svg
            viewBox={`0 0 ${width} ${height}`}
            style={{ width: '100%', height: 'auto', display: 'block' }}
            onMouseLeave={() => setHoverEpoch(null)}
          >
            {/* Gridlines & Y ticks */}
            {tickValues.map((tv, idx) => {
              const y = yScale(tv);
              return (
                <g key={idx}>
                  <line
                    x1={pad.left}
                    y1={y}
                    x2={width - pad.right}
                    y2={y}
                    stroke="rgba(148,163,184,0.12)"
                    strokeDasharray="3 3"
                  />
                  <text
                    x={pad.left - 8}
                    y={y + 4}
                    textAnchor="end"
                    fill="#94a3b8"
                    fontSize="10.5"
                    fontFamily="JetBrains Mono, monospace"
                  >
                    {mode.includes('acc') ? `${tv.toFixed(0)}%` : tv.toFixed(2)}
                  </text>
                </g>
              );
            })}

            {/* X axis ticks */}
            {Array.from({ length: maxEpochs }, (_, i) => i + 1).map((ep) => (
              <text
                key={ep}
                x={xScale(ep)}
                y={height - 10}
                textAnchor="middle"
                fill="#94a3b8"
                fontSize="10.5"
                fontFamily="JetBrains Mono, monospace"
              >
                E{ep}
              </text>
            ))}

            <text x={14} y={pad.top + plotH / 2} fill="#64748b" fontSize="10" transform={`rotate(-90 14 ${pad.top + plotH / 2})`} textAnchor="middle">
              {yLabel}
            </text>

            {/* Lines */}
            {keys.map((k) => {
              const pts = histories[k];
              return (
                <g key={k}>
                  <path
                    d={buildPath(pts, mode)}
                    fill="none"
                    stroke={SERIES_META[k].color}
                    strokeWidth="2.5"
                    strokeLinecap="round"
                    strokeLinejoin="round"
                  />
                  {pts.map((pt) => (
                    <circle
                      key={`${k}-${pt.epoch}`}
                      cx={xScale(pt.epoch)}
                      cy={yScale(pt[mode])}
                      r={hoverEpoch === pt.epoch ? 5 : 3.2}
                      fill={SERIES_META[k].color}
                      stroke="#090d16"
                      strokeWidth="1.5"
                    />
                  ))}
                </g>
              );
            })}

            {/* KD Soft loss dashed curve when showing loss */}
            {mode === 'train_loss' && (histories?.student_kd || []).some((p) => p.kd_loss != null) && (
              <path
                d={buildPath(histories.student_kd, 'kd_loss')}
                fill="none"
                stroke="#38bdf8"
                strokeWidth="1.7"
                strokeDasharray="4 4"
              />
            )}

            {/* Hover Crosshair & invisible columns */}
            {hoverEpoch != null && (
              <line
                x1={xScale(hoverEpoch)}
                y1={pad.top}
                x2={xScale(hoverEpoch)}
                y2={height - pad.bottom}
                stroke="rgba(241,245,249,0.28)"
                strokeWidth="1"
              />
            )}

            {Array.from({ length: maxEpochs }, (_, i) => i + 1).map((ep) => {
              const colW = plotW / Math.max(maxEpochs, 1);
              return (
                <rect
                  key={`hit-${ep}`}
                  x={xScale(ep) - colW / 2}
                  y={pad.top}
                  width={colW}
                  height={plotH}
                  fill="transparent"
                  onMouseEnter={() => setHoverEpoch(ep)}
                />
              );
            })}
          </svg>

          {hoverEpoch != null && (
            <div
              style={{
                position: 'absolute',
                top: 8,
                right: 12,
                background: 'rgba(9,13,22,0.92)',
                border: '1px solid var(--border-strong)',
                borderRadius: 8,
                padding: '8px 10px',
                fontSize: '0.75rem',
                pointerEvents: 'none',
              }}
            >
              <div className="mono" style={{ fontWeight: 700, marginBottom: 4 }}>
                Epoch {hoverEpoch}
              </div>
              {keys.map((k) => {
                const pt = histories[k].find((p) => p.epoch === hoverEpoch);
                if (!pt) return null;
                return (
                  <div key={k} style={{ display: 'flex', justifyContent: 'space-between', gap: 12, color: SERIES_META[k].color }}>
                    <span>{SERIES_META[k].label}:</span>
                    <span className="mono">
                      {mode.includes('acc') ? `${pt[mode].toFixed(2)}%` : pt[mode].toFixed(4)}
                    </span>
                  </div>
                );
              })}
            </div>
          )}
        </div>
      )}
    </div>
  );
}

function ParetoScatterPlot({ complexities, evaluations }) {
  const roles = ['teacher', 'student_kd', 'student_baseline'].filter(
    (r) => complexities?.[r] && evaluations?.[r]
  );

  const width = 560;
  const height = 220;
  const pad = { top: 20, right: 32, bottom: 38, left: 54 };
  const plotW = width - pad.left - pad.right;
  const plotH = height - pad.top - pad.bottom;

  if (roles.length === 0) return null;

  const paramsLog = roles.map((r) => Math.log10(Math.max(complexities[r].total_params, 1)));
  const minX = Math.floor(Math.min(...paramsLog) - 0.3);
  const maxX = Math.ceil(Math.max(...paramsLog) + 0.3);
  const accs = roles.map((r) => evaluations[r].test_accuracy);
  const minY = Math.max(0, Math.floor(Math.min(...accs) - 2));
  const maxY = 100;

  const xScale = (p) => pad.left + ((Math.log10(Math.max(p, 1)) - minX) / Math.max(maxX - minX, 1)) * plotW;
  const yScale = (a) => pad.top + plotH - ((a - minY) / Math.max(maxY - minY, 1)) * plotH;

  return (
    <div className="card">
      <h3 className="section-title">
        <ScatterChart size={16} color="#10b981" />
        Accuracy vs. Parameter Complexity (Pareto Trade-off)
      </h3>
      <p className="section-desc">
        Top-left is ideal (high accuracy, minimal parameters). Knowledge Distillation shifts the Student upward without adding any weights.
      </p>
      <svg viewBox={`0 0 ${width} ${height}`} style={{ width: '100%', height: 'auto', display: 'block' }}>
        {[0, 0.25, 0.5, 0.75, 1].map((t, i) => {
          const val = minY + t * (maxY - minY);
          const y = yScale(val);
          return (
            <g key={i}>
              <line x1={pad.left} y1={y} x2={width - pad.right} y2={y} stroke="rgba(148,163,184,0.12)" strokeDasharray="3 3" />
              <text x={pad.left - 8} y={y + 4} textAnchor="end" fill="#94a3b8" fontSize="10.5" className="mono">
                {val.toFixed(1)}%
              </text>
            </g>
          );
        })}

        {Array.from({ length: maxX - minX + 1 }, (_, i) => minX + i).map((exp) => {
          const x = xScale(10 ** exp);
          const lbl = exp >= 6 ? `${10 ** (exp - 6)}M` : `${10 ** (exp - 3)}K`;
          return (
            <text key={exp} x={x} y={height - 10} textAnchor="middle" fill="#94a3b8" fontSize="10.5" className="mono">
              {lbl}
            </text>
          );
        })}

        {/* Vertical arrow from Baseline to KD */}
        {complexities.student_baseline && complexities.student_kd && evaluations.student_baseline && evaluations.student_kd && (
          <line
            x1={xScale(complexities.student_baseline.total_params)}
            y1={yScale(evaluations.student_baseline.test_accuracy)}
            x2={xScale(complexities.student_kd.total_params)}
            y2={yScale(evaluations.student_kd.test_accuracy)}
            stroke="#10b981"
            strokeWidth="2"
            strokeDasharray="4 3"
          />
        )}

        {roles.map((r) => {
          const cx = xScale(complexities[r].total_params);
          const cy = yScale(evaluations[r].test_accuracy);
          const color = SERIES_META[r].color;
          const offsetY = r === 'student_baseline' ? 16 : -12;
          return (
            <g key={r}>
              <circle cx={cx} cy={cy} r={14} fill={color} fillOpacity={0.18} />
              <circle cx={cx} cy={cy} r={6.5} fill={color} stroke="#090d16" strokeWidth="2" />
              <text
                x={cx}
                y={cy + offsetY}
                textAnchor={r === 'teacher' ? 'end' : 'start'}
                fill="#f1f5f9"
                fontSize="11"
                fontWeight="600"
              >
                {SERIES_META[r].label} ({evaluations[r].test_accuracy.toFixed(2)}%)
              </text>
            </g>
          );
        })}
      </svg>
    </div>
  );
}

export default function TrainingCurvesChart({ dashboard, jobStatus }) {
  const [accMetric, setAccMetric] = useState('val_acc');
  const activeHistories =
    jobStatus?.status === 'running' && Object.keys(jobStatus?.histories || {}).length > 0
      ? jobStatus.histories
      : dashboard?.histories || {};

  const experiments = dashboard?.experiments || [];

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '16px' }}>
      <div style={{ display: 'flex', justifyContent: 'flex-end', gap: 8 }}>
        <button
          className={`btn ${accMetric === 'val_acc' ? 'btn-secondary' : 'btn-ghost'}`}
          onClick={() => setAccMetric('val_acc')}
        >
          Validation Accuracy
        </button>
        <button
          className={`btn ${accMetric === 'train_acc' ? 'btn-secondary' : 'btn-ghost'}`}
          onClick={() => setAccMetric('train_acc')}
        >
          Training Accuracy
        </button>
      </div>

      <div className="grid-2">
        <LineChartSVG
          histories={activeHistories}
          mode={accMetric}
          title={accMetric === 'val_acc' ? 'Test/Validation Accuracy per Epoch' : 'Training Accuracy per Epoch'}
          yLabel="Accuracy (%)"
        />
        <LineChartSVG
          histories={activeHistories}
          mode="train_loss"
          title="Training Loss & KD Loss (dashed blue)"
          yLabel="Loss"
        />
      </div>

      <ParetoScatterPlot
        complexities={dashboard?.complexities}
        evaluations={dashboard?.evaluations}
      />

      {experiments.length > 0 && (
        <div className="card">
          <h3 className="section-title">
            <History size={16} color="#a5b4fc" />
            Experiment Run History
          </h3>
          <p className="section-desc">
            Compare distillation hyperparameters across runs in this workspace.
          </p>
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Run</th>
                  <th>Variant</th>
                  <th>T</th>
                  <th>α</th>
                  <th>Teacher Acc</th>
                  <th>Student KD</th>
                  <th>Baseline</th>
                  <th>KD Gain</th>
                  <th>Compression</th>
                  <th>FLOPs Red.</th>
                  <th>Speedup</th>
                </tr>
              </thead>
              <tbody className="mono">
                {experiments.map((exp) => (
                  <tr key={exp.run_id}>
                    <td>#{exp.run_id}</td>
                    <td>{exp.student_variant}</td>
                    <td>{exp.temperature}</td>
                    <td>{exp.alpha}</td>
                    <td style={{ color: '#a5b4fc' }}>{exp.teacher_acc.toFixed(2)}%</td>
                    <td style={{ color: '#34d399', fontWeight: 700 }}>{exp.student_kd_acc.toFixed(2)}%</td>
                    <td style={{ color: '#fbbf24' }}>{exp.student_baseline_acc.toFixed(2)}%</td>
                    <td style={{ color: exp.kd_gain >= 0 ? '#34d399' : '#fb7185' }}>
                      {exp.kd_gain >= 0 ? `+${exp.kd_gain.toFixed(2)}%` : `${exp.kd_gain.toFixed(2)}%`}
                    </td>
                    <td>{exp.param_compression_ratio}×</td>
                    <td>{exp.flops_reduction_ratio}×</td>
                    <td>{exp.speedup_ratio}×</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
}
