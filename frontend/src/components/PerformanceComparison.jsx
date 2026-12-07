import React, { useEffect, useState } from 'react';
import { BarChart3, CheckCircle2, Flame, Grid } from 'lucide-react';
import { api } from '../api/client.js';

function PixelPreview({ pixels, size = 56 }) {
  if (!pixels || pixels.length !== 784) return null;
  const cells = [];
  for (let i = 0; i < 784; i++) {
    const v = Math.round(Math.min(1, Math.max(0, pixels[i])) * 255);
    if (v > 8) {
      const r = Math.floor(i / 28);
      const c = i % 28;
      cells.push(<rect key={i} x={c} y={r} width={1.05} height={1.05} fill={`rgb(${v},${v},${v})`} />);
    }
  }
  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 28 28"
      style={{ background: '#000', borderRadius: 6, border: '1px solid var(--border-strong)', flexShrink: 0 }}
    >
      {cells}
    </svg>
  );
}

function PerClassBarChart({ evals }) {
  const [hoverDigit, setHoverDigit] = useState(null);
  const tAcc = evals?.teacher?.per_class_accuracy || [];
  const kdAcc = evals?.student_kd?.per_class_accuracy || [];
  const baseAcc = evals?.student_baseline?.per_class_accuracy || [];

  const allVals = [...tAcc, ...kdAcc, ...baseAcc];
  const minY = allVals.length ? Math.max(0, Math.floor(Math.min(...allVals) - 3)) : 80;
  const maxY = 100;
  const span = Math.max(maxY - minY, 1);

  const width = 760;
  const height = 240;
  const pad = { top: 22, right: 16, bottom: 32, left: 46 };
  const plotW = width - pad.left - pad.right;
  const plotH = height - pad.top - pad.bottom;

  const yScale = (val) => pad.top + plotH - ((val - minY) / span) * plotH;
  const groupW = plotW / 10;
  const barW = Math.min(16, (groupW - 14) / 3);

  return (
    <div className="card">
      <div style={{ display: 'flex', flexWrap: 'wrap', justifyContent: 'space-between', alignItems: 'center', gap: 10, marginBottom: 8 }}>
        <div>
          <h3 className="section-title" style={{ margin: 0 }}>
            <BarChart3 size={16} color="#10b981" />
            Per-Class Digit Accuracy (Digits 0–9)
          </h3>
          <p className="section-desc" style={{ margin: '3px 0 0' }}>
            Comparison across all 10 handwritten digit classes on the 10,000-image MNIST test set.
          </p>
        </div>
        <div className="legend">
          <span className="legend-item"><span className="swatch teacher" /> Teacher</span>
          <span className="legend-item"><span className="swatch kd" /> Student (Distilled)</span>
          <span className="legend-item"><span className="swatch baseline" /> Student (Baseline)</span>
        </div>
      </div>

      <div style={{ position: 'relative' }}>
        <svg viewBox={`0 0 ${width} ${height}`} style={{ width: '100%', height: 'auto', display: 'block' }} onMouseLeave={() => setHoverDigit(null)}>
          {[0, 0.25, 0.5, 0.75, 1].map((t, i) => {
            const val = minY + t * span;
            const y = yScale(val);
            return (
              <g key={i}>
                <line x1={pad.left} y1={y} x2={width - pad.right} y2={y} stroke="rgba(148,163,184,0.12)" strokeDasharray="3 3" />
                <text x={pad.left - 8} y={y + 4} textAnchor="end" fill="#94a3b8" fontSize="10.5" className="mono">
                  {val.toFixed(0)}%
                </text>
              </g>
            );
          })}

          {Array.from({ length: 10 }, (_, d) => {
            const gx = pad.left + d * groupW + (groupW - barW * 3 - 4) / 2;
            const bars = [
              { val: tAcc[d] ?? 0, color: '#818cf8' },
              { val: kdAcc[d] ?? 0, color: '#10b981' },
              { val: baseAcc[d] ?? 0, color: '#f59e0b' },
            ];
            return (
              <g key={d} onMouseEnter={() => setHoverDigit(d)}>
                {hoverDigit === d && (
                  <rect
                    x={pad.left + d * groupW + 2}
                    y={pad.top}
                    width={groupW - 4}
                    height={plotH}
                    fill="rgba(255,255,255,0.03)"
                    rx={4}
                  />
                )}
                {bars.map((b, bi) => {
                  const y = yScale(b.val);
                  const h = Math.max(2, pad.top + plotH - y);
                  return (
                    <rect
                      key={bi}
                      x={gx + bi * (barW + 2)}
                      y={y}
                      width={barW}
                      height={h}
                      rx={3}
                      fill={b.color}
                    />
                  );
                })}
                <text
                  x={pad.left + d * groupW + groupW / 2}
                  y={height - 10}
                  textAnchor="middle"
                  fill="#cbd5e1"
                  fontSize="11.5"
                  fontWeight="600"
                  className="mono"
                >
                  {d}
                </text>
              </g>
            );
          })}
        </svg>

        {hoverDigit !== null && (
          <div
            style={{
              position: 'absolute',
              top: 8,
              right: 12,
              background: 'rgba(9,13,22,0.94)',
              border: '1px solid var(--border-strong)',
              borderRadius: 8,
              padding: '8px 10px',
              fontSize: '0.75rem',
              pointerEvents: 'none',
            }}
          >
            <div className="mono" style={{ fontWeight: 700, marginBottom: 4 }}>Digit &ldquo;{hoverDigit}&rdquo;</div>
            <div style={{ color: '#a5b4fc' }}>Teacher: <span className="mono">{tAcc[hoverDigit]?.toFixed(2)}%</span></div>
            <div style={{ color: '#34d399' }}>Student KD: <span className="mono">{kdAcc[hoverDigit]?.toFixed(2)}%</span></div>
            <div style={{ color: '#fbbf24' }}>Baseline: <span className="mono">{baseAcc[hoverDigit]?.toFixed(2)}%</span></div>
          </div>
        )}
      </div>
    </div>
  );
}

function ConfusionMatrixCard({ evals }) {
  const [role, setRole] = useState('student_kd');
  const [hoverCell, setHoverCell] = useState(null);

  const activeEval = evals?.[role];
  const cm = activeEval?.confusion_matrix || [];
  const maxOffDiag = Math.max(
    1,
    ...cm.flatMap((row, r) => row.map((v, c) => (r === c ? 0 : v)))
  );

  const cellStyle = (r, c, val) => {
    if (r === c) {
      const alpha = Math.min(0.88, 0.25 + (val / 1000) * 0.65);
      const rgb = role === 'teacher' ? '129, 140, 248' : role === 'student_kd' ? '16, 185, 129' : '245, 158, 11';
      return { background: `rgba(${rgb}, ${alpha})`, color: '#fff', fontWeight: 700 };
    }
    if (val === 0) {
      return { background: 'rgba(15, 21, 35, 0.7)', color: '#475569' };
    }
    const errAlpha = Math.min(0.85, 0.18 + (val / maxOffDiag) * 0.7);
    return { background: `rgba(244, 63, 94, ${errAlpha})`, color: '#ffe4e6', fontWeight: 600 };
  };

  return (
    <div className="card">
      <div style={{ display: 'flex', flexWrap: 'wrap', justifyContent: 'space-between', alignItems: 'center', gap: 10, marginBottom: 12 }}>
        <div>
          <h3 className="section-title" style={{ margin: 0 }}>
            <Grid size={16} color="#818cf8" />
            Confusion Matrix (True Row × Predicted Col)
          </h3>
          <p className="section-desc" style={{ margin: '3px 0 0' }}>
            {hoverCell
              ? `True ${hoverCell.r} → Predicted ${hoverCell.c}: ${hoverCell.val} test images`
              : 'Hover any cell to inspect misclassifications.'}
          </p>
        </div>

        <div style={{ display: 'flex', gap: 6 }}>
          {[
            { id: 'teacher', label: 'Teacher' },
            { id: 'student_kd', label: 'Student KD' },
            { id: 'student_baseline', label: 'Baseline' },
          ].map((b) => (
            <button
              key={b.id}
              className={`btn ${role === b.id ? 'btn-secondary' : 'btn-ghost'}`}
              style={{ padding: '6px 10px', fontSize: '0.76rem' }}
              onClick={() => setRole(b.id)}
            >
              {b.label}
            </button>
          ))}
        </div>
      </div>

      {cm.length === 10 && (
        <div className="cm-grid">
          <div className="cm-axis-label" />
          {Array.from({ length: 10 }, (_, c) => (
            <div key={`h-${c}`} className="cm-axis-label mono">
              {c}
            </div>
          ))}
          {cm.map((row, r) => (
            <React.Fragment key={`r-${r}`}>
              <div className="cm-axis-label mono">{r}</div>
              {row.map((val, c) => (
                <div
                  key={`${r}-${c}`}
                  className="cm-cell"
                  style={cellStyle(r, c, val)}
                  onMouseEnter={() => setHoverCell({ r, c, val })}
                  onMouseLeave={() => setHoverCell(null)}
                >
                  {val}
                </div>
              ))}
            </React.Fragment>
          ))}
        </div>
      )}
    </div>
  );
}

export default function PerformanceComparison({ dashboard, samples }) {
  const evals = dashboard?.evaluations || {};
  const agreement = dashboard?.agreement;

  const [sampleIdx, setSampleIdx] = useState(0);
  const [temp, setTemp] = useState(Number(dashboard?.config?.temperature ?? 4.0));
  const [softData, setSoftData] = useState(null);

  useEffect(() => {
    if (!dashboard?.has_trained_models) return;
    let cancelled = false;
    api
      .predictSample(sampleIdx, temp)
      .then((res) => {
        if (!cancelled) setSoftData(res);
      })
      .catch(() => {});
    return () => {
      cancelled = true;
    };
  }, [sampleIdx, temp, dashboard?.has_trained_models, dashboard?.active_run_id]);

  if (!dashboard?.has_trained_models) {
    return (
      <div className="card" style={{ color: 'var(--text-secondary)' }}>
        Train or load models first to explore confusion matrices, per-class metrics, and soft targets.
      </div>
    );
  }

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '16px' }}>
      <PerClassBarChart evals={evals} />

      <div className="grid-2">
        <ConfusionMatrixCard evals={evals} />

        {/* Knowledge Transfer & Agreement Stats */}
        <div className="card" style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
          <div>
            <h3 className="section-title" style={{ margin: 0 }}>
              <CheckCircle2 size={16} color="#10b981" />
              Dark Knowledge Transfer &amp; Calibration
            </h3>
            <p className="section-desc" style={{ margin: '3px 0 0' }}>
              How closely the distilled student mimics Teacher predictions compared to the standalone baseline.
            </p>
          </div>

          {agreement && (
            <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 10 }}>
              <div style={{ background: 'var(--bg-muted)', padding: 12, borderRadius: 10, border: '1px solid var(--kd-border)' }}>
                <div style={{ fontSize: '0.75rem', color: 'var(--text-secondary)' }}>Teacher ↔ Student KD Agreement</div>
                <div className="mono" style={{ fontSize: '1.45rem', fontWeight: 700, color: '#34d399', marginTop: 4 }}>
                  {agreement.teacher_vs_kd_agreement.toFixed(2)}%
                </div>
              </div>
              <div style={{ background: 'var(--bg-muted)', padding: 12, borderRadius: 10, border: '1px solid var(--baseline-border)' }}>
                <div style={{ fontSize: '0.75rem', color: 'var(--text-secondary)' }}>Teacher ↔ Baseline Agreement</div>
                <div className="mono" style={{ fontSize: '1.45rem', fontWeight: 700, color: '#fbbf24', marginTop: 4 }}>
                  {agreement.teacher_vs_baseline_agreement.toFixed(2)}%
                </div>
              </div>
              <div style={{ background: 'var(--bg-muted)', padding: 12, borderRadius: 10, border: '1px solid var(--border-subtle)' }}>
                <div style={{ fontSize: '0.75rem', color: 'var(--text-secondary)' }}>KD Rescued (KD ✓ / Base ✗)</div>
                <div className="mono" style={{ fontSize: '1.3rem', fontWeight: 700, color: '#34d399', marginTop: 4 }}>
                  +{agreement.kd_correct_baseline_wrong} imgs
                </div>
              </div>
              <div style={{ background: 'var(--bg-muted)', padding: 12, borderRadius: 10, border: '1px solid var(--border-subtle)' }}>
                <div style={{ fontSize: '0.75rem', color: 'var(--text-secondary)' }}>Baseline Only (Base ✓ / KD ✗)</div>
                <div className="mono" style={{ fontSize: '1.3rem', fontWeight: 700, color: '#fbbf24', marginTop: 4 }}>
                  {agreement.baseline_correct_kd_wrong} imgs
                </div>
              </div>
            </div>
          )}

          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Model</th>
                  <th>Test Acc</th>
                  <th>Test Loss</th>
                  <th>Avg Conf.</th>
                  <th>Avg Entropy</th>
                </tr>
              </thead>
              <tbody className="mono">
                {['teacher', 'student_kd', 'student_baseline'].map((r) => {
                  const m = evals[r];
                  if (!m) return null;
                  return (
                    <tr key={r}>
                      <td style={{ fontWeight: 600 }}>{m.label}</td>
                      <td>{m.test_accuracy.toFixed(2)}%</td>
                      <td>{m.test_loss.toFixed(4)}</td>
                      <td>{m.avg_confidence.toFixed(2)}%</td>
                      <td>{m.avg_entropy.toFixed(4)}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </div>
      </div>

      {/* Soft Targets & Temperature Explorer */}
      <div className="card">
        <div style={{ display: 'flex', flexWrap: 'wrap', justifyContent: 'space-between', alignItems: 'center', gap: 14, marginBottom: 14 }}>
          <div>
            <h3 className="section-title" style={{ margin: 0 }}>
              <Flame size={16} color="#f59e0b" />
              Interactive Soft Targets (&ldquo;Dark Knowledge&rdquo;) Explorer
            </h3>
            <p className="section-desc" style={{ margin: '3px 0 0' }}>
              Slide Temperature <span className="mono">T</span> to observe how Teacher logits soften into rich class-similarity probabilities, and how closely Distilled Student matches Teacher vs. Baseline.
            </p>
          </div>

          <div style={{ display: 'flex', alignItems: 'center', gap: 14, minWidth: 260 }}>
            <span className="mono" style={{ fontSize: '0.84rem', fontWeight: 700 }}>
              T = {temp.toFixed(1)}
            </span>
            <input
              type="range"
              min="1"
              max="20"
              step="0.5"
              value={temp}
              onChange={(e) => setTemp(parseFloat(e.target.value))}
            />
          </div>
        </div>

        {/* Sample Picker Strip */}
        {samples?.length > 0 && (
          <div className="sample-strip" style={{ marginBottom: 16 }}>
            {samples.slice(0, 10).map((s) => (
              <button
                key={s.sample_index}
                className={`sample-thumb-btn ${sampleIdx === s.sample_index ? 'active' : ''}`}
                onClick={() => setSampleIdx(s.sample_index)}
              >
                <PixelPreview pixels={s.pixels} size={36} />
                <span className="mono">#{s.label}</span>
              </button>
            ))}
          </div>
        )}

        {softData && (
          <div style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
            <div style={{ display: 'flex', flexWrap: 'wrap', alignItems: 'center', gap: 16, padding: '10px 12px', background: 'var(--bg-muted)', borderRadius: 10 }}>
              <PixelPreview pixels={softData.image_pixels} size={64} />
              <div style={{ fontSize: '0.82rem', lineHeight: 1.6 }}>
                <div>
                  Test Sample <span className="mono">#{softData.sample_index}</span> · True Label:{' '}
                  <strong className="mono" style={{ color: '#38bdf8' }}>{softData.true_label}</strong>
                </div>
                <div>
                  KL(Teacher ‖ Distilled Student) at T={temp.toFixed(1)}:{' '}
                  <strong className="mono" style={{ color: '#34d399' }}>
                    {softData.kl_divergence_kd_vs_teacher.toFixed(5)}
                  </strong>
                </div>
                <div>
                  KL(Teacher ‖ Baseline Student) at T={temp.toFixed(1)}:{' '}
                  <strong className="mono" style={{ color: '#fbbf24' }}>
                    {softData.kl_divergence_baseline_vs_teacher.toFixed(5)}
                  </strong>
                </div>
              </div>
            </div>

            <div className="grid-3">
              {[
                { role: 'teacher', color: '#818cf8' },
                { role: 'student_kd', color: '#10b981' },
                { role: 'student_baseline', color: '#f59e0b' },
              ].map(({ role, color }) => {
                const pred = softData.predictions[role];
                if (!pred) return null;
                return (
                  <div key={role} style={{ background: 'var(--bg-muted)', border: '1px solid var(--border-subtle)', borderRadius: 10, padding: 12 }}>
                    <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 10 }}>
                      <span style={{ fontWeight: 700, fontSize: '0.84rem', color }}>{pred.label}</span>
                      <span className="mono" style={{ fontSize: '0.76rem' }}>
                        Pred: <strong>{pred.predicted_class}</strong> ({pred.confidence.toFixed(1)}%)
                      </span>
                    </div>
                    {pred.soft_probabilities.map((p, digit) => (
                      <div key={digit} className="prob-row mono">
                        <span style={{ color: digit === softData.true_label ? '#38bdf8' : 'var(--text-secondary)' }}>{digit}</span>
                        <div className="prob-track">
                          <div className="prob-fill" style={{ width: `${Math.max(1, p * 100)}%`, background: color }} />
                        </div>
                        <span style={{ textAlign: 'right', color: 'var(--text-secondary)' }}>
                          {(p * 100).toFixed(1)}%
                        </span>
                      </div>
                    ))}
                  </div>
                );
              })}
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
