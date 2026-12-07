import React from 'react';
import { Cpu, Gauge, Layers, TrendingUp } from 'lucide-react';

function fmtCompact(n) {
  if (n == null) return '—';
  if (n >= 1_000_000) return `${(n / 1_000_000).toFixed(2)}M`;
  if (n >= 1_000) return `${(n / 1_000).toFixed(1)}K`;
  return String(n);
}

export default function KpiSummaryStrip({ dashboard }) {
  const evals = dashboard?.evaluations || {};
  const comps = dashboard?.complexities || {};

  const tEval = evals.teacher;
  const kdEval = evals.student_kd;
  const baseEval = evals.student_baseline;

  const tComp = comps.teacher;
  const kdComp = comps.student_kd;

  const kdGain =
    kdEval && baseEval ? (kdEval.test_accuracy - baseEval.test_accuracy).toFixed(2) : null;
  const paramRatio =
    tComp && kdComp ? (tComp.total_params / Math.max(kdComp.total_params, 1)).toFixed(1) : null;
  const flopsRatio =
    tComp && kdComp ? (tComp.flops / Math.max(kdComp.flops, 1)).toFixed(1) : null;
  const speedup =
    tComp && kdComp
      ? (tComp.single_inference_ms / Math.max(kdComp.single_inference_ms, 1e-4)).toFixed(1)
      : null;

  return (
    <section className="kpi-grid">
      <div className="card kpi-card">
        <div className="kpi-header">
          <span>Distilled Student Accuracy</span>
          <TrendingUp size={15} color="#10b981" />
        </div>
        <div className="kpi-value-row">
          <span className="kpi-value mono" style={{ color: '#34d399' }}>
            {kdEval ? `${kdEval.test_accuracy.toFixed(2)}%` : '—'}
          </span>
          {kdGain !== null && (
            <span className="kpi-badge kd mono">
              {Number(kdGain) >= 0 ? `+${kdGain}%` : `${kdGain}%`} vs Baseline
            </span>
          )}
        </div>
        <div className="kpi-sub">
          Teacher: <span className="mono">{tEval ? `${tEval.test_accuracy.toFixed(2)}%` : '—'}</span> ·
          Baseline: <span className="mono">{baseEval ? `${baseEval.test_accuracy.toFixed(2)}%` : '—'}</span>
        </div>
      </div>

      <div className="card kpi-card">
        <div className="kpi-header">
          <span>Parameter Compression</span>
          <Layers size={15} color="#818cf8" />
        </div>
        <div className="kpi-value-row">
          <span className="kpi-value mono">{paramRatio ? `${paramRatio}×` : '—'}</span>
          <span className="kpi-badge teacher mono">
            {tComp && kdComp ? `${fmtCompact(tComp.total_params)} → ${fmtCompact(kdComp.total_params)}` : '—'}
          </span>
        </div>
        <div className="kpi-sub">
          Model weights: <span className="mono">{tComp ? `${(tComp.size_kb / 1024).toFixed(2)} MB` : '—'}</span> →{' '}
          <span className="mono">{kdComp ? `${kdComp.size_kb.toFixed(1)} KB` : '—'}</span>
        </div>
      </div>

      <div className="card kpi-card">
        <div className="kpi-header">
          <span>Compute Reduction (FLOPs)</span>
          <Cpu size={15} color="#38bdf8" />
        </div>
        <div className="kpi-value-row">
          <span className="kpi-value mono">{flopsRatio ? `${flopsRatio}×` : '—'}</span>
          <span className="kpi-badge baseline mono">
            {kdComp ? `${fmtCompact(kdComp.flops)} FLOPs` : '—'}
          </span>
        </div>
        <div className="kpi-sub">
          Teacher: <span className="mono">{tComp ? `${fmtCompact(tComp.flops)} FLOPs` : '—'}</span> per 28×28 image
        </div>
      </div>

      <div className="card kpi-card">
        <div className="kpi-header">
          <span>Inference Speedup (CPU)</span>
          <Gauge size={15} color="#f59e0b" />
        </div>
        <div className="kpi-value-row">
          <span className="kpi-value mono">{speedup ? `${speedup}×` : '—'}</span>
          <span className="kpi-badge kd mono">
            {kdComp ? `${kdComp.single_inference_ms.toFixed(3)} ms` : '—'}
          </span>
        </div>
        <div className="kpi-sub">
          Teacher: <span className="mono">{tComp ? `${tComp.single_inference_ms.toFixed(3)} ms` : '—'}</span> ·{' '}
          Batch throughput: <span className="mono">{kdComp ? `${Math.round(kdComp.batch_throughput_ips).toLocaleString()} img/s` : '—'}</span>
        </div>
      </div>
    </section>
  );
}
