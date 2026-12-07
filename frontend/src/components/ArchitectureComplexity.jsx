import React, { useState } from 'react';
import { Cpu, Layers } from 'lucide-react';

function MetricBarCard({ title, unit, items, formatter }) {
  const maxVal = Math.max(...items.map((it) => it.value), 1e-6);

  return (
    <div className="card">
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 12 }}>
        <span style={{ fontSize: '0.86rem', fontWeight: 700 }}>{title}</span>
        <span className="mono" style={{ fontSize: '0.74rem', color: 'var(--text-muted)' }}>
          {unit}
        </span>
      </div>

      {items.map((item) => {
        const pct = Math.max(2, (item.value / maxVal) * 100);
        return (
          <div key={item.label} style={{ marginBottom: 10 }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.78rem', marginBottom: 4 }}>
              <span style={{ color: 'var(--text-secondary)' }}>{item.label}</span>
              <span className="mono" style={{ fontWeight: 600, color: item.color }}>
                {formatter(item.value)}
              </span>
            </div>
            <div className="prob-track" style={{ height: 10 }}>
              <div
                className="prob-fill"
                style={{ width: `${pct}%`, background: item.color }}
              />
            </div>
          </div>
        );
      })}
    </div>
  );
}

export default function ArchitectureComplexity({ dashboard }) {
  const comps = dashboard?.complexities || {};
  const t = comps.teacher;
  const kd = comps.student_kd;
  const base = comps.student_baseline;

  const [layerRole, setLayerRole] = useState('teacher');

  if (!t || !kd) {
    return (
      <div className="card" style={{ color: 'var(--text-secondary)' }}>
        Complexity profiles unavailable.
      </div>
    );
  }

  const activeModel = comps[layerRole] || t;
  const maxLayerFlops = Math.max(...(activeModel.layers || []).map((l) => l.flops), 1);

  const modelsList = [
    { label: 'Teacher CNN', value: t, color: '#818cf8' },
    { label: 'Student (Distilled)', value: kd, color: '#10b981' },
    ...(base ? [{ label: 'Student (Baseline)', value: base, color: '#f59e0b' }] : []),
  ];

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '16px' }}>
      <div className="grid-2">
        <MetricBarCard
          title="Trainable Parameters"
          unit="count"
          items={modelsList.map((m) => ({
            label: m.label,
            value: m.value.total_params,
            color: m.color,
          }))}
          formatter={(v) => v.toLocaleString()}
        />

        <MetricBarCard
          title="Floating Point Operations (FLOPs / image)"
          unit="FLOPs"
          items={modelsList.map((m) => ({
            label: m.label,
            value: m.value.flops,
            color: m.color,
          }))}
          formatter={(v) => `${(v / 1_000_000).toFixed(2)}M`}
        />

        <MetricBarCard
          title="Serialized Memory Footprint"
          unit="KB (float32)"
          items={modelsList.map((m) => ({
            label: m.label,
            value: m.value.size_kb,
            color: m.color,
          }))}
          formatter={(v) => `${v.toFixed(1)} KB`}
        />

        <MetricBarCard
          title="Single-Image CPU Latency"
          unit="ms (lower is faster)"
          items={modelsList.map((m) => ({
            label: m.label,
            value: m.value.single_inference_ms,
            color: m.color,
          }))}
          formatter={(v) => `${v.toFixed(3)} ms`}
        />
      </div>

      {/* Architecture Overview Cards */}
      <div className="grid-2">
        <div className="card" style={{ borderColor: 'var(--teacher-border)' }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 6 }}>
            <span className="section-title" style={{ color: '#a5b4fc', margin: 0 }}>
              <Layers size={16} /> Teacher Network
            </span>
            <span className="kpi-badge teacher mono">{t.total_params.toLocaleString()} params</span>
          </div>
          <p className="section-desc mono" style={{ marginBottom: 8 }}>{t.architecture}</p>
          <div style={{ display: 'flex', gap: 16, fontSize: '0.78rem', color: 'var(--text-secondary)' }}>
            <span>Throughput: <strong className="mono">{Math.round(t.batch_throughput_ips).toLocaleString()} img/s</strong></span>
            <span>MACs: <strong className="mono">{t.macs.toLocaleString()}</strong></span>
          </div>
        </div>

        <div className="card" style={{ borderColor: 'var(--kd-border)' }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 6 }}>
            <span className="section-title" style={{ color: '#34d399', margin: 0 }}>
              <Cpu size={16} /> Student Network
            </span>
            <span className="kpi-badge kd mono">{kd.total_params.toLocaleString()} params</span>
          </div>
          <p className="section-desc mono" style={{ marginBottom: 8 }}>{kd.architecture}</p>
          <div style={{ display: 'flex', gap: 16, fontSize: '0.78rem', color: 'var(--text-secondary)' }}>
            <span>Throughput: <strong className="mono">{Math.round(kd.batch_throughput_ips).toLocaleString()} img/s</strong></span>
            <span>MACs: <strong className="mono">{kd.macs.toLocaleString()}</strong></span>
          </div>
        </div>
      </div>

      {/* Layer-by-Layer Breakdown */}
      <div className="card">
        <div style={{ display: 'flex', flexWrap: 'wrap', justifyContent: 'space-between', alignItems: 'center', gap: 12, marginBottom: 12 }}>
          <div>
            <h3 className="section-title" style={{ margin: 0 }}>Layer-by-Layer Structural Profile</h3>
            <p className="section-desc" style={{ margin: '4px 0 0' }}>
              Exact tensor output shapes, parameter counts, and compute distribution per layer.
            </p>
          </div>
          <div style={{ display: 'flex', gap: 8 }}>
            <button
              className={`btn ${layerRole === 'teacher' ? 'btn-secondary' : 'btn-ghost'}`}
              onClick={() => setLayerRole('teacher')}
            >
              Teacher Layers ({t.layers?.length || 0})
            </button>
            <button
              className={`btn ${layerRole === 'student_kd' ? 'btn-secondary' : 'btn-ghost'}`}
              onClick={() => setLayerRole('student_kd')}
            >
              Student Layers ({kd.layers?.length || 0})
            </button>
          </div>
        </div>

        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Layer</th>
                <th>Type</th>
                <th>Output Shape</th>
                <th>Parameters</th>
                <th>FLOPs</th>
                <th style={{ width: '28%' }}>Compute Share</th>
              </tr>
            </thead>
            <tbody className="mono">
              {(activeModel.layers || []).map((layer) => {
                const pct = (layer.flops / maxLayerFlops) * 100;
                return (
                  <tr key={layer.name}>
                    <td style={{ fontWeight: 600 }}>{layer.name}</td>
                    <td style={{ color: 'var(--text-secondary)' }}>{layer.layer_type}</td>
                    <td>{layer.output_shape}</td>
                    <td>{layer.params.toLocaleString()}</td>
                    <td>{layer.flops.toLocaleString()}</td>
                    <td>
                      <div className="prob-track">
                        <div
                          className="prob-fill"
                          style={{
                            width: `${Math.max(2, pct)}%`,
                            background: layerRole === 'teacher' ? '#818cf8' : '#10b981',
                          }}
                        />
                      </div>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
