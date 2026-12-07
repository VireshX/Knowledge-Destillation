import React, { useEffect, useState } from 'react';
import { Play, RefreshCw, Sliders, Sparkles } from 'lucide-react';
import { api } from '../api/client.js';

const VARIANT_META = [
  { id: 'micro', title: 'Micro', desc: '~3.7K params' },
  { id: 'compact', title: 'Compact', desc: '~18.7K params' },
  { id: 'standard', title: 'Standard', desc: '~40.7K params' },
];

export default function TrainingControlPanel({ dashboard, jobStatus, onStartTraining }) {
  const cfg = dashboard?.config || {};
  const [form, setForm] = useState({
    student_variant: cfg.student_variant || 'compact',
    temperature: Number(cfg.temperature ?? 4.0),
    alpha: Number(cfg.alpha ?? 0.7),
    student_epochs: Number(cfg.student_epochs ?? 6),
    teacher_epochs: Number(cfg.teacher_epochs ?? 4),
    train_subset: Number(cfg.train_subset ?? 20000),
    learning_rate: Number(cfg.learning_rate ?? 0.001),
    batch_size: Number(cfg.batch_size ?? 128),
    retrain_teacher: !dashboard?.has_trained_models,
  });

  const [preview, setPreview] = useState(null);

  useEffect(() => {
    let cancelled = false;
    api
      .getComplexityPreview(form.student_variant)
      .then((res) => {
        if (!cancelled) setPreview(res);
      })
      .catch(() => {});
    return () => {
      cancelled = true;
    };
  }, [form.student_variant]);

  const isRunning = jobStatus?.status === 'running';

  const handleSubmit = (e) => {
    e.preventDefault();
    onStartTraining(form);
  };

  return (
    <aside className="card">
      <h2 className="section-title">
        <Sliders size={17} color="#818cf8" />
        Distillation Lab Controls
      </h2>
      <p className="section-desc">
        Configure student capacity and Hinton&apos;s KD loss parameters to distill Teacher dark knowledge.
      </p>

      {isRunning && (
        <div className="progress-box">
          <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.8rem', fontWeight: 600 }}>
            <span style={{ color: '#a5b4fc' }}>Training Active</span>
            <span className="mono">{jobStatus.progress_pct?.toFixed(1)}%</span>
          </div>
          <div className="progress-track">
            <div className="progress-fill" style={{ width: `${jobStatus.progress_pct || 0}%` }} />
          </div>
          <div style={{ fontSize: '0.76rem', color: 'var(--text-secondary)' }}>{jobStatus.message}</div>
        </div>
      )}

      <form onSubmit={handleSubmit}>
        <div className="control-group">
          <div className="control-label">
            <span>Student Architecture</span>
            {preview && (
              <span className="mono" style={{ color: '#34d399', fontSize: '0.75rem' }}>
                {preview.param_compression_ratio}× smaller
              </span>
            )}
          </div>
          <div className="variant-pills">
            {VARIANT_META.map((v) => (
              <button
                type="button"
                key={v.id}
                className={`variant-pill ${form.student_variant === v.id ? 'active' : ''}`}
                onClick={() => setForm({ ...form, student_variant: v.id })}
                disabled={isRunning}
              >
                <div>{v.title}</div>
                <div style={{ fontSize: '0.68rem', opacity: 0.8 }}>{v.desc}</div>
              </button>
            ))}
          </div>
        </div>

        <div className="control-group">
          <div className="control-label">
            <span>Temperature (T)</span>
            <span className="control-value mono">{form.temperature.toFixed(1)}</span>
          </div>
          <input
            type="range"
            min="1"
            max="20"
            step="0.5"
            value={form.temperature}
            disabled={isRunning}
            onChange={(e) => setForm({ ...form, temperature: parseFloat(e.target.value) })}
          />
          <div style={{ fontSize: '0.72rem', color: 'var(--text-muted)' }}>
            Higher T softens logits, exposing inter-class similarity (&ldquo;dark knowledge&rdquo;).
          </div>
        </div>

        <div className="control-group">
          <div className="control-label">
            <span>Distillation Weight (α)</span>
            <span className="control-value mono">
              {form.alpha.toFixed(2)} KD / {(1 - form.alpha).toFixed(2)} CE
            </span>
          </div>
          <input
            type="range"
            min="0"
            max="1"
            step="0.05"
            value={form.alpha}
            disabled={isRunning}
            onChange={(e) => setForm({ ...form, alpha: parseFloat(e.target.value) })}
          />
        </div>

        <div className="formula-box mono" style={{ marginBottom: '14px' }}>
          L = {form.alpha.toFixed(2)}·T²·KL(σ(z_s/{form.temperature.toFixed(1)}) ‖ σ(z_t/{form.temperature.toFixed(1)})) +{' '}
          {(1 - form.alpha).toFixed(2)}·CE(z_s, y)
        </div>

        <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '10px' }}>
          <div className="control-group">
            <label className="control-label">
              <span>Student Epochs</span>
              <span className="mono">{form.student_epochs}</span>
            </label>
            <input
              type="range"
              min="2"
              max="20"
              step="1"
              value={form.student_epochs}
              disabled={isRunning}
              onChange={(e) => setForm({ ...form, student_epochs: parseInt(e.target.value, 10) })}
            />
          </div>

          <div className="control-group">
            <label className="control-label">
              <span>Teacher Epochs</span>
              <span className="mono">{form.teacher_epochs}</span>
            </label>
            <input
              type="range"
              min="2"
              max="12"
              step="1"
              value={form.teacher_epochs}
              disabled={isRunning || !form.retrain_teacher}
              onChange={(e) => setForm({ ...form, teacher_epochs: parseInt(e.target.value, 10) })}
            />
          </div>
        </div>

        <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '10px', marginBottom: '12px' }}>
          <div className="control-group" style={{ marginBottom: 0 }}>
            <label className="control-label">Train Subset</label>
            <select
              value={form.train_subset}
              disabled={isRunning}
              onChange={(e) => setForm({ ...form, train_subset: parseInt(e.target.value, 10) })}
            >
              <option value={8000}>8,000 (Fast)</option>
              <option value={20000}>20,000 (Balanced)</option>
              <option value={60000}>60,000 (Full MNIST)</option>
            </select>
          </div>

          <div className="control-group" style={{ marginBottom: 0 }}>
            <label className="control-label">Learning Rate</label>
            <select
              value={form.learning_rate}
              disabled={isRunning}
              onChange={(e) => setForm({ ...form, learning_rate: parseFloat(e.target.value) })}
            >
              <option value={0.0005}>0.0005</option>
              <option value={0.001}>0.0010</option>
              <option value={0.002}>0.0020</option>
              <option value={0.003}>0.0030</option>
            </select>
          </div>
        </div>

        <label
          style={{
            display: 'flex',
            alignItems: 'center',
            gap: '8px',
            fontSize: '0.8rem',
            color: 'var(--text-secondary)',
            marginBottom: '14px',
            cursor: 'pointer',
          }}
        >
          <input
            type="checkbox"
            checked={form.retrain_teacher}
            disabled={isRunning || !dashboard?.has_trained_models}
            onChange={(e) => setForm({ ...form, retrain_teacher: e.target.checked })}
          />
          Re-train Teacher CNN (uncheck to reuse Teacher &amp; run KD faster)
        </label>

        <button className="btn btn-primary" type="submit" disabled={isRunning} style={{ width: '100%' }}>
          {isRunning ? (
            <>
              <RefreshCw size={15} className="spin" />
              Training in Progress...
            </>
          ) : (
            <>
              <Play size={15} />
              Run Distillation Experiment
            </>
          )}
        </button>
      </form>
    </aside>
  );
}
