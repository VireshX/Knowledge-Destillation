import React from 'react';
import { BrainCircuit, Download, Sparkles } from 'lucide-react';

export default function HeaderBar({ dashboard, health, onOpenPlayground }) {
  const cfg = dashboard?.config || {};
  const hasModels = Boolean(dashboard?.has_trained_models);

  return (
    <header className="topbar">
      <div className="brand">
        <div className="brand-icon">
          <BrainCircuit size={22} />
        </div>
        <div>
          <h1 className="brand-title">MNIST Knowledge Distillation Studio</h1>
          <p className="brand-subtitle">
            Teacher → Student Neural Compression, Dark Knowledge Transfer &amp; Live Inference Workbench
          </p>
        </div>
      </div>

      <div className="topbar-meta">
        <span className={`pill ${hasModels ? 'live' : ''}`}>
          <span className="dot" />
          {hasModels ? `Run #${dashboard.active_run_id}` : 'Ready to Train'}
        </span>

        {health?.device && (
          <span className="pill mono">Device: {health.device.toUpperCase()}</span>
        )}

        {hasModels && (
          <span className="pill mono">
            T={cfg.temperature} · α={cfg.alpha} · {cfg.student_variant}
          </span>
        )}

        <a
          className="btn btn-ghost"
          href="/api/report/download?format=rtf"
          download="mit_vpu_project_report.rtf"
          style={{ textDecoration: 'none' }}
        >
          <Download size={15} />
          Download WordPad Report (.rtf)
        </a>

        <button className="btn btn-secondary" onClick={onOpenPlayground}>
          <Sparkles size={15} />
          Test Live Digit
        </button>
      </div>
    </header>
  );
}
