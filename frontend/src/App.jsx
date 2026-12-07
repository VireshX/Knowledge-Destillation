import React, { useCallback, useEffect, useState } from 'react';
import { Activity, BarChart3, Cpu, Sparkles } from 'lucide-react';
import { api } from './api/client.js';
import HeaderBar from './components/HeaderBar.jsx';
import KpiSummaryStrip from './components/KpiSummaryStrip.jsx';
import TrainingControlPanel from './components/TrainingControlPanel.jsx';
import TrainingCurvesChart from './components/TrainingCurvesChart.jsx';
import ArchitectureComplexity from './components/ArchitectureComplexity.jsx';
import PerformanceComparison from './components/PerformanceComparison.jsx';
import LiveDigitPlayground from './components/LiveDigitPlayground.jsx';

const TABS = [
  { id: 'training', label: 'Training & Trade-offs', icon: Activity },
  { id: 'complexity', label: 'Model Complexity', icon: Cpu },
  { id: 'performance', label: 'Prediction & Soft Targets', icon: BarChart3 },
  { id: 'playground', label: 'Live Digit Playground', icon: Sparkles },
];

export default function App() {
  const [activeTab, setActiveTab] = useState('training');
  const [dashboard, setDashboard] = useState(null);
  const [health, setHealth] = useState(null);
  const [samples, setSamples] = useState([]);
  const [jobStatus, setJobStatus] = useState(null);
  const [error, setError] = useState(null);
  const [loading, setLoading] = useState(true);

  const loadAll = useCallback(async () => {
    try {
      const [dash, hlth, samp, status] = await Promise.all([
        api.getDashboard(),
        api.getHealth(),
        api.getSamples(20),
        api.getTrainingStatus(),
      ]);
      setDashboard(dash);
      setHealth(hlth);
      setSamples(samp.samples || []);
      setJobStatus(status);
      setError(null);
    } catch (err) {
      setError(err.message || 'Failed to connect to FastAPI backend.');
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    loadAll();
  }, [loadAll]);

  // Poll training status while a job is running
  useEffect(() => {
    if (jobStatus?.status !== 'running') return undefined;
    const timer = setInterval(async () => {
      try {
        const status = await api.getTrainingStatus();
        setJobStatus(status);
        if (status.status === 'completed') {
          clearInterval(timer);
          await loadAll();
        } else if (status.status === 'failed') {
          clearInterval(timer);
          setError(status.error || 'Training job failed.');
        }
      } catch {
        // ignore transient poll error
      }
    }, 1000);
    return () => clearInterval(timer);
  }, [jobStatus?.status, loadAll]);

  const handleStartTraining = async (payload) => {
    setError(null);
    try {
      const status = await api.startTraining(payload);
      setJobStatus(status);
      setActiveTab('training');
    } catch (err) {
      setError(err.message || 'Could not start training.');
    }
  };

  return (
    <div className="app-shell">
      <HeaderBar
        dashboard={dashboard}
        health={health}
        onOpenPlayground={() => setActiveTab('playground')}
      />

      {error && <div className="alert-banner">{error}</div>}

      <KpiSummaryStrip dashboard={dashboard} />

      <div className="tabs-bar">
        <div className="tabs-list">
          {TABS.map((tab) => {
            const Icon = tab.icon;
            return (
              <button
                key={tab.id}
                className={`tab-btn ${activeTab === tab.id ? 'active' : ''}`}
                onClick={() => setActiveTab(tab.id)}
              >
                <Icon size={15} />
                {tab.label}
              </button>
            );
          })}
        </div>
      </div>

      {loading ? (
        <div className="card" style={{ textAlign: 'center', padding: '60px 20px', color: 'var(--text-secondary)' }}>
          Connecting to MNIST Knowledge Distillation backend...
        </div>
      ) : (
        <div className="grid-asymmetric">
          <TrainingControlPanel
            dashboard={dashboard}
            jobStatus={jobStatus}
            onStartTraining={handleStartTraining}
          />

          <main style={{ minWidth: 0 }}>
            {activeTab === 'training' && (
              <TrainingCurvesChart dashboard={dashboard} jobStatus={jobStatus} />
            )}
            {activeTab === 'complexity' && (
              <ArchitectureComplexity dashboard={dashboard} />
            )}
            {activeTab === 'performance' && (
              <PerformanceComparison dashboard={dashboard} samples={samples} />
            )}
            {activeTab === 'playground' && (
              <LiveDigitPlayground dashboard={dashboard} samples={samples} />
            )}
          </main>
        </div>
      )}
    </div>
  );
}
