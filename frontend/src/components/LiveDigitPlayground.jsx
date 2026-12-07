import React, { useCallback, useEffect, useRef, useState } from 'react';
import { Eraser, PenTool, Sparkles, Trash2 } from 'lucide-react';
import { api } from '../api/client.js';

function extractMnistPixels(canvas, autoCenter = true) {
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  const w = canvas.width;
  const h = canvas.height;
  const imgData = ctx.getImageData(0, 0, w, h).data;

  // Compute bounding box
  let minX = w;
  let minY = h;
  let maxX = -1;
  let maxY = -1;

  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const val = imgData[(y * w + x) * 4]; // R channel (grayscale)
      if (val > 15) {
        if (x < minX) minX = x;
        if (x > maxX) maxX = x;
        if (y < minY) minY = y;
        if (y > maxY) maxY = y;
      }
    }
  }

  if (maxX < minX || maxY < minY) {
    return new Array(784).fill(0);
  }

  const outCanvas = document.createElement('canvas');
  outCanvas.width = 28;
  outCanvas.height = 28;
  const outCtx = outCanvas.getContext('2d', { willReadFrequently: true });
  outCtx.fillStyle = '#000000';
  outCtx.fillRect(0, 0, 28, 28);
  outCtx.imageSmoothingEnabled = true;
  outCtx.imageSmoothingQuality = 'high';

  if (!autoCenter) {
    outCtx.drawImage(canvas, 0, 0, w, h, 0, 0, 28, 28);
  } else {
    const bw = maxX - minX + 1;
    const bh = maxY - minY + 1;
    const scale = 20.0 / Math.max(bw, bh);
    const dw = Math.max(1, bw * scale);
    const dh = Math.max(1, bh * scale);

    // Draw scaled crop into temporary 28x28 to compute center of mass
    const tmpCanvas = document.createElement('canvas');
    tmpCanvas.width = 28;
    tmpCanvas.height = 28;
    const tmpCtx = tmpCanvas.getContext('2d', { willReadFrequently: true });
    tmpCtx.fillStyle = '#000000';
    tmpCtx.fillRect(0, 0, 28, 28);
    tmpCtx.imageSmoothingEnabled = true;
    tmpCtx.imageSmoothingQuality = 'high';
    tmpCtx.drawImage(canvas, minX, minY, bw, bh, (28 - dw) / 2, (28 - dh) / 2, dw, dh);

    const tmpData = tmpCtx.getImageData(0, 0, 28, 28).data;
    let sumMass = 0;
    let cx = 0;
    let cy = 0;
    for (let y = 0; y < 28; y++) {
      for (let x = 0; x < 28; x++) {
        const mass = tmpData[(y * 28 + x) * 4] / 255.0;
        sumMass += mass;
        cx += x * mass;
        cy += y * mass;
      }
    }

    const shiftX = sumMass > 0 ? 13.5 - cx / sumMass : 0;
    const shiftY = sumMass > 0 ? 13.5 - cy / sumMass : 0;
    outCtx.drawImage(tmpCanvas, shiftX, shiftY);
  }

  const finalData = outCtx.getImageData(0, 0, 28, 28).data;
  const pixels = new Array(784);
  for (let i = 0; i < 784; i++) {
    pixels[i] = Number((finalData[i * 4] / 255.0).toFixed(4));
  }
  return pixels;
}

function Mini28Preview({ pixels }) {
  if (!pixels || pixels.length !== 784) return null;
  const cells = [];
  for (let i = 0; i < 784; i++) {
    const v = Math.round(Math.min(1, Math.max(0, pixels[i])) * 255);
    if (v > 8) {
      cells.push(
        <rect
          key={i}
          x={i % 28}
          y={Math.floor(i / 28)}
          width={1.05}
          height={1.05}
          fill={`rgb(${v},${v},${v})`}
        />
      );
    }
  }
  return (
    <svg
      width={68}
      height={68}
      viewBox="0 0 28 28"
      style={{ background: '#000', borderRadius: 8, border: '1px solid var(--border-strong)' }}
    >
      {cells}
    </svg>
  );
}

export default function LiveDigitPlayground({ dashboard, samples }) {
  const canvasRef = useRef(null);
  const isDrawingRef = useRef(false);
  const lastPosRef = useRef(null);

  const [brushSize, setBrushSize] = useState(18);
  const [eraseMode, setEraseMode] = useState(false);
  const [autoCenter, setAutoCenter] = useState(true);
  const [previewPixels, setPreviewPixels] = useState(new Array(784).fill(0));
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);

  const temperature = Number(dashboard?.config?.temperature ?? 4.0);

  const clearCanvas = useCallback(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    ctx.fillStyle = '#000000';
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    setPreviewPixels(new Array(784).fill(0));
    setResult(null);
  }, []);

  useEffect(() => {
    clearCanvas();
  }, [clearCanvas]);

  const runPrediction = useCallback(async () => {
    const canvas = canvasRef.current;
    if (!canvas || !dashboard?.has_trained_models) return;
    const pixels = extractMnistPixels(canvas, autoCenter);
    setPreviewPixels(pixels);
    const hasInk = pixels.some((v) => v > 0.05);
    if (!hasInk) {
      setResult(null);
      return;
    }
    setLoading(true);
    try {
      const res = await api.predictPixels(pixels, temperature);
      setResult(res);
    } catch {
      // ignore transient errors
    } finally {
      setLoading(false);
    }
  }, [autoCenter, dashboard?.has_trained_models, temperature]);

  const getPointerPos = (e) => {
    const canvas = canvasRef.current;
    const rect = canvas.getBoundingClientRect();
    const clientX = e.touches ? e.touches[0].clientX : e.clientX;
    const clientY = e.touches ? e.touches[0].clientY : e.clientY;
    return {
      x: ((clientX - rect.left) / rect.width) * canvas.width,
      y: ((clientY - rect.top) / rect.height) * canvas.height,
    };
  };

  const startDraw = (e) => {
    e.preventDefault();
    isDrawingRef.current = true;
    const pos = getPointerPos(e);
    lastPosRef.current = pos;

    const ctx = canvasRef.current.getContext('2d');
    ctx.beginPath();
    ctx.arc(pos.x, pos.y, brushSize / 2, 0, Math.PI * 2);
    ctx.fillStyle = eraseMode ? '#000000' : '#ffffff';
    ctx.fill();
  };

  const moveDraw = (e) => {
    if (!isDrawingRef.current) return;
    e.preventDefault();
    const pos = getPointerPos(e);
    const prev = lastPosRef.current || pos;
    const ctx = canvasRef.current.getContext('2d');

    ctx.beginPath();
    ctx.moveTo(prev.x, prev.y);
    ctx.lineTo(pos.x, pos.y);
    ctx.strokeStyle = eraseMode ? '#000000' : '#ffffff';
    ctx.lineWidth = brushSize;
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';
    ctx.stroke();

    lastPosRef.current = pos;
  };

  const endDraw = () => {
    if (!isDrawingRef.current) return;
    isDrawingRef.current = false;
    lastPosRef.current = null;
    runPrediction();
  };

  const loadSampleOntoCanvas = async (sample) => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    ctx.fillStyle = '#000000';
    ctx.fillRect(0, 0, canvas.width, canvas.height);

    // Draw 28x28 onto temp canvas and upscale smoothly
    const tmp = document.createElement('canvas');
    tmp.width = 28;
    tmp.height = 28;
    const tCtx = tmp.getContext('2d');
    const imgData = tCtx.createImageData(28, 28);
    for (let i = 0; i < 784; i++) {
      const v = Math.round(Math.min(1, Math.max(0, sample.pixels[i])) * 255);
      imgData.data[i * 4] = v;
      imgData.data[i * 4 + 1] = v;
      imgData.data[i * 4 + 2] = v;
      imgData.data[i * 4 + 3] = 255;
    }
    tCtx.putImageData(imgData, 0, 0);
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(tmp, 0, 0, canvas.width, canvas.height);

    setPreviewPixels(sample.pixels);
    setLoading(true);
    try {
      const res = await api.predictSample(sample.sample_index, temperature);
      setResult(res);
    } finally {
      setLoading(false);
    }
  };

  if (!dashboard?.has_trained_models) {
    return (
      <div className="card" style={{ color: 'var(--text-secondary)' }}>
        Train or load models first to test live handwritten digits.
      </div>
    );
  }

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '16px' }}>
      <div className="grid-asymmetric">
        {/* Left: Drawing Canvas */}
        <div className="card canvas-stage">
          <div style={{ width: '100%' }}>
            <h3 className="section-title" style={{ margin: 0 }}>
              <Sparkles size={16} color="#38bdf8" />
              Draw a Handwritten Digit (0–9)
            </h3>
            <p className="section-desc" style={{ margin: '4px 0 0' }}>
              Draw below or load an MNIST test digit to compare Teacher vs. Student predictions in real time.
            </p>
          </div>

          <canvas
            ref={canvasRef}
            width={280}
            height={280}
            className="draw-canvas"
            onMouseDown={startDraw}
            onMouseMove={moveDraw}
            onMouseUp={endDraw}
            onMouseLeave={endDraw}
            onTouchStart={startDraw}
            onTouchMove={moveDraw}
            onTouchEnd={endDraw}
          />

          <div style={{ display: 'flex', flexWrap: 'wrap', gap: 8, width: '100%', justifyContent: 'center' }}>
            <button
              type="button"
              className={`btn ${!eraseMode ? 'btn-secondary' : 'btn-ghost'}`}
              onClick={() => setEraseMode(false)}
            >
              <PenTool size={14} /> Draw
            </button>
            <button
              type="button"
              className={`btn ${eraseMode ? 'btn-secondary' : 'btn-ghost'}`}
              onClick={() => setEraseMode(true)}
            >
              <Eraser size={14} /> Erase
            </button>
            <button type="button" className="btn btn-ghost" onClick={clearCanvas}>
              <Trash2 size={14} /> Clear
            </button>
          </div>

          <div style={{ width: '100%', display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 12 }}>
            <span style={{ fontSize: '0.78rem', color: 'var(--text-secondary)' }}>Brush: {brushSize}px</span>
            <input
              type="range"
              min="10"
              max="28"
              value={brushSize}
              onChange={(e) => setBrushSize(parseInt(e.target.value, 10))}
              style={{ flex: 1 }}
            />
          </div>

          <div style={{ width: '100%', display: 'flex', alignItems: 'center', justifyContent: 'space-between', paddingTop: 6, borderTop: '1px solid var(--border-subtle)' }}>
            <label style={{ display: 'flex', alignItems: 'center', gap: 8, fontSize: '0.78rem', color: 'var(--text-secondary)', cursor: 'pointer' }}>
              <input
                type="checkbox"
                checked={autoCenter}
                onChange={(e) => {
                  setAutoCenter(e.target.checked);
                }}
              />
              Auto-Center &amp; MNIST Normalize
            </label>
            <div style={{ display: 'flex', flexDirection: 'column', alignItems: 'center', gap: 2 }}>
              <Mini28Preview pixels={previewPixels} />
              <span style={{ fontSize: '0.68rem', color: 'var(--text-muted)' }}>28×28 Input</span>
            </div>
          </div>
        </div>

        {/* Right: Side-by-Side Predictions + Quick MNIST Samples */}
        <div style={{ display: 'flex', flexDirection: 'column', gap: '16px' }}>
          <div className="card">
            <h3 className="section-title" style={{ marginBottom: 10 }}>
              Quick-Load MNIST Test Digits
            </h3>
            <div className="sample-strip">
              {(samples || []).slice(0, 20).map((s) => (
                <button
                  key={s.sample_index}
                  className={`sample-thumb-btn ${result?.sample_index === s.sample_index ? 'active' : ''}`}
                  onClick={() => loadSampleOntoCanvas(s)}
                >
                  <Mini28Preview pixels={s.pixels} />
                  <span className="mono">Label {s.label}</span>
                </button>
              ))}
            </div>
          </div>

          {!result ? (
            <div className="card" style={{ textAlign: 'center', padding: '48px 20px', color: 'var(--text-secondary)' }}>
              {loading ? 'Running inference...' : 'Draw a digit on the canvas or click any MNIST sample above to compare predictions.'}
            </div>
          ) : (
            <div className="grid-3">
              {[
                { role: 'teacher', color: '#818cf8', border: 'var(--teacher-border)' },
                { role: 'student_kd', color: '#10b981', border: 'var(--kd-border)' },
                { role: 'student_baseline', color: '#f59e0b', border: 'var(--baseline-border)' },
              ].map(({ role, color, border }) => {
                const pred = result.predictions?.[role];
                if (!pred) return null;
                const isCorrect = result.true_label == null || result.true_label === pred.predicted_class;
                return (
                  <div key={role} className="card" style={{ borderColor: border }}>
                    <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 8 }}>
                      <span style={{ fontWeight: 700, fontSize: '0.88rem', color }}>{pred.label}</span>
                      {result.true_label != null && (
                        <span className="mono" style={{ fontSize: '0.72rem', color: isCorrect ? '#34d399' : '#fb7185' }}>
                          {isCorrect ? '✓ Match' : `✗ True: ${result.true_label}`}
                        </span>
                      )}
                    </div>

                    <div style={{ display: 'flex', alignItems: 'baseline', justifyContent: 'space-between', marginBottom: 10 }}>
                      <span className="mono" style={{ fontSize: '2.4rem', fontWeight: 700, color }}>
                        {pred.predicted_class}
                      </span>
                      <div style={{ textAlign: 'right', fontSize: '0.76rem', color: 'var(--text-secondary)' }}>
                        <div>Conf: <strong className="mono" style={{ color: 'var(--text-primary)' }}>{pred.confidence.toFixed(1)}%</strong></div>
                        <div>Time: <strong className="mono">{pred.inference_ms.toFixed(2)} ms</strong></div>
                        <div>Entropy: <strong className="mono">{pred.entropy.toFixed(3)}</strong></div>
                      </div>
                    </div>

                    {pred.probabilities.map((p, d) => (
                      <div key={d} className="prob-row mono">
                        <span style={{ fontWeight: d === pred.predicted_class ? 700 : 400, color: d === pred.predicted_class ? color : 'var(--text-secondary)' }}>
                          {d}
                        </span>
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
          )}
        </div>
      </div>
    </div>
  );
}
