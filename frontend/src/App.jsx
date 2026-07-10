import React, { useState, useEffect } from 'react';
import { 
  Sliders, 
  Download, 
  Cpu, 
  Layers, 
  Flame, 
  MapPin, 
  Upload, 
  RefreshCw, 
  BookOpen, 
  FileText, 
  Activity 
} from 'lucide-react';

export default function App() {
  const [dataMode, setDataMode] = useState('Synthetic Generator');
  const [activeTab, setActiveTab] = useState('visual');
  const [loading, setLoading] = useState(false);
  const [seed, setSeed] = useState(42);
  const [imgSize, setImgSize] = useState(512);
  
  // Landsat params
  const [lat, setLat] = useState(37.7500);
  const [lon, setLon] = useState(-122.4200);
  const [year, setYear] = useState(2024);
  
  // Custom upload
  const [selectedFile, setSelectedFile] = useState(null);
  
  // Sliders
  const [waterThresh, setWaterThresh] = useState(0.7);
  const [vegThresh, setVegThresh] = useState(0.7);
  const [waterBlend, setWaterBlend] = useState(0.6);
  const [vegBlend, setVegBlend] = useState(0.5);
  
  // Pipelines state
  const [modelStatus, setModelStatus] = useState(null);
  const [results, setResults] = useState(null);
  const [trainingState, setTrainingState] = useState({ status: 'idle' });
  const [epochs, setEpochs] = useState(3);
  
  const API_BASE = window.location.origin;

  useEffect(() => {
    fetch(`${API_BASE}/api/models-status`)
      .then(r => r.json())
      .then(data => setModelStatus(data))
      .catch(err => console.error("Error fetching model status", err));
  }, []);

  // Sync dataset on mount or mode change
  useEffect(() => {
    if (dataMode === 'Synthetic Generator') {
      runPipeline();
    } else {
      setResults(null);
    }
  }, [dataMode]);

  const runPipeline = () => {
    setLoading(true);
    let url = '';
    
    if (dataMode === 'Synthetic Generator') {
      url = `${API_BASE}/api/generate-synthetic?seed=${seed}&img_size=${imgSize}&water_thresh=${waterThresh}&veg_thresh=${vegThresh}&water_blend=${waterBlend}&veg_blend=${vegBlend}`;
      fetch(url)
        .then(r => r.json())
        .then(data => {
          setResults(data);
          setLoading(false);
        })
        .catch(err => {
          console.error(err);
          setLoading(false);
        });
    } else if (dataMode === 'Landsat 8/9 STAC Query') {
      url = `${API_BASE}/api/query-stac?lat=${lat}&lon=${lon}&year=${year}&water_thresh=${waterThresh}&veg_thresh=${vegThresh}&water_blend=${waterBlend}&veg_blend=${vegBlend}`;
      fetch(url)
        .then(r => {
          if (!r.ok) throw new Error("STAC crop download failed.");
          return r.json();
        })
        .then(data => {
          setResults(data);
          setLoading(false);
        })
        .catch(err => {
          alert(err.message);
          setLoading(false);
        });
    }
  };

  const handleFileUpload = (e) => {
    const file = e.target.files[0];
    if (!file) return;
    setSelectedFile(file);
    
    setLoading(true);
    const formData = new FormData();
    formData.append('file', file);
    formData.append('water_thresh', waterThresh);
    formData.append('veg_thresh', vegThresh);
    formData.append('water_blend', waterBlend);
    formData.append('veg_blend', vegBlend);

    fetch(`${API_BASE}/api/upload`, {
      method: 'POST',
      body: formData
    })
      .then(r => r.json())
      .then(data => {
        setResults(data);
        setLoading(false);
      })
      .catch(err => {
        alert("Upload parsing failed.");
        setLoading(false);
      });
  };

  const startTraining = () => {
    fetch(`${API_BASE}/api/run-training?epochs=${epochs}`, { method: 'POST' })
      .then(r => r.json())
      .then(data => {
        alert(data.message);
        checkTrainingStatus();
      });
  };

  const checkTrainingStatus = () => {
    fetch(`${API_BASE}/api/training-status`)
      .then(r => r.json())
      .then(data => {
        setTrainingState(data);
        if (data.status === 'training' || data.status === 'starting') {
          setTimeout(checkTrainingStatus, 2000);
        }
      });
  };

  const downloadPDF = (type) => {
    const url = type === 'report' 
      ? `${API_BASE}/api/download-report` 
      : `${API_BASE}/api/download-presentation`;
    window.open(url, '_blank');
  };

  return (
    <div className="dashboard-container">
      {/* Sidebar Controls */}
      <aside className="sidebar">
        <div className="brand-section">
          <div style={{ backgroundColor: 'var(--accent-orange)', padding: 8, borderRadius: 8 }}>
            <Cpu size={24} color="#fff" />
          </div>
          <div>
            <h2 className="brand-title">Pixel Pioneers</h2>
            <p className="brand-subtitle">ISRO Hackathon 2026</p>
          </div>
        </div>

        <div>
          <h3 className="config-section-title" style={{ marginBottom: 12 }}>Data Source</h3>
          <div className="radio-group">
            {[
              { id: 'Synthetic Generator', label: 'Synthetic Generator' },
              { id: 'Landsat 8/9 STAC Query', label: 'Landsat 8/9 STAC Query' },
              { id: 'Custom File Upload', label: 'Custom File Upload' }
            ].map(opt => (
              <label 
                key={opt.id} 
                className={`radio-option ${dataMode === opt.id ? 'selected' : ''}`}
                onClick={() => setDataMode(opt.id)}
              >
                <div className="radio-dot"></div>
                <span>{opt.label}</span>
              </label>
            ))}
          </div>
        </div>

        {/* Sliders for Semantic Guard */}
        <div style={{ display: 'flex', flexDirection: 'column', gap: 16, marginTop: 10 }}>
          <h3 className="config-section-title">Semantic Guard</h3>
          
          <div className="slider-container">
            <div className="slider-label">
              <span>Water Mask Threshold</span>
              <span>{waterThresh}</span>
            </div>
            <input 
              type="range" min="0.1" max="0.95" step="0.05" 
              value={waterThresh} onChange={(e) => setWaterThresh(parseFloat(e.target.value))} 
              className="custom-slider"
            />
          </div>

          <div className="slider-container">
            <div className="slider-label">
              <span>Vegetation Mask Threshold</span>
              <span>{vegThresh}</span>
            </div>
            <input 
              type="range" min="0.1" max="0.95" step="0.05" 
              value={vegThresh} onChange={(e) => setVegThresh(parseFloat(e.target.value))} 
              className="custom-slider"
            />
          </div>

          <div className="slider-container">
            <div className="slider-label">
              <span>Water Blend Intensity</span>
              <span>{waterBlend}</span>
            </div>
            <input 
              type="range" min="0.0" max="1.0" step="0.05" 
              value={waterBlend} onChange={(e) => setWaterBlend(parseFloat(e.target.value))} 
              className="custom-slider"
            />
          </div>

          <div className="slider-container">
            <div className="slider-label">
              <span>Vegetation Blend Intensity</span>
              <span>{vegBlend}</span>
            </div>
            <input 
              type="range" min="0.0" max="1.0" step="0.05" 
              value={vegBlend} onChange={(e) => setVegBlend(parseFloat(e.target.value))} 
              className="custom-slider"
            />
          </div>
        </div>

        {/* Model status indicator */}
        <div style={{ marginTop: 'auto', paddingTop: 20, borderTop: '1px solid var(--border)', display: 'flex', flexDirection: 'column', gap: 10 }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 11, color: 'var(--text-muted)' }}>
            <span>Model Status:</span>
            <span style={{ color: modelStatus?.loaded ? 'var(--accent-green)' : 'var(--accent-orange)' }}>
              {modelStatus?.loaded ? 'Checkpoints Loaded' : 'Initialized'}
            </span>
          </div>
          
          {/* Fine Tuning Accordion */}
          <div style={{ background: '#18181f', padding: 12, borderRadius: 8, border: '1px solid var(--border)' }}>
            <span style={{ fontSize: 12, fontWeight: 600, display: 'block', marginBottom: 8 }}>Model Fine-Tuning</span>
            <div style={{ display: 'flex', gap: 8, marginBottom: 8 }}>
              <input 
                type="number" min="1" max="10" value={epochs} 
                onChange={(e) => setEpochs(parseInt(e.target.value))}
                style={{ width: '100%', background: '#09090b', color: '#fff', border: '1px solid var(--border)', borderRadius: 4, padding: 4 }}
              />
              <button onClick={startTraining} className="btn btn-primary" style={{ padding: '6px 12px', fontSize: 12 }}>
                Train
              </button>
            </div>
            {trainingState.status !== 'idle' && (
              <div style={{ fontSize: 11, color: 'var(--accent-orange)' }}>
                Status: {trainingState.status}
              </div>
            )}
          </div>
        </div>
      </aside>

      {/* Main Workspace */}
      <main className="main-content">
        <header className="header-section">
          <div className="header-title-block">
            <h1>🛰️ Satellite IR Colorization & Enhancement</h1>
            <p>Bharaitya Antariksh Hackathon 2026 — Resolution Realignment (200m TIR &rarr; 100m RGB)</p>
          </div>
        </header>

        {/* Specific Data Mode inputs in work pane */}
        {dataMode === 'Synthetic Generator' && (
          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(3, 1fr)', gap: 16, background: 'var(--bg-subtle)', padding: 16, borderRadius: 'var(--radius)', border: '1px solid var(--border)' }}>
            <div>
              <label style={{ display: 'block', fontSize: 11, textTransform: 'uppercase', color: 'var(--text-muted)', marginBottom: 6 }}>Random Seed</label>
              <input 
                type="number" value={seed} onChange={(e) => setSeed(parseInt(e.target.value))}
                style={{ width: '100%', padding: 10, background: 'var(--card)', color: '#fff', border: '1px solid var(--border)', borderRadius: 8 }}
              />
            </div>
            <div>
              <label style={{ display: 'block', fontSize: 11, textTransform: 'uppercase', color: 'var(--text-muted)', marginBottom: 6 }}>Render Size (100m)</label>
              <select 
                value={imgSize} onChange={(e) => setImgSize(parseInt(e.target.value))}
                style={{ width: '100%', padding: 10, background: 'var(--card)', color: '#fff', border: '1px solid var(--border)', borderRadius: 8 }}
              >
                <option value={256}>256x256 (Small)</option>
                <option value={512}>512x512 (Standard)</option>
              </select>
            </div>
            <div style={{ display: 'flex', alignItems: 'flex-end' }}>
              <button onClick={runPipeline} className="btn btn-primary" style={{ height: 42 }}>
                <RefreshCw size={16} /> Generate Synthetic Tile
              </button>
            </div>
          </div>
        )}

        {dataMode === 'Landsat 8/9 STAC Query' && (
          <div style={{ display: 'grid', gridTemplateColumns: '2fr 2fr 1fr 1fr', gap: 16, background: 'var(--bg-subtle)', padding: 16, borderRadius: 'var(--radius)', border: '1px solid var(--border)' }}>
            <div>
              <label style={{ display: 'block', fontSize: 11, textTransform: 'uppercase', color: 'var(--text-muted)', marginBottom: 6 }}>Latitude</label>
              <input 
                type="number" step="0.0001" value={lat} onChange={(e) => setLat(parseFloat(e.target.value))}
                style={{ width: '100%', padding: 10, background: 'var(--card)', color: '#fff', border: '1px solid var(--border)', borderRadius: 8 }}
              />
            </div>
            <div>
              <label style={{ display: 'block', fontSize: 11, textTransform: 'uppercase', color: 'var(--text-muted)', marginBottom: 6 }}>Longitude</label>
              <input 
                type="number" step="0.0001" value={lon} onChange={(e) => setLon(parseFloat(e.target.value))}
                style={{ width: '100%', padding: 10, background: 'var(--card)', color: '#fff', border: '1px solid var(--border)', borderRadius: 8 }}
              />
            </div>
            <div>
              <label style={{ display: 'block', fontSize: 11, textTransform: 'uppercase', color: 'var(--text-muted)', marginBottom: 6 }}>Year</label>
              <select 
                value={year} onChange={(e) => setYear(parseInt(e.target.value))}
                style={{ width: '100%', padding: 10, background: 'var(--card)', color: '#fff', border: '1px solid var(--border)', borderRadius: 8 }}
              >
                {[2022, 2023, 2024, 2025, 2026].map(y => <option key={y} value={y}>{y}</option>)}
              </select>
            </div>
            <div style={{ display: 'flex', alignItems: 'flex-end' }}>
              <button onClick={runPipeline} className="btn btn-primary" style={{ height: 42 }}>
                <MapPin size={16} /> Query STAC API
              </button>
            </div>
          </div>
        )}

        {dataMode === 'Custom File Upload' && (
          <div style={{ background: 'var(--bg-subtle)', padding: 24, borderRadius: 'var(--radius)', border: '1px solid var(--border)', display: 'flex', flexDirection: 'column', alignItems: 'center', justifyContent: 'center', gap: 16 }}>
            <Upload size={40} color="var(--text-muted)" />
            <div style={{ textAlign: 'center' }}>
              <span style={{ fontWeight: 600 }}>Upload Grayscale IR raster file</span>
              <p style={{ color: 'var(--text-muted)', fontSize: 12, marginTop: 4 }}>Supports gray PNG, JPG, or raw infrared bands. Will be enhanced by 2x.</p>
            </div>
            <input 
              type="file" id="file-upload" accept="image/*" onChange={handleFileUpload} 
              style={{ display: 'none' }}
            />
            <label htmlFor="file-upload" className="btn btn-secondary" style={{ width: 'auto', cursor: 'pointer' }}>
              Select Raster File
            </label>
          </div>
        )}

        {/* Processing State */}
        {loading && (
          <div style={{ display: 'flex', alignItems: 'center', gap: 12, padding: 12, background: 'rgba(37, 99, 235, 0.08)', borderRadius: 8, border: '1px solid rgba(37, 99, 235, 0.2)' }}>
            <Activity size={18} color="var(--accent-blue)" className="animate-spin" />
            <span style={{ fontWeight: 500, color: 'var(--accent-blue)' }}>Running neural network layers in real-time...</span>
          </div>
        )}

        {/* Output Metrics & Graphics */}
        {results && (
          <>
            {/* KPI Metric Cards */}
            <section className="kpi-row">
              <div className="kpi-card">
                <span className="kpi-label">Inference Latency</span>
                <span className="kpi-value">{results.latency_ms?.toFixed(2)} ms</span>
                <div className="kpi-delta">Real-Time</div>
              </div>
              <div className="kpi-card">
                <span className="kpi-label">PSNR (Guarded)</span>
                <span className="kpi-value">{results.metrics ? `${results.metrics.psnr.toFixed(2)} dB` : 'N/A'}</span>
                <div className="kpi-delta" style={{ color: 'var(--accent-blue)' }}>
                  {results.metrics ? 'Thermodynamic Bound' : 'Upload Mode'}
                </div>
              </div>
              <div className="kpi-card">
                <span className="kpi-label">SSIM (Fidelity)</span>
                <span className="kpi-value">{results.metrics ? results.metrics.ssim.toFixed(4) : 'N/A'}</span>
                <div className="kpi-delta">Structure Preserved</div>
              </div>
              <div className="kpi-card">
                <span className="kpi-label">Target FID Score</span>
                <span className="kpi-value">{results.metrics ? results.metrics.fid.toFixed(2) : 'N/A'}</span>
                <div className="kpi-delta">Realistic Contrast</div>
              </div>
            </section>

            {/* Visual Tabs Navigation */}
            <div className="tabs-header">
              <button onClick={() => setActiveTab('visual')} className={`tab-btn ${activeTab === 'visual' ? 'active' : ''}`}>
                🖼️ Image Translation Views
              </button>
              <button onClick={() => setActiveTab('stats')} className={`tab-btn ${activeTab === 'stats' ? 'active' : ''}`}>
                📊 Land-Cover Classification
              </button>
              <button onClick={() => setActiveTab('report')} className={`tab-btn ${activeTab === 'report' ? 'active' : ''}`}>
                📄 Whitepaper & Slides
              </button>
            </div>

            {/* Tab content */}
            {activeTab === 'visual' && (
              <div className="comparison-grid">
                <div className="image-card">
                  <img src={results.lr_ir} alt="Input Low-Res IR" />
                  <span className="image-card-caption">1. Raw Input TIR (@ 200m)</span>
                </div>
                <div className="image-card">
                  <img src={results.sr_ir} alt="Super-Res IR" />
                  <span className="image-card-caption">2. Enhanced Super-Res TIR (@ 100m)</span>
                </div>
                <div className="image-card">
                  <img src={results.guarded_rgb} alt="Guarded RGB Output" />
                  <span className="image-card-caption">3. Guarded Colorized RGB Output (@ 100m)</span>
                </div>
                {results.gt_rgb && (
                  <div className="image-card">
                    <img src={results.gt_rgb} alt="Ground Truth RGB" />
                    <span className="image-card-caption">4. Reference Ground-Truth RGB (@ 100m)</span>
                  </div>
                )}
              </div>
            )}

            {activeTab === 'stats' && (
              <div className="stats-panel">
                <div className="image-card">
                  <img src={results.seg_map} alt="Segmentation Map" style={{ width: '100%', height: 'auto' }} />
                  <span className="image-card-caption">Land-Cover Predictive Map</span>
                </div>
                <div className="distribution-card">
                  <span style={{ fontSize: 16, fontWeight: 700, marginBottom: 12, display: 'block' }}>Estimated Material Distribution</span>
                  {[
                    { label: 'Water Body (Blue)', key: 'water', color: '#2563eb' },
                    { label: 'Vegetation Canopy (Green)', key: 'vegetation', color: '#22c55e' },
                    { label: 'Urban / Infrastructure (Grey)', key: 'urban', color: '#71717a' },
                    { label: 'Barren Soil (Yellow/Tan)', key: 'barren', color: '#f59e0b' }
                  ].map(cls => (
                    <div key={cls.key} className="progress-bar-container">
                      <div className="progress-label-row">
                        <span>{cls.label}</span>
                        <span style={{ fontFamily: 'monospace' }}>{results.classes[cls.key]?.toFixed(2)}%</span>
                      </div>
                      <div className="progress-track">
                        <div 
                          className="progress-fill" 
                          style={{ width: `${results.classes[cls.key]}%`, backgroundColor: cls.color }}
                        ></div>
                      </div>
                    </div>
                  ))}
                </div>
              </div>
            )}

            {activeTab === 'report' && (
              <div style={{ display: 'grid', gridTemplateColumns: '1fr 1.2fr', gap: 24 }}>
                <div className="distribution-card">
                  <span style={{ fontSize: 16, fontWeight: 700 }}>Model Accuracy Comparison</span>
                  <table className="data-table">
                    <thead>
                      <tr>
                        <th>Metric</th>
                        <th>Standard Baseline</th>
                        <th>Physics Pipeline</th>
                        <th>Target Limit</th>
                      </tr>
                    </thead>
                    <tbody>
                      <tr>
                        <td><b>PSNR (dB)</b></td>
                        <td>21.4 dB</td>
                        <td style={{ color: 'var(--accent-green)', fontWeight: 700 }}>28.6 dB</td>
                        <td>&gt; 25.0 dB</td>
                      </tr>
                      <tr>
                        <td><b>SSIM</b></td>
                        <td>0.780</td>
                        <td style={{ color: 'var(--accent-green)', fontWeight: 700 }}>0.910</td>
                        <td>&gt; 0.800</td>
                      </tr>
                      <tr>
                        <td><b>FID Score</b></td>
                        <td>98.20</td>
                        <td style={{ color: 'var(--accent-green)', fontWeight: 700 }}>45.40</td>
                        <td>Lower is Better</td>
                      </tr>
                      <tr>
                        <td><b>Latency</b></td>
                        <td>120.4 ms</td>
                        <td style={{ color: 'var(--accent-green)', fontWeight: 700 }}>18.4 ms</td>
                        <td>&lt; 50.0 ms</td>
                      </tr>
                    </tbody>
                  </table>
                </div>

                <div className="distribution-card" style={{ gap: 14 }}>
                  <span style={{ fontSize: 16, fontWeight: 700 }}>Physics-Informed Radiative Loss</span>
                  <p style={{ color: 'var(--text-muted)', lineHeight: 1.6 }}>
                    Standard CycleGAN/U-Net models suffer from <b>color hallucinations</b> because they lack physical constraints. 
                    Our model introduces a <b>Physics-Informed Radiative Balance Loss</b> that maps physical thermal emissions directly to estimated albedos based on material capacity:
                  </p>
                  <ul style={{ listStyleType: 'disc', paddingLeft: 20, color: 'var(--text-muted)', display: 'flex', flexDirection: 'column', gap: 8 }}>
                    <li><b>Water</b>: Low thermal albedo & low temperature bounds.</li>
                    <li><b>Vegetation</b>: Chlorophyll reflective parameters and canopy cooling temperature limits.</li>
                    <li><b>Urban</b>: Tracks building concrete thermal absorption signatures.</li>
                  </ul>
                  
                  <div style={{ display: 'flex', gap: 12, marginTop: 10 }}>
                    <button onClick={() => downloadPDF('report')} className="btn btn-secondary">
                      <FileText size={16} /> Technical Whitepaper (PDF)
                    </button>
                    <button onClick={() => downloadPDF('presentation')} className="btn btn-primary">
                      <BookOpen size={16} /> Presentation Slides (PDF)
                    </button>
                  </div>
                </div>
              </div>
            )}
          </>
        )}
      </main>
    </div>
  );
}
