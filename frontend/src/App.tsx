import React, { useState } from 'react';
import axios from 'axios';
import { Upload, Ruler, Shirt, AlertCircle, CheckCircle2, ChevronRight, Loader2, Camera } from 'lucide-react';

interface Measurements {
  [key: string]: number;
}

interface Sizes {
  [key: string]: string;
}

interface PredictionResult {
  measurements: Measurements;
  sizes: Sizes;
  inference_ms: number;
  pose_detected: boolean;
}

const API_URL = 'http://localhost:8000';

function App() {
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState<PredictionResult | null>(null);
  const [error, setError] = useState<string | null>(null);

  const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    if (e.target.files && e.target.files[0]) {
      const file = e.target.files[0];
      setSelectedFile(file);
      setPreviewUrl(URL.createObjectURL(file));
      setResult(null);
      setError(null);
    }
  };

  const handleUpload = async () => {
    if (!selectedFile) return;

    setLoading(true);
    setError(null);

    const formData = new FormData();
    formData.append('file', selectedFile);

    try {
      const response = await axios.post(`${API_URL}/predict`, formData, {
        headers: {
          'Content-Type': 'multipart/form-data',
        },
      });
      setResult(response.data);
    } catch (err: any) {
      setError(err.response?.data?.detail || 'Error connecting to the VisionFit API. Make sure the server is running.');
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="container" style={{ maxWidth: '1200px', margin: '0 auto', padding: '40px 20px' }}>
      {/* Header */}
      <header style={{ marginBottom: '60px', textAlign: 'center' }}>
        <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'center', gap: '12px', marginBottom: '16px' }}>
          <Ruler size={48} className="gradient-text" style={{ color: 'var(--primary)' }} />
          <h1 style={{ fontSize: '3.5rem', fontWeight: 800 }} className="gradient-text">VisionFit AI</h1>
        </div>
        <p style={{ color: 'var(--text-muted)', fontSize: '1.25rem' }}>
          Precision Body Measurement powered by Computer Vision
        </p>
      </header>

      <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '40px' }}>
        {/* Left Column: Upload */}
        <section className="glass-card" style={{ padding: '32px' }}>
          <h2 style={{ fontSize: '1.5rem', marginBottom: '24px', display: 'flex', alignItems: 'center', gap: '10px' }}>
            <Upload size={24} /> Upload Body Image
          </h2>

          <div 
            style={{ 
              border: '2px dashed var(--border-card)', 
              borderRadius: '1rem', 
              padding: '40px', 
              textAlign: 'center',
              cursor: 'pointer',
              position: 'relative',
              overflow: 'hidden',
              minHeight: '300px',
              display: 'flex',
              flexDirection: 'column',
              justifyContent: 'center',
              alignItems: 'center'
            }}
            onClick={() => document.getElementById('file-input')?.click()}
          >
            {previewUrl ? (
              <img src={previewUrl} alt="Preview" style={{ maxWidth: '100%', maxHeight: '400px', borderRadius: '8px' }} />
            ) : (
              <>
                <Camera size={48} style={{ color: 'var(--text-muted)', marginBottom: '16px' }} />
                <p style={{ color: 'var(--text-muted)' }}>Click or drag a photo to analyze</p>
                <p style={{ fontSize: '0.8rem', color: 'var(--text-muted)', marginTop: '8px' }}>JPEG, PNG (Max 10MB)</p>
              </>
            )}
            <input 
              id="file-input"
              type="file" 
              style={{ display: 'none' }} 
              onChange={handleFileChange}
              accept="image/*"
            />
          </div>

          <button 
            className="btn-primary" 
            style={{ width: '100%', marginTop: '24px', height: '56px', fontSize: '1.1rem' }}
            disabled={!selectedFile || loading}
            onClick={handleUpload}
          >
            {loading ? (
              <>
                <Loader2 className="loading-pulse" /> Processing...
              </>
            ) : (
              <>
                Analyze Body <ChevronRight size={20} />
              </>
            )}
          </button>

          {error && (
            <div style={{ marginTop: '20px', padding: '16px', borderRadius: '12px', background: 'rgba(255, 71, 71, 0.1)', color: '#ff4747', display: 'flex', gap: '10px', alignItems: 'center' }}>
              <AlertCircle size={20} />
              <span style={{ fontSize: '0.9rem' }}>{error}</span>
            </div>
          )}
        </section>

        {/* Right Column: Results */}
        <section>
          {result ? (
            <div className="glass-card" style={{ padding: '32px' }}>
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '24px' }}>
                <h2 style={{ fontSize: '1.5rem', display: 'flex', alignItems: 'center', gap: '10px' }}>
                  <CheckCircle2 size={24} style={{ color: '#00ff88' }} /> Analysis Results
                </h2>
                <span style={{ color: 'var(--text-muted)', fontSize: '0.9rem' }}>{result.inference_ms}ms</span>
              </div>

              {!result.pose_detected && (
                <div style={{ marginBottom: '20px', padding: '12px', borderRadius: '8px', background: 'rgba(255, 171, 0, 0.1)', color: '#ffab00', fontSize: '0.85rem' }}>
                  ⚠️ Pose detection failed. Fallback mode active. For best results, ensure full body is visible.
                </div>
              )}

              <h3 style={{ fontSize: '1.1rem', color: 'var(--text-muted)', marginBottom: '16px' }}>Body Measurements</h3>
              <div className="grid-measurements">
                {Object.entries(result.measurements).map(([key, val]) => (
                  <div key={key} className="glass-card measurement-item">
                    <div className="measurement-label">{key.replace('_cm', '').replace('_', ' ')}</div>
                    <div className="measurement-value">{val} <span style={{ fontSize: '0.8rem' }}>cm</span></div>
                  </div>
                ))}
              </div>

              <div style={{ marginTop: '40px' }}>
                <h3 style={{ fontSize: '1.1rem', color: 'var(--text-muted)', marginBottom: '16px', display: 'flex', alignItems: 'center', gap: '8px' }}>
                  <Shirt size={20} /> Size Recommendations
                </h3>
                <table className="size-table">
                  <thead>
                    <tr>
                      <th>Brand</th>
                      <th>Size</th>
                    </tr>
                  </thead>
                  <tbody>
                    {Object.entries(result.sizes).map(([brand, size]) => (
                      <tr key={brand}>
                        <td style={{ fontWeight: 600 }}>{brand}</td>
                        <td><span className="size-badge">{size}</span></td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          ) : (
            <div className="glass-card" style={{ padding: '60px', textAlign: 'center', height: '100%', display: 'flex', flexDirection: 'column', justifyContent: 'center', alignItems: 'center' }}>
              <Camera size={64} style={{ color: 'var(--border-card)', marginBottom: '20px' }} />
              <h3 style={{ color: 'var(--text-muted)', fontWeight: 400 }}>Upload an image to see your measurements and size guide</h3>
            </div>
          )}
        </section>
      </div>

      <footer style={{ marginTop: '80px', textAlign: 'center', color: 'var(--text-muted)', fontSize: '0.9rem' }}>
        <p>© 2026 VisionFit AI • Built with React & PyTorch</p>
      </footer>
    </div>
  );
}

export default App;
