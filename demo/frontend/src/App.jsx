import { useState, useEffect } from 'react'
import './App.css'
import NoteInput from './components/NoteInput'
import PredictionResults from './components/PredictionResults'
import ConfidenceChart from './components/ConfidenceChart'
import WordImportance from './components/WordImportance'
import ModelComparison from './components/ModelComparison'
import LimitationsPanel from './components/LimitationsPanel'

const API_URL = import.meta.env.VITE_API_URL || 'http://localhost:8000'

function App() {
  const [results, setResults] = useState(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState(null)
  const [modelLoaded, setModelLoaded] = useState(null)

  useEffect(() => {
    fetch(`${API_URL}/health`)
      .then(res => res.json())
      .then(data => setModelLoaded(data.model_loaded))
      .catch(() => setModelLoaded(false))
  }, [])

  const handlePredict = async (text, threshold) => {
    setLoading(true)
    setError(null)
    try {
      const res = await fetch(`${API_URL}/predict`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ text, threshold }),
      })
      const data = await res.json()
      if (data.error) {
        setError(data.error)
        setResults(null)
      } else {
        setResults(data)
      }
    } catch {
      setError('Failed to connect to the API. Make sure the backend is running on port 8000.')
      setResults(null)
    } finally {
      setLoading(false)
    }
  }

  return (
    <div className="app">
      <a href="#main-content" className="skip-link">Skip to demo</a>

      {/* ── Hero ── */}
      <header className="hero">
        <div className={`hero-badge stagger-1 ${modelLoaded === false ? 'demo-mode' : ''}`}>
          <span className="dot" />
          {modelLoaded === null
            ? 'Connecting...'
            : modelLoaded
              ? 'PetBERT Model Active · Macro F1 0.8215'
              : 'Demo Mode — Simulated Predictions'}
        </div>
        <h1 className="stagger-2">PetEVAL Syndromic Classifier</h1>
        <p className="hero-subtitle stagger-3">
          Fine-tuned PetBERT model predicting ICD-11 syndromic disease categories
          from free-text veterinary consultation notes
        </p>

        {/* Phase 1 — upgraded hero stats */}
        <ul className="hero-stats stagger-4" aria-label="Key results">
          <li>
            <span className="hero-stat-value">0.8215</span>
            <span className="hero-stat-label">Macro F1 · Test Set</span>
          </li>
          <li>
            <span className="hero-stat-value">+26.7pp</span>
            <span className="hero-stat-label">vs best classical baseline</span>
          </li>
          <li>
            <span className="hero-stat-value">3,801</span>
            <span className="hero-stat-label">Clinical records</span>
          </li>
        </ul>

        <div className="hero-links stagger-5">
          <a href="https://huggingface.co/datasets/SAVSNET/PetEVAL" target="_blank" rel="noopener">
            📦 Dataset
          </a>
          <a href="https://huggingface.co/SAVSNET/PetBERT" target="_blank" rel="noopener">
            🤗 PetBERT
          </a>
        </div>
      </header>

      {/* Demo mode banner */}
      {modelLoaded === false && (
        <div className="demo-banner fade-in">
          <span className="icon">⚠️</span>
          <span>
            <strong>Demo mode</strong> — Model checkpoint not found. Predictions are simulated.
            Download the checkpoint and place it in <code>models/petbert_checkpoint</code>.
          </span>
        </div>
      )}

      <main id="main-content" className="main-content" tabIndex={-1}>

        {/* Main grid: Input + Predictions */}
        <div className="main-grid">
          <NoteInput onPredict={handlePredict} loading={loading} />
          <PredictionResults results={results} loading={loading} error={error} />
        </div>

        {/* Confidence chart + Word importance — shown after prediction */}
        {results && (
          <div className="main-grid fade-in">
            <ConfidenceChart scores={results.all_scores} threshold={results.threshold} />
            <WordImportance
              words={results.word_importance}
              topLabel={results.predicted_labels.length > 0 ? results.predicted_labels[0].label : null}
            />
          </div>
        )}

        {/* Phase 4 — Dataset Stats */}
        <div className="glass-card how-it-works fade-in" style={{ marginTop: 0 }}>
          <div className="section-title">
            <span className="icon">📋</span> Dataset Overview
          </div>
          <div className="steps-grid">
            <div className="step-item">
              <div className="step-number">📂</div>
              <div className="step-text">
                <strong>4,999 → 3,801 Records</strong>
                Raw PetEVAL records filtered to those with at least one ICD-11 label
                <span className="step-example">1,198 removed (empty labels)</span>
              </div>
            </div>
            <div className="step-item">
              <div className="step-number">🏷️</div>
              <div className="step-text">
                <strong>18 ICD-11 Labels</strong>
                Multi-label classification — one note can belong to multiple categories
                <span className="step-example">Severe imbalance: 50:1 ratio</span>
              </div>
            </div>
            <div className="step-item">
              <div className="step-number">✂️</div>
              <div className="step-text">
                <strong>70 / 15 / 15 Split</strong>
                Iterative stratification ensures rare labels appear in all splits
                <span className="step-example">Train 2,639 · Val 585 · Test 577</span>
              </div>
            </div>
            <div className="step-item">
              <div className="step-number">⚖️</div>
              <div className="step-text">
                <strong>Class Weights Applied</strong>
                Rare classes penalised more heavily during transformer training
                <span className="step-example">Weights range: 1.43 → 69.45</span>
              </div>
            </div>
          </div>
        </div>

        {/* How it works — enhanced with examples */}
        <div className="glass-card how-it-works fade-in" style={{ marginTop: 0 }}>
          <div className="section-title">
            <span className="icon">💡</span> How It Works
          </div>
          <div className="steps-grid">
            <div className="step-item">
              <div className="step-number">1</div>
              <div className="step-text">
                <strong>Abbreviation Expansion</strong>
                20 veterinary shorthands expanded using whole-word regex matching
                <span className="step-example">v+ → vomiting · BAR → bright alert responsive</span>
              </div>
            </div>
            <div className="step-item">
              <div className="step-number">2</div>
              <div className="step-text">
                <strong>Tokenisation</strong>
                Text split into wordpieces and passed through fine-tuned PetBERT (110M params)
                <span className="step-example">Max 512 tokens · [CLS] pooling</span>
              </div>
            </div>
            <div className="step-item">
              <div className="step-number">3</div>
              <div className="step-text">
                <strong>Sigmoid Activation</strong>
                18 independent probabilities — each label predicted separately
                <span className="step-example">BCEWithLogitsLoss + class weights</span>
              </div>
            </div>
            <div className="step-item">
              <div className="step-number">4</div>
              <div className="step-text">
                <strong>Thresholding</strong>
                Labels above your chosen threshold returned as predictions
                <span className="step-example">Default 0.50 · adjustable 0.10–0.90</span>
              </div>
            </div>
          </div>
        </div>

        {/* Phase 2 — Model Comparison Dashboard */}
        <ModelComparison />

        {/* Phase 3 — Limitations & Ethics */}
        <LimitationsPanel />

      </main>

      <footer className="footer">
        PetEVAL Veterinary Syndromic Classifier · CS6140 Final Project · Northeastern University ·{' '}
        <a href="https://huggingface.co/SAVSNET/PetBERT" target="_blank" rel="noopener">
          Powered by PetBERT
        </a>
      </footer>
    </div>
  )
}

export default App
