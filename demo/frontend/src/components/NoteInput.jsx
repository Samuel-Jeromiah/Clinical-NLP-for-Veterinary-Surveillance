import { useState } from 'react'
import './NoteInput.css'

const EXAMPLE_NOTES = [
  {
    title: 'GI symptoms',
    text: 'Patient presented with v+, d+. BAR on exam. TPR normal. Hx of GE. Tx: BID fluids.',
  },
  {
    title: 'Skin lesion',
    text: 'Dog with skin lesion on dorsum, pruritic, erythematous. NAD elsewhere. Suspected pyoderma.',
  },
  {
    title: 'Respiratory',
    text: 'Cat showing SOB, auscultation reveals crackles bilaterally. BCS 3/9. PU/PD reported.',
  },
  {
    title: 'Musculoskeletal',
    text: 'Lameness left forelimb. Radiograph shows joint effusion. BCS 5/9. MM pink, CRT <2s.',
  },
  {
    title: 'Ocular',
    text: 'Ocular discharge, conjunctivitis OS. TPR normal. BAR. Topical treatment prescribed.',
  },
]

function NoteInput({ onPredict, loading }) {
  const [text, setText] = useState('')
  const [threshold, setThreshold] = useState(0.5)

  const handleSubmit = () => {
    if (text.trim()) {
      onPredict(text, threshold)
    }
  }

  const handleKeyDown = (e) => {
    if (e.key === 'Enter' && (e.metaKey || e.ctrlKey)) {
      handleSubmit()
    }
  }

  const charCount = text.length
  const maxChars = 8000

  return (
    <div className="glass-card section-card input-card">
      <div className="section-title">
        <span className="icon">📝</span> Consultation Note
      </div>

      <textarea
        className="note-textarea"
        value={text}
        onChange={(e) => setText(e.target.value.slice(0, maxChars))}
        onKeyDown={handleKeyDown}
        placeholder={"Enter free-text veterinary consultation notes here...\n\nAbbreviations like BAR, NAD, v+, d+, TPR are automatically expanded."}
        rows={8}
        spellCheck={false}
        aria-label="Veterinary consultation note"
      />
      <div className="textarea-meta">
        <span
          className={`char-count ${charCount > maxChars * 0.9 ? 'char-count-warn' : ''}`}
        >
          {charCount.toLocaleString()} / {maxChars.toLocaleString()}
        </span>
        <button
          type="button"
          className="btn-clear"
          onClick={() => setText('')}
          disabled={!text}
        >
          Clear
        </button>
      </div>

      <div className="threshold-section">
        <div className="threshold-header">
          <label className="threshold-label">Prediction Threshold</label>
          <span className="threshold-value">{threshold.toFixed(2)}</span>
        </div>
        <input
          type="range"
          className="threshold-slider"
          min="0.1"
          max="0.9"
          step="0.05"
          value={threshold}
          onChange={(e) => setThreshold(parseFloat(e.target.value))}
        />
        <div className="threshold-range">
          <span>0.10</span>
          <span>0.90</span>
        </div>
      </div>

      <button
        className={`btn-primary predict-btn ${loading ? 'loading' : ''}`}
        onClick={handleSubmit}
        disabled={loading || !text.trim()}
      >
        {loading ? (
          <>
            <div className="spinner" />
            Analyzing...
          </>
        ) : (
          <>Predict syndromes</>
        )}
      </button>
      <p className="keyboard-hint">
        <kbd className="kbd">⌘</kbd>
        <kbd className="kbd">Enter</kbd>
        <span className="keyboard-hint-alt">
          {' '}
          / <kbd className="kbd">Ctrl</kbd>
          <kbd className="kbd">Enter</kbd>
        </span>
        {' — '}run prediction
      </p>

      <div className="examples-section">
        <div className="examples-label">Try an example</div>
        <div className="examples-list">
          {EXAMPLE_NOTES.map((ex, i) => (
            <button
              key={i}
              className="example-chip"
              onClick={() => setText(ex.text)}
            >
              {ex.title}
            </button>
          ))}
        </div>
      </div>
    </div>
  )
}

export default NoteInput
