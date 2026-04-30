import './PredictionResults.css'

function PredictionResults({ results, loading, error }) {
  if (loading) {
    return (
      <div className="glass-card section-card results-card">
        <div className="section-title">
          <span className="icon">🎯</span> Predictions
        </div>
        <div className="results-loading">
          <div className="results-spinner" />
          <span>Analyzing consultation note...</span>
        </div>
      </div>
    )
  }

  if (error) {
    return (
      <div className="glass-card section-card results-card">
        <div className="section-title">
          <span className="icon">🎯</span> Predictions
        </div>
        <div className="results-error">
          <span className="error-icon">⚠️</span>
          <span>{error}</span>
        </div>
      </div>
    )
  }

  if (!results) {
    return (
      <div className="glass-card section-card results-card">
        <div className="section-title">
          <span className="icon">🎯</span> Predictions
        </div>
        <div className="results-empty">
          <div className="empty-icon">🩺</div>
          <p>Enter a veterinary consultation note and click <strong>Predict</strong> to see syndromic classifications.</p>
          <p className="empty-hint">Try one of the example notes to get started!</p>
        </div>
      </div>
    )
  }

  const { predicted_labels, preprocessed_text } = results

  return (
    <div className="glass-card section-card results-card fade-in">
      <div className="section-title">
        <span className="icon">🎯</span> Predictions
        <span className="results-count">{predicted_labels.length} found</span>
      </div>

      {predicted_labels.length > 0 ? (
        <div className="predictions-list">
          {predicted_labels.map((pred, i) => (
            <div
              key={pred.label}
              className="prediction-pill"
              style={{ animationDelay: `${i * 0.08}s` }}
            >
              <div className="pill-content">
                <span className="pill-check">✓</span>
                <span className="pill-label">{pred.label}</span>
              </div>
              <span className="pill-confidence">
                {(pred.confidence * 100).toFixed(1)}%
              </span>
            </div>
          ))}
        </div>
      ) : (
        <div className="results-none">
          No syndromic category predicted above threshold.
          <br />
          <span className="results-none-hint">
            Try lowering the threshold or check the note content.
          </span>
        </div>
      )}

      {preprocessed_text && (
        <details className="preprocessed-details">
          <summary className="preprocessed-summary">
            Preprocessed text
            <span className="preprocessed-summary-hint">abbreviations expanded</span>
          </summary>
          <div className="preprocessed-text">{preprocessed_text}</div>
        </details>
      )}
    </div>
  )
}

export default PredictionResults
