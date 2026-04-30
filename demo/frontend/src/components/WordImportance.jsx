import './WordImportance.css'

function WordImportance({ words, topLabel }) {
  if (!words || words.length === 0) {
    return (
      <div className="glass-card section-card importance-card">
        <div className="section-title">
          <span className="icon">🔍</span> Word Importance
        </div>
        <div className="importance-empty">
          <p>Word importance analysis will appear here after prediction.</p>
          <p className="importance-hint">
            Uses occlusion-based analysis — removes each word and measures
            the change in top prediction confidence.
          </p>
        </div>
      </div>
    )
  }

  const maxImportance = Math.max(...words.map((w) => Math.abs(w.importance)), 0.01)

  return (
    <div className="glass-card section-card importance-card fade-in">
      <div className="section-title">
        <span className="icon">🔍</span> Word Importance
      </div>

      {topLabel && (
        <div className="importance-context">
          Most influential words for: <strong>{topLabel}</strong>
        </div>
      )}

      <div className="importance-list">
        {words.map((item, i) => {
          const isPositive = item.importance >= 0
          const barWidth = (Math.abs(item.importance) / maxImportance) * 100
          return (
            <div
              key={i}
              className={`importance-row ${isPositive ? 'positive' : 'negative'}`}
              style={{ animationDelay: `${i * 0.1}s` }}
            >
              <code className="importance-word">{item.word}</code>
              <div className="importance-bar-track">
                <div
                  className="importance-bar-fill"
                  style={{
                    width: `${barWidth}%`,
                    animationDelay: `${i * 0.1 + 0.2}s`,
                  }}
                />
              </div>
              <span className="importance-value">
                {isPositive ? '+' : '−'}
                {(Math.abs(item.importance) * 100).toFixed(1)}%
              </span>
            </div>
          )
        })}
      </div>

      <div className="importance-footer">
        <span className="importance-legend positive">
          <span className="legend-swatch positive-swatch" />
          Increases confidence
        </span>
        <span className="importance-legend negative">
          <span className="legend-swatch negative-swatch" />
          Decreases confidence
        </span>
      </div>
    </div>
  )
}

export default WordImportance
