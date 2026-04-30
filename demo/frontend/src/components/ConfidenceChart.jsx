import { useState, useMemo } from 'react'
import './ConfidenceChart.css'

function ConfidenceChart({ scores, threshold }) {
  const [filter, setFilter] = useState('all')
  const [query, setQuery] = useState('')

  const filteredScores = useMemo(() => {
    if (!scores || scores.length === 0) return []
    const q = query.trim().toLowerCase()
    return scores.filter((item) => {
      if (filter === 'predicted' && !item.predicted) return false
      if (q && !item.label.toLowerCase().includes(q)) return false
      return true
    })
  }, [scores, filter, query])

  if (!scores || scores.length === 0) return null

  return (
    <div className="glass-card section-card chart-card fade-in">
      <div className="section-title">
        <span className="icon">📊</span> All Confidence Scores
        <span className="chart-subtitle">18 ICD-11 categories</span>
      </div>

      <div className="chart-toolbar">
        <div className="chart-filter-group" role="group" aria-label="Filter bars">
          <button
            type="button"
            className={`chart-filter-btn ${filter === 'all' ? 'active' : ''}`}
            onClick={() => setFilter('all')}
          >
            All labels
          </button>
          <button
            type="button"
            className={`chart-filter-btn ${filter === 'predicted' ? 'active' : ''}`}
            onClick={() => setFilter('predicted')}
          >
            Above threshold
          </button>
        </div>
        <input
          type="search"
          className="chart-search"
          placeholder="Search label…"
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          aria-label="Filter by label name"
        />
      </div>

      {filteredScores.length === 0 ? (
        <p className="chart-empty">No labels match your filter.</p>
      ) : (
      <div className="chart-container">
        {filteredScores.map((item, i) => {
          const pct = (item.confidence * 100).toFixed(1)
          const isPredicted = item.predicted
          return (
            <div
              key={item.label}
              className={`chart-row ${isPredicted ? 'predicted' : ''}`}
              style={{ animationDelay: `${i * 0.03}s` }}
            >
              <div className="chart-label" title={item.label}>
                {item.label}
              </div>
              <div className="chart-bar-track">
                <div
                  className="chart-bar-fill"
                  style={{
                    width: `${Math.max(item.confidence * 100, 1)}%`,
                    animationDelay: `${i * 0.03 + 0.2}s`,
                  }}
                />
                <div
                  className="chart-threshold-line"
                  style={{ left: `${threshold * 100}%` }}
                />
              </div>
              <div className="chart-value">
                {isPredicted && <span className="chart-predicted-dot" />}
                {pct}%
              </div>
            </div>
          )
        })}
      </div>
      )}

      <div className="chart-legend">
        <span className="legend-item">
          <span className="legend-dot predicted-legend" />
          Above threshold
        </span>
        <span className="legend-item">
          <span className="legend-line" />
          Threshold ({(threshold * 100).toFixed(0)}%)
        </span>
      </div>
    </div>
  )
}

export default ConfidenceChart
