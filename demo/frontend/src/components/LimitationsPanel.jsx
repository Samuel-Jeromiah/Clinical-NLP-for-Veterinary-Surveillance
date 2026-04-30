import './LimitationsPanel.css'

const LIMITATIONS = [
  { icon: '⚠️', text: 'Rare classes (Perinatal, Blood disorders) have only 19–33 training examples — F1 scores are lower for these categories.' },
  { icon: '⚠️', text: 'Only 3,801 records from UK SAVSNET practices — model may not generalise to other regions or writing styles.' },
  { icon: '⚠️', text: 'Word importance uses occlusion-based analysis (slow, approximate) — not gradient-based attribution.' },
]

const ETHICS = [
  { icon: '🚫', text: 'Research prototype — NOT for clinical diagnosis. Predictions must be verified by a qualified veterinarian.' },
  { icon: '🌍', text: 'Training data is from UK practices only — performance may degrade on records from other countries or languages.' },
  { icon: '⚖️', text: 'Class imbalance means rare but critical syndromic categories (e.g. perinatal) may still be missed in real-world use.' },
  { icon: '📝', text: 'The veterinary abbreviation dictionary covers only 20 terms — domain-specific shorthand outside this set is unexpanded.' },
]

function LimitationsPanel() {
  return (
    <div className="glass-card lp-card">
      <div className="section-title">
        <span className="icon">⚠️</span> Limitations &amp; Ethical Considerations
      </div>

      <div className="lp-grid">
        {/* Left column */}
        <div className="lp-col">
          <div className="lp-col-heading">Known Limitations</div>
          <ul className="lp-list">
            {LIMITATIONS.map((item, i) => (
              <li key={i} className="lp-item lp-item-warn">
                <span className="lp-item-icon">{item.icon}</span>
                <span className="lp-item-text">{item.text}</span>
              </li>
            ))}
          </ul>
        </div>

        {/* Right column */}
        <div className="lp-col">
          <div className="lp-col-heading">Ethical Considerations</div>
          <ul className="lp-list">
            {ETHICS.map((item, i) => (
              <li key={i} className="lp-item lp-item-ethics">
                <span className="lp-item-icon">{item.icon}</span>
                <span className="lp-item-text">{item.text}</span>
              </li>
            ))}
          </ul>
        </div>
      </div>

      <div className="lp-disclaimer">
        This tool is a CS6140 course project submitted to Northeastern University.
        It is intended for academic evaluation only.
      </div>
    </div>
  )
}

export default LimitationsPanel
