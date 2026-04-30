import './ModelComparison.css'

const MODELS = [
  { name: 'TF-IDF + Logistic Regression', type: 'Classical',   macroF1: 0.5544, secondaryF1: 0.7210, secondaryKind: 'micro'    },
  { name: 'TF-IDF + LinearSVC',           type: 'Classical',   macroF1: 0.5269, secondaryF1: 0.7254, secondaryKind: 'micro'    },
  { name: 'DistilBERT',                   type: 'Transformer', macroF1: 0.6880, secondaryF1: 0.7534, secondaryKind: 'weighted' },
  { name: 'BioBERT',                      type: 'Transformer', macroF1: 0.7108, secondaryF1: 0.7808, secondaryKind: 'weighted' },
  { name: 'PetBERT',                      type: 'Transformer', macroF1: 0.8215, secondaryF1: 0.8655, secondaryKind: 'weighted', best: true },
]

const MAX_F1 = 1.0

function ModelComparison() {
  return (
    <div className="glass-card mc-card">
      <div className="section-title">
        <span className="icon">🏆</span> Model Comparison — Task 1A Test Set
      </div>

      <div className="mc-grid">
        {/* Left: leaderboard table */}
        <div className="mc-table-wrap">
          <table className="mc-table">
            <thead>
              <tr>
                <th>Model</th>
                <th>Type</th>
                <th>Macro F1</th>
                <th>Secondary F1<sup>†</sup></th>
              </tr>
            </thead>
            <tbody>
              {MODELS.map((m) => (
                <tr key={m.name} className={m.best ? 'mc-row-best' : m.type === 'Transformer' ? 'mc-row-transformer' : ''}>
                  <td>
                    {m.name}
                    {m.best && <span className="mc-best-badge">★ Live Demo</span>}
                  </td>
                  <td><span className={`mc-type-badge ${m.type.toLowerCase()}`}>{m.type}</span></td>
                  <td className="mc-f1">{m.macroF1.toFixed(4)}</td>
                  <td className="mc-f1">
                    {m.secondaryF1.toFixed(4)}
                    <span className="mc-f1-kind"> ({m.secondaryKind})</span>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
          <div className="mc-table-note">
            <sup>†</sup> Sparse baselines log micro-F1; transformer runs log weighted-F1.
            Macro F1 is the primary, directly-comparable metric.
          </div>
        </div>

        {/* Right: bar chart */}
        <div className="mc-chart">
          <div className="mc-chart-title">Macro F1 — Test Set</div>
          {MODELS.map((m) => (
            <div key={m.name} className="mc-bar-row">
              <div className="mc-bar-label" title={m.name}>
                {m.name.length > 22 ? m.name.slice(0, 22) + '…' : m.name}
              </div>
              <div className="mc-bar-track">
                <div
                  className={`mc-bar-fill ${m.best ? 'mc-bar-best' : m.type === 'Transformer' ? 'mc-bar-transformer' : 'mc-bar-classical'}`}
                  style={{ width: `${(m.macroF1 / MAX_F1) * 100}%` }}
                />
              </div>
              <div className="mc-bar-value">{m.macroF1.toFixed(4)}</div>
            </div>
          ))}
        </div>
      </div>

      {/* Callout */}
      <div className="mc-callout">
        <span className="mc-callout-icon">💡</span>
        <p>
          <strong>Domain-specific pretraining matters:</strong> PetBERT — pre-trained on SAVSNET
          veterinary records — outperforms general-domain DistilBERT by <strong>+13.4 pp</strong> and
          the best classical baseline (Logistic Regression) by <strong>+26.7 pp</strong> in Macro F1.
          This confirms that vocabulary and writing style alignment with the target domain is more
          important than raw model size.
        </p>
      </div>
    </div>
  )
}

export default ModelComparison
