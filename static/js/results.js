/**
 * static/js/results.js
 * Results dashboard: fetches analysis JSON and populates all UI components.
 */

async function loadResults(analysisId) {
  const res = await fetch(`/api/result/${analysisId}`);
  if (res.status === 202) {
    // Still pending — poll
    setTimeout(() => loadResults(analysisId), 1500);
    return;
  }

  const data = await res.json();

  if (data.error) {
    document.getElementById('loading-state').innerHTML =
      `<div style="color:var(--red);font-family:var(--mono);font-size:0.85rem;">
         ❌ Analysis failed: ${data.error}
         <br/><a href="/" style="color:var(--cyan);margin-top:1rem;display:block;">Try again</a>
       </div>`;
    return;
  }

  document.getElementById('loading-state').style.display = 'none';
  document.getElementById('results-content').style.display = 'block';

  populateHeader(data, analysisId);
  populateGauge(data.fusion);
  populateComponents(data.fusion);
  populateClassifier(data.classifier);
  populateVisuals(data);
  populateAttribution(data.attribution);
  populateVideo(data);
  populateEXIF(data.exif);

  if (data.elapsed_s) {
    document.getElementById('elapsed-time').textContent = data.elapsed_s;
  }
}

/* ── Header ─────────────────────────────────────────────────────────── */
function populateHeader(data, analysisId) {
  const filePath = data.file_path || '';
  const fileName = filePath.split(/[\\/]/).pop() || 'Unknown file';
  document.getElementById('result-file').textContent = fileName;

  const reportUrl  = `/view-report/${analysisId}`;
  const downloadUrl = `/report/${analysisId}`;
  document.getElementById('btn-view-report').href     = reportUrl;
  document.getElementById('btn-download-report').href = downloadUrl;
}

/* ── Gauge Ring ─────────────────────────────────────────────────────── */
function populateGauge(fusion) {
  if (!fusion) return;
  const score    = fusion.authenticity_score || 50;
  const color    = scoreColor(score);
  const circumf  = 2 * Math.PI * 65;  // r=65
  const offset   = circumf * (1 - score / 100);

  const ring = document.getElementById('gauge-ring');
  ring.style.stroke           = color;
  ring.style.strokeDashoffset = offset;

  const valEl = document.getElementById('gauge-value');
  valEl.textContent = Math.round(score);
  valEl.style.color = color;

  // Verdict badge
  const badge     = document.getElementById('verdict-badge');
  const verdictMap = {
    'LIKELY_AUTHENTIC': { text: '✅ LIKELY AUTHENTIC', cls: 'badge-green' },
    'SUSPICIOUS':       { text: '⚠️ SUSPICIOUS',       cls: 'badge-orange' },
    'LIKELY_FAKE':      { text: '🚨 LIKELY FAKE',       cls: 'badge-red' },
  };
  const v = verdictMap[fusion.verdict_label] || { text: fusion.verdict_label, cls: 'badge-orange' };
  badge.textContent = v.text;
  badge.className   = `verdict-badge ${v.cls}`;

  // Reasoning
  const reasonEl = document.getElementById('reasoning-text');
  if (reasonEl) reasonEl.textContent = fusion.reasoning || '';
}

function scoreColor(score) {
  if (score >= 61) return '#32d74b';
  if (score >= 31) return '#ff9f0a';
  return '#ff2d55';
}

/* ── Classifier Label + Prob bars ───────────────────────────────────── */
function populateClassifier(cls) {
  if (!cls) return;
  const el = document.getElementById('classifier-label');
  if (el) {
    const color = cls.label === 'REAL' ? 'var(--green)' : 'var(--red)';
    el.innerHTML = `Classification: <span style="color:${color}">${cls.label}</span> &nbsp;<span style="font-size:0.75rem;color:var(--muted);">(${(cls.confidence * 100).toFixed(1)}% confidence)</span>`;
  }

  const barsEl = document.getElementById('prob-bars');
  if (!barsEl || !cls.probabilities) return;

  const clsDefs = [
    { key: 'REAL',         cls: 'prob-real',  label: 'REAL' },
    { key: 'AI_GENERATED', cls: 'prob-ai',    label: 'AI GENERATED' },
    { key: 'MANIPULATED',  cls: 'prob-manip', label: 'MANIPULATED' },
  ];

  barsEl.innerHTML = clsDefs.map(def => {
    const p = (cls.probabilities[def.key] || 0) * 100;
    return `
      <div class="prob-row">
        <div class="prob-header"><span>${def.label}</span><span>${p.toFixed(1)}%</span></div>
        <div class="prob-bar-bg">
          <div class="prob-bar-inner ${def.cls}" style="width:${p}%"></div>
        </div>
      </div>`;
  }).join('');
}

/* ── Component Scores ───────────────────────────────────────────────── */
function populateComponents(fusion) {
  if (!fusion || !fusion.component_scores) return;
  const grid = document.getElementById('comp-grid');
  const labels = {
    classifier:   'Classifier',
    localization: 'ELA Mask',
    attribution:  'Attribution',
    temporal:     'Temporal',
    exif:         'EXIF',
  };
  grid.innerHTML = Object.entries(fusion.component_scores)
    .filter(([, v]) => v !== 50 || fusion.weights_used?.[Object.keys(labels).find(k => k)] > 0)
    .map(([key, score]) => {
      const color = scoreColor(score);
      return `
        <div class="comp-card">
          <div class="comp-score" style="color:${color}">${Math.round(score)}</div>
          <div class="comp-label">${labels[key] || key}</div>
        </div>`;
    }).join('');
}

/* ── Visual Evidence ────────────────────────────────────────────────── */
function populateVisuals(data) {
  const grid = document.getElementById('img-grid');
  let cards = '';

  if (data.gradcam?.overlay_b64) {
    cards += imgCard(data.gradcam.overlay_b64, 'GRAD-CAM++ — Classifier Focus');
  }
  if (data.localization?.overlay_b64) {
    cards += imgCard(data.localization.overlay_b64, 'ELA HEATMAP — Tampered Regions');
  }
  if (data.attribution?.tsne_info?.tsne_plot_b64) {
    cards += imgCard(data.attribution.tsne_info.tsne_plot_b64, 't-SNE FINGERPRINT SPACE');
  }

  grid.innerHTML = cards || '<div style="color:var(--muted);font-size:0.82rem;">Visual evidence not available (demo mode with random weights).</div>';
}

function imgCard(src, caption) {
  return `
    <div class="img-card">
      <img src="${src}" alt="${caption}" loading="lazy"/>
      <div class="img-caption">${caption}</div>
    </div>`;
}

/* ── Attribution ────────────────────────────────────────────────────── */
function populateAttribution(attr) {
  if (!attr) return;
  const card = document.getElementById('attr-card');
  card.style.display = 'block';

  const resultEl = document.getElementById('attr-result');
  const conf = ((attr.confidence || 0) * 100).toFixed(1);
  resultEl.innerHTML = `Attributed to: <span style="color:var(--cyan)">${attr.attributed_to || 'Unknown'}</span> &nbsp; <span style="color:var(--muted);font-size:0.75rem;">(${conf}% confidence)</span>`;

  const barsEl = document.getElementById('attr-bars');
  if (attr.class_probs) {
    barsEl.innerHTML = Object.entries(attr.class_probs)
      .sort(([,a],[,b]) => b - a)
      .map(([gen, prob]) => {
        const p = (prob * 100).toFixed(1);
        return `
          <div class="attr-row">
            <div class="attr-name">${gen}</div>
            <div class="attr-bg"><div class="attr-fill" style="width:${p}%"></div></div>
            <div class="attr-pct">${p}%</div>
          </div>`;
      }).join('');
  }

  if (attr.tsne_info?.tsne_plot_b64) {
    document.getElementById('tsne-plot').innerHTML =
      `<img src="${attr.tsne_info.tsne_plot_b64}" alt="t-SNE plot" style="width:100%;max-width:600px;border-radius:8px;border:1px solid var(--border2);" />`;
  }
}

/* ── Video Timeline ─────────────────────────────────────────────────── */
function populateVideo(data) {
  if (!data.is_video || !data.temporal) return;
  const card = document.getElementById('video-card');
  card.style.display = 'block';

  const t = data.temporal;
  const fp = ((t.fake_probability || 0.5) * 100).toFixed(1);
  const flagged = (t.flagged_timestamps || []).map(ts => `${ts}s`).join(', ') || 'None';
  const nFrames = t.num_frames || 0;
  const verdictColor = t.verdict === 'REAL' ? 'var(--green)' : 'var(--red)';

  document.getElementById('video-stats').innerHTML = `
    Video verdict: <strong style="color:${verdictColor}">${t.verdict || '?'}</strong> &nbsp;|&nbsp;
    Fake probability: <strong>${fp}%</strong> &nbsp;|&nbsp;
    Frames analyzed: <strong>${nFrames}</strong> &nbsp;|&nbsp;
    Suspicious timestamps: <span style="color:var(--red)">${flagged}</span>
  `;

  if (t.timeline_b64) {
    document.getElementById('timeline-img').innerHTML =
      `<img src="${t.timeline_b64}" alt="Timeline" style="width:100%;border-radius:8px;border:1px solid var(--border2);" />`;
  }
}

/* ── EXIF ────────────────────────────────────────────────────────────── */
function populateEXIF(exif) {
  if (!exif) return;
  const card = document.getElementById('exif-card');
  card.style.display = 'block';

  const summaryEl = document.getElementById('exif-summary');
  summaryEl.textContent = exif.summary || '';

  const anomaliesEl = document.getElementById('exif-anomalies');
  const anomalies   = exif.anomalies || [];

  if (!anomalies.length) {
    anomaliesEl.innerHTML = `<div class="anom-ok" style="font-family:var(--mono);font-size:0.8rem;">✓ No EXIF anomalies detected</div>`;
    return;
  }

  const sevClass = { HIGH: 'anom-high', MEDIUM: 'anom-medium', LOW: 'anom-low' };
  const rows = anomalies.map(a => {
    const cls = sevClass[a.severity] || '';
    return `
      <tr>
        <td class="${cls}">${a.field}</td>
        <td class="${cls}">${a.severity}</td>
        <td>${a.description}</td>
        <td style="font-family:monospace;font-size:0.72rem;">${String(a.value || '').slice(0, 60)}</td>
      </tr>`;
  }).join('');

  anomaliesEl.innerHTML = `
    <table class="exif-table">
      <thead><tr><th>Field</th><th>Severity</th><th>Description</th><th>Value</th></tr></thead>
      <tbody>${rows}</tbody>
    </table>`;
}
