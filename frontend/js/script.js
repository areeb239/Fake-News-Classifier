const API = window.NEWSLENS_API || 'http://127.0.0.1:8000';
const text = document.getElementById('newsText');
const status = document.getElementById('status');
const result = document.getElementById('result');
const button = document.getElementById('analyzeButton');
const percent = value => `${(value * 100).toFixed(1)}%`;
const setStatus = (message, error = false) => { status.textContent = message; status.className = error ? 'status error' : 'status'; };

text.addEventListener('input', () => { document.getElementById('counter').textContent = `${text.value.length.toLocaleString()} / 20,000 characters`; });
const examples = {
  council: 'In a fictional town, the council met on Tuesday to review a proposed bus timetable. Members discussed costs, public comments, and a vote scheduled for the following month.',
  garden: 'A fictional neighborhood group announced plans for a shared garden this spring. Volunteers described the planting schedule and invited residents to attend an open planning meeting next week.'
};
document.querySelectorAll('.example').forEach(item => item.addEventListener('click', () => { text.value = examples[item.dataset.example]; text.dispatchEvent(new Event('input')); result.hidden = true; setStatus('Fictional demo text loaded. Its model label is not a factual verdict.'); text.focus(); }));
document.getElementById('clearButton').addEventListener('click', () => { text.value = ''; text.dispatchEvent(new Event('input')); result.hidden = true; setStatus(''); text.focus(); });
button.addEventListener('click', async () => {
  const article = text.value.trim();
  if (article.length < 50 || article.split(/\s+/).length < 8) { setStatus('Please enter at least 50 characters and eight words.', true); return; }
  button.disabled = true; result.hidden = true; setStatus('Analyzing text… The server may take a moment to wake up.');
  const controller = new AbortController(); const timeout = setTimeout(() => controller.abort(), 90000);
  try {
    const response = await fetch(`${API}/predict`, {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({text:article}), signal:controller.signal});
    const data = await response.json();
    if (!response.ok) throw new Error(response.status === 503 ? 'Model temporarily unavailable. Please retry shortly.' : response.status === 429 ? data.detail : 'Could not analyze this text. Please check your input and try again.');
    result.className = `result ${data.label.toLowerCase()}`;
    document.getElementById('resultLabel').textContent = `${data.label} pattern`;
    document.getElementById('resultNote').textContent = data.disclaimer;
    document.getElementById('resultModel').textContent = `Model: ${data.model}`;
    result.hidden = false; setStatus('Analysis complete.');
  } catch (error) { setStatus(error.name === 'AbortError' ? 'The request timed out. The server may be waking up; please try again.' : error.message === 'Failed to fetch' ? 'Cannot reach the API. Check your connection and try again.' : error.message, true); }
  finally { clearTimeout(timeout); button.disabled = false; }
});

async function loadMetrics() {
  const state = document.getElementById('metricState');
  try {
    const response = await fetch(`${API}/metrics`);
    if (!response.ok) throw new Error('Metrics unavailable');
    const data = await response.json();
    const external = Boolean(data.external_test);
    const selected = external ? data.external_test : data.selected_metrics;
    const metricKeys = external ? {accuracy:'accuracy',precision:'precision_macro',recall:'recall_macro',f1:'f1_macro'} : {accuracy:'test_accuracy',precision:'test_precision_macro',recall:'test_recall_macro',f1:'test_f1_macro'};
    for (const [id, key] of Object.entries(metricKeys)) document.getElementById(id).textContent = percent(selected[key]);
    if (external) {
      document.getElementById('performanceIntro').textContent = 'Scores below come from a small, source-linked external test of recent claims. They are not a guarantee for new articles.';
      document.getElementById('comparisonTitle').textContent = 'Model comparison · external validation';
    }
    const comparison = document.getElementById('comparison'); comparison.replaceChildren();
    for (const item of data.comparison) {
      const row = document.createElement('div'); row.className = 'comparison-row';
      const name = document.createElement('span'); name.textContent = item.model;
      const score = external ? item.validation.f1_macro : item.test_f1_macro;
      const track = document.createElement('div'); track.className = 'track'; const fill = document.createElement('div'); fill.className = 'fill'; fill.style.width = percent(score); track.append(fill);
      const value = document.createElement('strong'); value.textContent = percent(score);
      row.append(name,track,value); comparison.append(row);
    }
    const matrix = document.getElementById('matrix'); matrix.className = 'matrix'; matrix.replaceChildren();
    const cells = external ? data.external_test.confusion_matrix : data.confusion_matrix;
    for (const cell of ['', 'Pred Fake', 'Pred Real', 'Actual Fake', ...cells[0], 'Actual Real', ...cells[1]]) { const span = document.createElement('span'); span.textContent = cell; if (typeof cell === 'string') span.className = 'axis'; matrix.append(span); }
    document.getElementById('evaluationNote').textContent = external
      ? `Selected: ${data.selected_model}. External test: ${data.external_test_size} short claims from separate topics; comparison bars use the external validation set. The text model cannot verify facts or image provenance.`
      : `Selected: ${data.selected_model}. Evaluated on ${data.test_size.toLocaleString()} held-out articles. These scores reflect this dataset, not real-world fact-checking accuracy.`;
    state.hidden = true; document.getElementById('metricContent').hidden = false;
  } catch { state.textContent = 'Performance data is temporarily unavailable. Please retry when the API is online.'; }
}
loadMetrics();
