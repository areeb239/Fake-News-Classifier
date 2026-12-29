const API = window.NEWSLENS_API || 'http://127.0.0.1:8000';
const editor = document.getElementById('newsText');
const status = document.getElementById('status');
const result = document.getElementById('result');
const analyzeButton = document.getElementById('analyzeButton');
const exampleButtons = document.querySelectorAll('[data-example]');
const percent = value => `${(value * 100).toFixed(1)}%`;

function setStatus(message, mode = '') {
  status.textContent = message;
  status.className = mode ? `status ${mode}` : 'status';
}

function updateCounter() {
  document.getElementById('counter').textContent = `${editor.value.length.toLocaleString()} / 20,000`;
}

editor.addEventListener('input', updateCounter);

document.getElementById('clearButton').addEventListener('click', () => {
  editor.value = '';
  updateCounter();
  result.hidden = true;
  setStatus('');
  editor.focus();
});

async function loadExamples() {
  try {
    const response = await fetch('examples.json');
    if (!response.ok) throw new Error('Examples unavailable');
    const examples = await response.json();
    exampleButtons.forEach(button => button.addEventListener('click', () => {
      const sample = examples[button.dataset.example];
      if (typeof sample !== 'string') return;
      editor.value = sample;
      updateCounter();
      result.hidden = true;
      setStatus('Example loaded. Choose Analyze text to run the model.');
      editor.scrollIntoView({ behavior: 'smooth', block: 'center' });
      editor.focus({ preventScroll: true });
    }));
  } catch {
    exampleButtons.forEach(button => { button.disabled = true; });
    setStatus('Examples could not be loaded. You can still paste your own text.', 'error');
  }
}
loadExamples();

analyzeButton.addEventListener('click', async () => {
  const article = editor.value.trim();
  if (article.length < 50 || article.split(/\s+/).length < 8) {
    setStatus('Enter at least 50 characters and 8 words.', 'error');
    editor.focus();
    return;
  }

  analyzeButton.disabled = true;
  analyzeButton.textContent = 'Analyzing…';
  result.hidden = true;
  setStatus('Sending text to the model…', 'loading');
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), 90000);

  try {
    const response = await fetch(`${API}/predict`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ text: article }),
      signal: controller.signal
    });
    const data = await response.json();
    if (!response.ok) {
      if (response.status === 429) throw new Error('Too many requests. Try again in a minute.');
      if (response.status === 503) throw new Error('The model is temporarily unavailable. Try again shortly.');
      throw new Error('The text could not be analyzed. Check your input and try again.');
    }

    result.className = `result ${data.label.toLowerCase().replace('likely ', '')}`;
    document.getElementById('resultLabel').textContent =
      data.label.startsWith('Likely ') || data.label === 'Uncertain' ? data.label : `${data.label} pattern`;
    document.getElementById('resultNote').textContent =
      data.reason ? `${data.reason} ${data.disclaimer}` : data.disclaimer;
    document.getElementById('resultModel').textContent = `Model: ${data.model}`;
    result.hidden = false;
    setStatus('Analysis complete.');
  } catch (error) {
    const message = error.name === 'AbortError'
      ? 'The request timed out. The server may be waking up; try again.'
      : error.message === 'Failed to fetch'
        ? 'The API could not be reached. Check your connection and try again.'
        : error.message;
    setStatus(message, 'error');
  } finally {
    clearTimeout(timeout);
    analyzeButton.disabled = false;
    analyzeButton.textContent = 'Analyze text';
  }
});

async function loadMetrics() {
  const state = document.getElementById('metricState');
  try {
    const response = await fetch(`${API}/metrics`);
    if (!response.ok) throw new Error('Metrics unavailable');
    const data = await response.json();
    const external = Boolean(data.external_test);
    const selected = external ? data.external_test : data.selected_metrics;
    const keys = external
      ? { accuracy: 'accuracy', precision: 'precision_macro', recall: 'recall_macro', f1: 'f1_macro' }
      : { accuracy: 'test_accuracy', precision: 'test_precision_macro', recall: 'test_recall_macro', f1: 'test_f1_macro' };

    for (const [id, key] of Object.entries(keys)) {
      document.getElementById(id).textContent = percent(selected[key]);
    }

    const internal = document.getElementById('internalPanel');
    if (data.internal_test) {
      document.getElementById('internalSummary').textContent =
        `${data.isot_test_size.toLocaleString()} held-out ISOT articles: ${percent(data.internal_test.accuracy)} accuracy and ${percent(data.internal_test.f1_macro)} macro F1. This source-matched score does not describe new publishers or events.`;
      internal.hidden = false;
    }

    const comparison = document.getElementById('comparison');
    comparison.replaceChildren();
    for (const item of data.comparison) {
      const row = document.createElement('div');
      row.className = 'comparison-row';
      const name = document.createElement('span');
      name.textContent = item.model;
      const score = data.abstention ? item.development_score
        : external ? item.validation.f1_macro : item.test_f1_macro;
      const track = document.createElement('div');
      track.className = 'track';
      const fill = document.createElement('div');
      fill.className = 'fill';
      fill.style.width = percent(score);
      track.append(fill);
      const value = document.createElement('strong');
      value.textContent = percent(score);
      row.append(name, track, value);
      comparison.append(row);
    }

    const matrix = document.getElementById('matrix');
    matrix.replaceChildren();
    const cells = external ? data.external_test.confusion_matrix : data.confusion_matrix;
    for (const cell of ['', 'Pred Fake', 'Pred Real', 'Actual Fake', ...cells[0], 'Actual Real', ...cells[1]]) {
      const span = document.createElement('span');
      span.textContent = cell;
      if (typeof cell === 'string') span.className = 'axis';
      matrix.append(span);
    }

    const evaluationNote = document.getElementById('evaluationNote');
    if (data.independent_evaluation) {
      evaluationNote.textContent = `Deployed model: ${data.selected_model}. Independent test: ${data.external_test_size} full articles. An experimental ${data.independent_evaluation.experimental_model} scored ${percent(data.independent_evaluation.experimental_accuracy)} on the same articles and was not released because it performed worse. Labels are text-pattern guesses.`;
    } else if (data.abstention) {
      evaluationNote.textContent = `Independent test: ${data.external_test_size} articles. ${data.external_selective.accepted} received a likely label; ${data.external_selective.uncertain} were uncertain.`;
    } else {
      evaluationNote.textContent = `Results for ${data.selected_model} on ${data.external_test_size} external examples. The model does not verify facts.`;
    }
    state.hidden = true;
    document.getElementById('metricContent').hidden = false;
  } catch {
    state.textContent = 'Evaluation data is unavailable right now. The classifier can still be used above.';
  }
}
loadMetrics();
