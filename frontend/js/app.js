const API_BASE = "http://127.0.0.1:8000/api";
let activeDatasetId = "diabetes";
let latestExperiment = null;

const $ = (id) => document.getElementById(id);

async function apiRequest(path, options = {}) {
  const response = await fetch(`${API_BASE}${path}`, options);
  const data = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(data.detail || "The server could not complete the request.");
  return data;
}

function setMessage(message, isError = false) {
  $("runMessage").textContent = message;
  $("runMessage").style.color = isError ? "#ff7e91" : "#70d6a4";
}

function selectedFeatures() {
  return [...$("featureSelect").selectedOptions].map((option) => option.value);
}

function populateColumnSelectors(columns, suggestedTarget = null) {
  const target = $("targetSelect");
  const features = $("featureSelect");
  target.innerHTML = "";
  features.innerHTML = "";

  columns.forEach((column) => {
    const targetOption = new Option(column, column);
    target.add(targetOption);
    const featureOption = new Option(column, column);
    features.add(featureOption);
  });

  if (suggestedTarget && columns.includes(suggestedTarget)) target.value = suggestedTarget;
  else if (columns.length) target.selectedIndex = columns.length - 1;

  [...features.options].forEach((option) => {
    option.selected = option.value !== target.value;
  });
  updateModelHint();
}

function updateModelHint() {
  const model = $("modelSelect").value;
  const hints = {
    linear_regression: "Linear Regression predicts a continuous numeric target using mean squared error.",
    logistic_regression: "Logistic Regression predicts a binary class using sigmoid probabilities and binary cross-entropy.",
    neural_network: "A one-hidden-layer neural network uses tanh hidden units and a sigmoid or linear output."
  };
  $("modelHint").textContent = hints[model];
}

async function loadDatasetInfo() {
  const data = await apiRequest(`/datasets/${encodeURIComponent(activeDatasetId)}/info`);
  $("datasetInfo").innerHTML = `<strong>${data.name}</strong><br>${data.rows} rows · ${data.columns.length} columns<br>${data.description}`;
  populateColumnSelectors(data.columns, data.suggested_target);
}

async function loadDatasetList() {
  const data = await apiRequest("/datasets");
  const select = $("datasetSelect");
  select.innerHTML = "";
  data.datasets.forEach((dataset) => {
    select.add(new Option(dataset.name, dataset.id));
  });
  activeDatasetId = select.value;
  await loadDatasetInfo();
}

async function previewDataset() {
  const data = await apiRequest(`/datasets/${encodeURIComponent(activeDatasetId)}/preview`);
  const columns = data.columns;
  const rows = data.rows;
  $("datasetPreview").innerHTML = `
    <div class="table-wrap"><table><thead><tr>${columns.map((column) => `<th>${escapeHtml(column)}</th>`).join("")}</tr></thead>
    <tbody>${rows.map((row) => `<tr>${row.map((value) => `<td>${escapeHtml(value ?? "")}</td>`).join("")}</tr>`).join("")}</tbody></table></div>`;
}

function escapeHtml(value) {
  return String(value).replace(/[&<>"']/g, (character) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"
  })[character]);
}

async function uploadDataset(file) {
  if (!file) return;
  const form = new FormData();
  form.append("file", file);
  setMessage("Uploading and inspecting CSV…");
  try {
    const data = await apiRequest("/datasets/upload", { method: "POST", body: form });
    activeDatasetId = data.dataset_id;
    $("datasetSelect").add(new Option(`${data.name} (uploaded)`, data.dataset_id, true, true));
    $("uploadName").textContent = file.name;
    await loadDatasetInfo();
    await previewDataset();
    setMessage("Dataset uploaded successfully.");
  } catch (error) {
    setMessage(error.message, true);
  }
}

function readExperimentConfig(optimizer = $("optimizerSelect").value) {
  return {
    dataset_id: activeDatasetId,
    target_column: $("targetSelect").value,
    feature_columns: selectedFeatures(),
    model: $("modelSelect").value,
    optimizer,
    learning_rate: Number($("learningRate").value),
    epochs: Number($("epochs").value),
    batch_size: Number($("batchSize").value),
    test_size: Number($("testSize").value),
    hidden_units: Number($("hiddenUnits").value),
    l2: Number($("l2").value),
    random_seed: 42
  };
}

function plotLayout(title = "") {
  return {
    title: { text: title, font: { color: "#dce8f7", size: 13 } },
    paper_bgcolor: "rgba(0,0,0,0)",
    plot_bgcolor: "rgba(7,16,27,0.45)",
    font: { color: "#9aabc0", size: 10 },
    margin: { l: 48, r: 18, t: 34, b: 42 },
    xaxis: { gridcolor: "#26364a", zerolinecolor: "#26364a", title: "Epoch" },
    yaxis: { gridcolor: "#26364a", zerolinecolor: "#26364a", title: "Loss" },
    legend: { orientation: "h", y: 1.13 },
    autosize: true
  };
}

function renderExperiment(result) {
  latestExperiment = result;
  $("resultBadge").textContent = "EXPERIMENT COMPLETE";
  $("resultBadge").style.color = "#70d6a4";
  $("finalLoss").textContent = Number(result.final_train_loss).toPrecision(4);
  $("testScore").textContent = result.metrics.test_score_label;
  $("trainingTime").textContent = `${result.training_time_seconds.toFixed(3)}s`;
  $("resultOptimizer").textContent = result.optimizer_label;
  $("metricLatest").textContent = Number(result.final_train_loss).toPrecision(3);
  $("metricLatestDetail").textContent = `${result.optimizer_label} final loss`;

  Plotly.newPlot("lossChart", [{
    x: result.loss_history.map((_, index) => index + 1),
    y: result.loss_history,
    type: "scatter",
    mode: "lines",
    name: result.optimizer_label,
    line: { color: "#51d7d0", width: 2.5 }
  }], plotLayout("Training loss by epoch"), { responsive: true, displayModeBar: false });

  const metricNames = Object.keys(result.metrics.values);
  const trainValues = metricNames.map((key) => result.metrics.values[key].train);
  const testValues = metricNames.map((key) => result.metrics.values[key].test);
  Plotly.newPlot("performanceChart", [
    { x: metricNames, y: trainValues, type: "bar", name: "Train", marker: { color: "#51d7d0" } },
    { x: metricNames, y: testValues, type: "bar", name: "Test", marker: { color: "#8d9fff" } }
  ], {
    ...plotLayout("Evaluation metrics"),
    barmode: "group",
    xaxis: { gridcolor: "#26364a" },
    yaxis: { gridcolor: "#26364a", title: "Score" }
  }, { responsive: true, displayModeBar: false });
}

async function runExperiment() {
  const button = $("runButton");
  button.disabled = true;
  button.textContent = "Training…";
  $("resultBadge").textContent = "TRAINING";
  setMessage("Python is training the selected model and optimizer…");
  try {
    const result = await apiRequest("/experiments/run", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(readExperimentConfig())
    });
    renderExperiment(result);
    setMessage("Training completed. Results were saved to experiment history.");
    await loadHistory();
  } catch (error) {
    $("resultBadge").textContent = "RUN FAILED";
    setMessage(error.message, true);
  } finally {
    button.disabled = false;
    button.innerHTML = "<span>▶</span> Run optimization";
  }
}

async function compareOptimizers() {
  const optimizers = [...document.querySelectorAll("#optimizerChecks input:checked")].map((input) => input.value);
  if (optimizers.length < 2) {
    setMessage("Select at least two optimizers to compare.", true);
    return;
  }
  const button = $("compareButton");
  button.disabled = true;
  button.textContent = "Comparing…";
  setMessage("Running each optimizer with the same experiment configuration…");
  try {
    const result = await apiRequest("/experiments/compare", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ config: readExperimentConfig(), optimizers })
    });
    const traces = result.results.map((run, index) => ({
      x: run.loss_history.map((_, epoch) => epoch + 1),
      y: run.loss_history,
      type: "scatter",
      mode: "lines",
      name: run.optimizer_label
    }));
    Plotly.newPlot("comparisonChart", traces, plotLayout("Optimizer convergence comparison"), { responsive: true, displayModeBar: false });
    $("comparisonTable").innerHTML = `<table><thead><tr><th>Optimizer</th><th>Final loss</th><th>Test score</th><th>Time (s)</th></tr></thead><tbody>
      ${result.results.map((run) => `<tr><td>${escapeHtml(run.optimizer_label)}</td><td>${run.final_train_loss.toPrecision(5)}</td><td>${escapeHtml(run.metrics.test_score_label)}</td><td>${run.training_time_seconds.toFixed(4)}</td></tr>`).join("")}
    </tbody></table>`;
    setMessage("Optimizer comparison completed. Each run has been saved.");
    await loadHistory();
  } catch (error) {
    setMessage(error.message, true);
  } finally {
    button.disabled = false;
    button.textContent = "⇄ Compare selected optimizers";
  }
}

async function loadHistory() {
  try {
    const data = await apiRequest("/experiments/history");
    $("metricExperiments").textContent = data.experiments.length;
    if (!data.experiments.length) {
      $("historyTable").innerHTML = '<p class="empty-state">No experiments have been saved yet.</p>';
      return;
    }
    $("historyTable").innerHTML = `<table><thead><tr><th>Date</th><th>Dataset</th><th>Model</th><th>Optimizer</th><th>Final loss</th><th>Test score</th><th>Time</th></tr></thead><tbody>
      ${data.experiments.map((item) => `<tr><td>${escapeHtml(item.created_at)}</td><td>${escapeHtml(item.dataset_name)}</td><td>${escapeHtml(item.model)}</td><td>${escapeHtml(item.optimizer)}</td><td>${Number(item.final_loss).toPrecision(4)}</td><td>${escapeHtml(item.test_score)}</td><td>${Number(item.training_time).toFixed(3)}s</td></tr>`).join("")}
    </tbody></table>`;
  } catch (error) {
    $("historyTable").innerHTML = `<p class="empty-state">${escapeHtml(error.message)}</p>`;
  }
}

async function checkApi() {
  try {
    await apiRequest("/health");
    $("apiStatus").textContent = "API CONNECTED";
    $("apiStatus").style.color = "#70d6a4";
  } catch {
    $("apiStatus").textContent = "API OFFLINE";
    $("apiStatus").style.color = "#ff7e91";
  }
}

$("datasetSelect").addEventListener("change", async (event) => {
  activeDatasetId = event.target.value;
  $("uploadName").textContent = "No file selected";
  try { await loadDatasetInfo(); } catch (error) { setMessage(error.message, true); }
});
$("csvFile").addEventListener("change", (event) => uploadDataset(event.target.files[0]));
$("previewButton").addEventListener("click", () => previewDataset().catch((error) => setMessage(error.message, true)));
$("runButton").addEventListener("click", runExperiment);
$("compareButton").addEventListener("click", compareOptimizers);
$("refreshHistory").addEventListener("click", loadHistory);
$("modelSelect").addEventListener("change", updateModelHint);
$("targetSelect").addEventListener("change", () => {
  [...$("featureSelect").options].forEach((option) => {
    if (option.value === $("targetSelect").value) option.selected = false;
  });
});

(async function initialize() {
  await checkApi();
  try {
    await loadDatasetList();
    await loadHistory();
  } catch (error) {
    setMessage("Start the Python backend to use the lab. " + error.message, true);
  }
})();
