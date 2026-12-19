const sourcesBody = document.querySelector("#sources-table tbody");
const modelsBody = document.querySelector("#models-table tbody");
const jobSelect = document.getElementById("job-select");
const jobLog = document.getElementById("job-log");
const jobCancel = document.getElementById("job-cancel");

let selectedJobId = null;
let knownJobIds = new Set();

function pill(level, text) {
  return `<span class="pill pill-${level}">${text}</span>`;
}

function sourcePill(source) {
  if (!source.available) return pill("warn", "unavailable");
  if (source.failed > 0) return pill("bad", `${source.failed} failed`);
  if (source.pending > 0) return pill("warn", `${source.pending} pending`);
  return pill("good", "ok");
}

async function fetchJSON(url, options) {
  const response = await fetch(url, options);
  if (!response.ok) {
    const body = await response.json().catch(() => ({ detail: response.statusText }));
    throw new Error(body.detail || response.statusText);
  }
  return response.json();
}

async function runSource(key, button) {
  button.disabled = true;
  try {
    const job = await fetchJSON(`/api/sources/${key}/run`, { method: "POST" });
    await refreshJobs();
    selectJob(job.id);
  } catch (error) {
    alert(`Failed to start ${key}: ${error.message}`);
  } finally {
    button.disabled = false;
  }
}

async function trainModel(modelType, button) {
  button.disabled = true;
  try {
    const job = await fetchJSON(`/api/models/${modelType}/train`, { method: "POST" });
    await refreshJobs();
    selectJob(job.id);
  } catch (error) {
    alert(`Failed to start training for ${modelType}: ${error.message}`);
  } finally {
    button.disabled = false;
  }
}

async function refreshSources() {
  const sources = await fetchJSON("/api/sources");
  sourcesBody.innerHTML = "";
  for (const source of sources) {
    const row = document.createElement("tr");
    row.innerHTML = `
      <td>${source.label}${source.note ? `<div style="color:var(--muted);font-size:0.75rem">${source.note}</div>` : ""}</td>
      <td>${sourcePill(source)}</td>
      <td>${source.complete}</td>
      <td>${source.pending}</td>
      <td>${source.failed}</td>
      <td>${source.latest ?? "none"}</td>
      <td></td>`;
    const actionCell = row.querySelector("td:last-child");
    const button = document.createElement("button");
    button.textContent = "Sync";
    button.disabled = !source.available;
    button.onclick = () => runSource(source.key, button);
    actionCell.appendChild(button);
    sourcesBody.appendChild(row);
  }
}

// One line from a model's scorecard (smf-report-1): its verdict, and its headline number beside the best baseline.
function scorecardCell(report) {
  if (!report) return `<span style="color:var(--muted)">no report</span>`;
  const verdict = report.overall_pass === true ? pill("good", "pass") : report.overall_pass === false ? pill("bad", "fail") : pill("warn", "no verdict");
  const headline = report.headline;
  let text = "";
  if (headline) {
    text = `${headline.name} ${Number(headline.value).toPrecision(4)}`;
    if (headline.baseline_value !== null && headline.baseline_value !== undefined) {
      const better = headline.higher_is_better ? headline.value > headline.baseline_value : headline.value < headline.baseline_value;
      text += ` vs ${headline.baseline} ${Number(headline.baseline_value).toPrecision(4)} (${better ? "better" : "not better"})`;
    }
  }
  const failed = report.gates.filter((gate) => gate.status === "fail").map((gate) => gate.name);
  const gates = failed.length ? `failed: ${failed.join(", ")}` : `${report.gates.length} gates`;
  return `${verdict} <span style="font-size:0.75rem">${text}</span>
    <div style="color:var(--muted);font-size:0.75rem">${report.generated_at.slice(0, 10)} - ${gates}</div>`;
}

async function refreshModels() {
  const [models, reports] = await Promise.all([fetchJSON("/api/models"), fetchJSON("/api/reports")]);
  const reportFor = Object.fromEntries(reports.map((report) => [report.model, report]));
  modelsBody.innerHTML = "";
  for (const model of models) {
    const row = document.createElement("tr");
    const stable = model.stable ? `${model.stable.version} (${formatMetrics(model.stable.performance)})` : "none";
    const beta = model.beta ? `${model.beta.version} (${formatMetrics(model.beta.performance)})` : "none";
    row.innerHTML = `
      <td>${model.label}</td>
      <td>${stable}</td>
      <td>${beta}</td>
      <td>${model.history_count}</td>
      <td>${scorecardCell(reportFor[model.model_type])}</td>
      <td></td>`;
    const actionCell = row.querySelector("td:last-child");
    const button = document.createElement("button");
    button.textContent = "Train";
    button.disabled = !model.trainable;
    button.title = model.train_note;
    button.onclick = () => trainModel(model.model_type, button);
    actionCell.appendChild(button);
    modelsBody.appendChild(row);
  }
}

function formatMetrics(performance) {
  if (!performance || Object.keys(performance).length === 0) return "-";
  // Scalars only: a nested value (a list of gates) used to print as "[object Object]".
  const scalars = Object.entries(performance).filter(([, v]) => v === null || typeof v !== "object");
  return scalars.length ? scalars.slice(0, 2).map(([k, v]) => `${k}=${v}`).join(", ") : "-";
}

async function refreshJobs() {
  const jobsList = await fetchJSON("/api/jobs");
  const previouslySelected = selectedJobId;
  jobSelect.innerHTML = "";
  for (const job of jobsList) {
    const option = document.createElement("option");
    option.value = job.id;
    const started = new Date(job.started_at * 1000).toLocaleTimeString();
    option.textContent = `[${job.status}] ${job.label} (${started})`;
    jobSelect.appendChild(option);
  }
  if (previouslySelected && jobsList.some((j) => j.id === previouslySelected)) {
    jobSelect.value = previouslySelected;
  } else if (jobsList.length > 0) {
    selectJob(jobsList[0].id);
  }
  return jobsList;
}

function selectJob(jobId) {
  selectedJobId = jobId;
  jobSelect.value = jobId;
  refreshJobLog();
}

async function refreshJobLog() {
  if (!selectedJobId) return;
  const job = await fetchJSON(`/api/jobs/${selectedJobId}`);
  jobLog.textContent = `$ ${job.command.join(" ")}\n\n${job.log}`;
  const full = document.getElementById("job-full");
  full.href = `/api/jobs/${job.id}/log`;
  full.hidden = false;
  jobCancel.disabled = job.status !== "running";
}

jobCancel.addEventListener("click", async () => {
  if (!selectedJobId || !confirm("Stop this job and everything it started?")) return;
  jobCancel.disabled = true;
  try {
    await fetchJSON(`/api/jobs/${selectedJobId}/cancel`, { method: "POST" });
    await refreshJobs();
    await refreshJobLog();
  } catch (error) {
    alert(`Could not cancel: ${error.message}`);
  }
});

jobSelect.addEventListener("change", () => selectJob(jobSelect.value));

// Jobs + the selected log refresh every tick (4s); the source/model tables read every manifest and
// registry on the server, so they refresh about every 32s - and immediately when a job finishes.
// A tick never starts while the previous one is still running (slow responses used to stack up).
let tickRunning = false;
let tickCount = 0;
let lastRunningJobs = 0;

async function tick(full) {
  if (tickRunning) return;
  tickRunning = true;
  try {
    const jobs = await refreshJobs();
    const runningJobs = jobs.filter((job) => job.status === "running").length;
    const jobFinished = runningJobs < lastRunningJobs;
    lastRunningJobs = runningJobs;
    if (full || jobFinished) await Promise.all([refreshSources(), refreshModels()]);
    if (selectedJobId) await refreshJobLog();
  } catch (error) {
    console.error("dashboard refresh failed:", error);
  } finally {
    tickRunning = false;
  }
}

tick(true);
setInterval(() => {
  tickCount += 1;
  tick(tickCount % 8 === 0);
}, 4000);
