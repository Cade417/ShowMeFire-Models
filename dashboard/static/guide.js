// The guided "Train a model" page. Talks to /api/guide/*, /api/models/*/train and /api/jobs (dashboard/app.py).
(function () {
  const $ = (id) => document.getElementById(id);
  const esc = (value) => String(value ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const human = (text) => String(text || "").replace(/_/g, " ");
  const number = (value) => (typeof value === "number" ? Number(value.toPrecision(4)).toString() : esc(value));

  async function api(url, options) {
    const response = await fetch(url, options);
    if (!response.ok) {
      const body = await response.json().catch(() => ({}));
      const detail = Array.isArray(body.detail) ? body.detail.map((d) => d.msg).join("; ") : body.detail;
      throw new Error(detail || response.statusText);
    }
    return response.json();
  }

  const state = { cards: [], model: null, info: null, ready: null, lastStatus: null, option: "all", filter: "" };

  // ---- tabs and the data-folder banner --------------------------------------------------------------------

  document.querySelectorAll("#tabs button").forEach((button) => button.addEventListener("click", () => {
    document.querySelectorAll("#tabs button").forEach((b) => b.classList.toggle("on", b === button));
    for (const name of ["train", "health", "overview"]) $(`tab-${name}`).hidden = name !== button.dataset.tab;
    if (button.dataset.tab === "health" && window.loadHealth) window.loadHealth(false);
  }));

  async function refreshSystem() {
    try {
      const system = await api("/api/system");
      const free = system.free_bytes == null ? "" : ` &middot; ${(system.free_bytes / 1e9).toFixed(0)} GB free`;
      $("data-folder").innerHTML = system.exists
        ? `Data folder <code>${esc(system.data_root)}</code>${free}`
        : `<span class="bad-text">Data folder missing:</span> <code>${esc(system.data_root)}</code>`;
    } catch (error) { $("data-folder").textContent = ""; }
  }

  // ---- model cards ----------------------------------------------------------------------------------------

  function badge(level, text) { return `<span class="pill pill-${level}">${esc(text)}</span>`; }

  function lastTestBadge(card) {
    if (!card.trainable) return badge("warn", "not trainable here");
    if (!card.explain) return badge("warn", "no test yet");
    return { good: badge("good", "last test: passed"), bad: badge("bad", "last test: failed"), warn: badge("warn", "last test: no verdict") }[card.explain.level] || badge("warn", "no test yet");
  }

  function renderCards() {
    const q = state.filter.trim().toLowerCase();
    const shown = state.cards.filter((c) => !q || `${c.label} ${c.model_type} ${c.summary}`.toLowerCase().includes(q))
      .sort((a, b) => Number(b.custom) - Number(a.custom) || Number(b.trainable) - Number(a.trainable));
    $("cards").innerHTML = shown.map((c) => `
      <button class="card${c.model_type === state.model ? " selected" : ""}${c.trainable ? "" : " dim"}" data-model="${esc(c.model_type)}">
        <span class="card-title">${esc(c.label)}${c.custom ? " " + badge("good", "yours") : ""}</span>
        <span class="card-summary">${esc(c.summary)}</span>
        <span class="card-foot">${lastTestBadge(c)}${c.beta || c.stable ? ` <span class="muted">v${esc(c.stable || c.beta)}</span>` : ""}</span>
      </button>`).join("") || `<p class="help">No models match "${esc(state.filter)}".</p>`;
    $("cards").querySelectorAll(".card").forEach((el) => el.addEventListener("click", () => select(el.dataset.model)));
  }

  async function loadCards() {
    state.cards = await api("/api/guide/models");
    renderCards();
  }

  // ---- the wizard -----------------------------------------------------------------------------------------

  async function select(modelType, notice) {
    state.model = modelType;
    state.lastStatus = null;
    renderCards();
    $("wizard").hidden = false;
    $("w-note").innerHTML = notice || "";
    const card = state.cards.find((c) => c.model_type === modelType);
    $("w-title").textContent = card ? card.label : modelType;
    $("w-summary").textContent = card ? card.summary : "";
    $("w-stages").innerHTML = "";
    $("w-checks").innerHTML = "<li class='help'>Checking...</li>";
    $("w-verdict").className = "banner";
    $("w-verdict").textContent = "";
    $("w-options").innerHTML = "";
    $("wizard").scrollIntoView({ behavior: "smooth", block: "start" });
    try {
      state.info = await api(`/api/guide/${modelType}`);
    } catch (error) { state.info = null; }
    renderInfo();
    await Promise.all([loadReadiness(), loadResult(), refreshProgress()]);
  }

  function renderInfo() {
    const info = state.info;
    if (!info) { $("w-stages").innerHTML = ""; return; }
    $("w-summary").textContent = info.summary;
    $("w-stages").innerHTML = `<div class="stage-row">` + info.stages.map((s, i) =>
      `<div class="stage"><b>${i + 1}. ${esc(s.title)}</b><span>${esc(s.plain)}</span></div>`).join("") + `</div>`
      + (info.time ? `<p class="help">Time: ${esc(info.time)}</p>` : "");
    if (!$("w-note").innerHTML && info.note) $("w-note").textContent = info.note;
  }

  async function loadReadiness() {
    const modelType = state.model;
    let ready;
    try { ready = await api(`/api/guide/${modelType}/readiness`); }
    catch (error) { $("w-checks").innerHTML = `<li class="level-bad">Could not check: ${esc(error.message)}</li>`; return; }
    if (modelType !== state.model) return;
    state.ready = ready;
    const verdictText = { ready: "Ready to train", warnings: "Ready - with warnings (you can still train)", blocked: "Not ready - fix the red items first" }[ready.verdict];
    $("w-verdict").className = `banner banner-${{ ready: "good", warnings: "warn", blocked: "bad" }[ready.verdict]}`;
    $("w-verdict").textContent = verdictText;
    const icon = { ok: "&#10003;", warn: "!", bad: "&#10007;" };
    $("w-checks").innerHTML = ready.checks.map((c, i) => `
      <li class="level-${c.level}"><span class="icon">${icon[c.level]}</span>
        <div><b>${esc(c.title)}</b>${c.detail ? `<div class="help">${esc(c.detail)}</div>` : ""}
        ${c.fix ? `<button class="fix" data-check="${i}">${esc(c.fix.label || "Fix this")}</button>` : ""}</div></li>`).join("");
    $("w-checks").querySelectorAll(".fix").forEach((button) => button.addEventListener("click", () => runFix(ready.checks[Number(button.dataset.check)].fix, button)));
    renderOptions();
  }

  async function runFix(fix, button) {
    if (!fix || fix.kind !== "source") return;
    button.disabled = true;
    try {
      await api(`/api/sources/${fix.key}/run`, { method: "POST" });
      button.textContent = "Started - see Overview & data";
    } catch (error) { alert(error.message); button.disabled = false; }
  }

  function renderOptions() {
    const info = state.info, ready = state.ready;
    if (!info || !ready) return;
    const options = [{ id: "all", title: "Run everything", text: info.can_pick_stage
      ? "Gets the data, builds the table, trains, tests and saves a candidate. The right choice the first time." : "Runs this model's script start to finish." }];
    const stages = info.stages.map((s) => s.stage);
    if (info.can_pick_stage && stages.includes("evaluate") && stages.length > 1) {
      options.push({ id: "evaluate", title: "Only re-run the test", text: "Scores the model that is already trained again, without retraining. Quick." });
    }
    if (info.can_pick_stage && stages.includes("train") && stages[0] !== "train") {
      options.push({ id: "from_train", title: "Retrain, skipping data and table building",
        text: "Use this when your data has not changed since the last run." });
    }
    const resume = ready.last_run && ready.last_run.resume_from;
    if (resume) {
      const step = info.steps.find((s) => s.index === resume);
      options.unshift({ id: "resume", title: `Pick up where it failed (step ${resume})`, text: `The last run stopped at "${step ? step.label : "step " + resume}". Continues from there instead of starting over.` });
    }
    if (!options.some((o) => o.id === state.option)) state.option = options[0].id;
    $("w-options").innerHTML = options.map((o) => `
      <label class="option"><input type="radio" name="run-option" value="${o.id}" ${o.id === state.option ? "checked" : ""}>
        <span><b>${esc(o.title)}</b><span class="help">${esc(o.text)}</span></span></label>`).join("");
    $("w-options").querySelectorAll("input").forEach((input) => input.addEventListener("change", () => { state.option = input.value; }));
    const start = $("w-start");
    const busy = ready.checks.some((c) => c.id === "running" && c.level === "bad");
    start.disabled = ready.verdict === "blocked";
    start.textContent = busy ? "Already training" : ready.verdict === "warnings" ? "Train anyway" : "Start training";
    $("w-start-help").textContent = busy ? "It is training right now - follow it in step 4 below."
      : ready.verdict === "blocked" ? "Fix the red items above first." : "";
  }

  $("w-start").addEventListener("click", async () => {
    const info = state.info, ready = state.ready;
    const params = new URLSearchParams();
    if (state.option === "evaluate") params.set("stage", "evaluate");
    if (state.option === "from_train") params.set("from_stage", "train");
    if (state.option === "resume" && ready.last_run) params.set("from_step", ready.last_run.resume_from);
    $("w-start").disabled = true;
    try {
      await api(`/api/models/${state.model}/train?${params}`, { method: "POST" });
      state.lastStatus = "running";
      await Promise.all([refreshProgress(), loadReadiness()]);
      $("w-progress").scrollIntoView({ behavior: "smooth", block: "center" });
    } catch (error) {
      alert(`Could not start: ${error.message}`);
      await loadReadiness();
    }
  });

  $("w-recheck").addEventListener("click", () => loadReadiness());
  $("w-close").addEventListener("click", () => { state.model = null; $("wizard").hidden = true; renderCards(); });
  $("model-filter").addEventListener("input", (event) => { state.filter = event.target.value; renderCards(); });

  // ---- progress -------------------------------------------------------------------------------------------

  function parseLog(log) {
    const started = new Set(), ok = new Set(), failed = new Set();
    for (const m of log.matchAll(/=== \[(\d+)\/\d+\]/g)) started.add(Number(m[1]));
    for (const m of log.matchAll(/^\[(\d+)\/\d+\] .*: ok/gm)) ok.add(Number(m[1]));
    for (const m of log.matchAll(/Step (\d+)\/\d+ .*(?:FAILED|cannot start)/g)) failed.add(Number(m[1]));
    return { started, ok, failed, maxStarted: Math.max(0, ...started) };
  }

  const fmtDuration = (seconds) => seconds < 90 ? `${Math.round(seconds)}s` : seconds < 5400 ? `${Math.round(seconds / 60)} min` : `${(seconds / 3600).toFixed(1)} h`;

  async function latestJob(modelType) {
    const jobs = await api("/api/jobs");
    return jobs.find((j) => j.kind === "run" && j.target === modelType) || null;
  }

  async function refreshProgress() {
    const modelType = state.model;
    if (!modelType) return;
    let summary;
    try { summary = await latestJob(modelType); } catch (error) { return; }
    if (modelType !== state.model) return;
    const box = $("w-progress");
    if (!summary) { box.innerHTML = `<p class="help">Nothing has been run for this model yet.</p>`; return; }
    const job = await api(`/api/jobs/${summary.id}`);
    if (modelType !== state.model) return;
    const running = job.status === "running";
    const parsed = parseLog(job.log || "");
    const steps = (state.info && state.info.steps) || [];
    const elapsed = ((job.finished_at || Date.now() / 1000) - job.started_at);
    const labels = { running: "Running", ok: "Finished", failed: "Stopped with an error", cancelled: "Cancelled", lost: "Interrupted (the computer restarted or the process was killed)" };
    const level = { running: "warn", ok: "good", failed: "bad", cancelled: "warn", lost: "bad" }[job.status] || "warn";
    const rows = steps.map((s) => {
      let kind = "pending", text = "waiting";
      if (parsed.failed.has(s.index)) { kind = "failed"; text = "failed"; }
      else if (parsed.ok.has(s.index) || (s.index < parsed.maxStarted)) { kind = "done"; text = "done"; }
      else if (parsed.started.has(s.index)) { kind = running ? "running" : "failed"; text = running ? "running now" : "stopped here"; }
      else if (!running) { kind = "skipped"; text = "not run"; }
      return `<li class="step step-${kind}"><span class="dot"></span><span class="step-label">${s.index}. ${esc(s.label)}</span><span class="step-state">${text}</span></li>`;
    }).join("");
    const detail = box.querySelector("details");
    const wasOpen = detail ? detail.open : false;
    const logText = job.log || "";
    const pre = box.querySelector("pre");
    const atBottom = pre ? pre.scrollHeight - pre.scrollTop - pre.clientHeight < 40 : true;
    box.innerHTML = `
      <div class="progress-head">${badge(level, labels[job.status] || job.status)}
        <span class="muted">started ${new Date(job.started_at * 1000).toLocaleString()} &middot; ${fmtDuration(elapsed)}</span>
        ${running ? `<button id="w-cancel" class="danger">Cancel</button>` : ""}</div>
      ${rows ? `<ul class="steps">${rows}</ul>` : (running ? `<p class="help">This model runs as a single script, so there are no separate steps to show.</p>` : "")}
      <details${wasOpen ? " open" : ""}><summary>Show the technical log${job.log_truncated ? " (latest part)" : ""}</summary>
        <div class="log-tools">
          <a class="linkbtn" href="/api/jobs/${esc(job.id)}/log" target="_blank" rel="noopener">Open the full log</a>
          <a class="linkbtn" href="/api/jobs/${esc(job.id)}/log?download=true">Download it</a>
          <span class="muted">${job.log_bytes ? `${(job.log_bytes / 1024).toFixed(0)} KB total` : "empty so far"}${job.log_truncated ? " - only the latest part is shown below" : ""}</span>
        </div>
        <pre>${esc(logText)}</pre></details>`;
    const newPre = box.querySelector("pre");
    if (newPre && atBottom) newPre.scrollTop = newPre.scrollHeight;
    const cancel = $("w-cancel");
    if (cancel) cancel.addEventListener("click", async () => {
      if (!confirm("Stop this training run and everything it started?")) return;
      cancel.disabled = true;
      try { await api(`/api/jobs/${job.id}/cancel`, { method: "POST" }); await refreshProgress(); } catch (error) { alert(error.message); }
    });
    if (state.lastStatus === "running" && !running) {      // it just finished: everything on the page may have changed
      state.lastStatus = job.status;
      await Promise.all([loadReadiness(), loadResult(), loadCards()]);
    }
    state.lastStatus = job.status;
  }

  // ---- result ---------------------------------------------------------------------------------------------

  function gateIcon(status) { return status === "pass" ? "&#10003;" : status === "fail" ? "&#10007;" : "&ndash;"; }

  async function loadResult() {
    const modelType = state.model;
    const box = $("w-result");
    let data;
    try { data = await api(`/api/guide/${modelType}/compare`); } catch (error) { box.innerHTML = `<p class="help">Could not load results: ${esc(error.message)}</p>`; return; }
    if (modelType !== state.model) return;
    const e = data.explain, s = data.summary;
    let html = `<div class="banner banner-${{ good: "good", bad: "bad", warn: "warn", none: "none" }[e.level] || "none"}"><b>${esc(e.title)}</b>${s ? ` <span class="muted">&middot; tested ${esc(String(s.generated_at).slice(0, 10))}</span>` : ""}</div>`;
    html += e.lines.map((line) => `<p>${esc(line)}</p>`).join("");
    if (data.change) html += `<p class="change ${data.change.improved ? "good-text" : "bad-text"}">${esc(data.change.text)}</p>`;
    if (s && s.gates.length) {
      html += `<h4>Checks</h4><ul class="gates">` + s.gates.map((g) =>
        `<li class="gate gate-${g.status}"><span class="icon">${gateIcon(g.status)}</span><span><b>${esc(human(g.name))}</b>${g.detail ? `<span class="help"> ${esc(g.detail)}</span>` : ""}</span></li>`).join("") + `</ul>`;
    }
    if (s && (s.metrics.length || s.baselines.length)) {
      const rows = [];
      for (const m of s.metrics) rows.push(`<tr><td>${esc(human(m.name))}</td><td class="r">${number(m.value)}</td></tr>`);
      for (const b of s.baselines) rows.push(`<tr class="muted"><td>baseline: ${esc(human(b.name))}</td><td class="r">${b.metrics.map((m) => number(m.value)).join(" / ")}</td></tr>`);
      html += `<h4>Numbers on data the model never saw</h4><table class="mini"><tbody>${rows.join("")}</tbody></table>`;
    }
    const reg = data.registered || {};
    html += `<p class="help">Registered now: ${reg.stable ? `stable ${esc(reg.stable.version)}` : "no stable"}, ${reg.beta ? `beta ${esc(reg.beta.version)}` : "no beta"}. Nothing here goes live by itself.</p>`;
    html += `<p class="next"><b>What next?</b> ${esc(nextStep(e.level, data))}</p>`;
    if (data.history.length > 1) {
      html += `<details><summary>Earlier test runs (${data.history.length})</summary><table class="mini"><tbody>` + data.history.slice().reverse().map((h) =>
        `<tr><td>${esc(h.when)}</td><td>${h.overall_pass === true ? "passed" : h.overall_pass === false ? "failed" : "-"}</td><td class="muted">${Object.entries(h.numbers).slice(0, 2).map(([k, v]) => `${esc(human(k))} ${number(v)}`).join(", ")}</td></tr>`).join("") + `</tbody></table></details>`;
    }
    box.innerHTML = html;
  }

  function nextStep(level, data) {
    const model = state.model, info = state.info || {};
    if (level === "none") return "Train the model (step 3). When the test stage finishes, its scorecard shows up here.";
    if (level === "good") {
      if (info.custom) return `The candidate is saved in your data folder under custom/${model}/candidate. Putting it into the website or API is a separate, deliberate step.`;
      return info.release ? `If you are happy with it, package it from a terminal with: .\\smf release ${model} --archive-only (this only makes a zip; it does not publish anything).`
        : "It passed. Nothing goes live automatically - releasing a model is always a separate step.";
    }
    if (level === "bad") return "Read the red checks above. Usual fixes: newer or more data, removing a column that gives away the answer, or changing the settings, then train again.";
    return "There is no pass/fail verdict for this model, so judge it from the numbers above against the baseline.";
  }

  // ---- new model dialog -----------------------------------------------------------------------------------

  const dialog = $("new-model-dialog");
  $("new-model-btn").addEventListener("click", () => { $("new-model-error").hidden = true; dialog.showModal(); });
  $("new-model-cancel").addEventListener("click", () => dialog.close());
  $("new-model-form").addEventListener("submit", async (event) => {
    event.preventDefault();
    const body = Object.fromEntries(new FormData(event.target).entries());
    const errorBox = $("new-model-error");
    errorBox.hidden = true;
    try {
      const made = await api("/api/guide/new-model", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
      dialog.close();
      event.target.reset();
      await loadCards();
      await select(made.name, `<b>Created.</b> Put your table (a CSV) at <code>${esc(made.dataset)}</code>, then come back here and train. Notes: <code>${esc(made.readme)}</code>`);
    } catch (error) {
      errorBox.textContent = error.message;
      errorBox.hidden = false;
    }
  });

  // ---- start ----------------------------------------------------------------------------------------------

  async function tick() {
    refreshSystem();
    if (state.model) refreshProgress();
  }

  loadCards().catch((error) => { $("cards").innerHTML = `<p class="error">Could not load the models: ${esc(error.message)}</p>`; });
  refreshSystem();
  setInterval(tick, 3000);
})();
