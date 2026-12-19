// The "Data health" tab: per-dataset freshness from the files on disk (/api/health) and Cloudflare storage (/api/health/cloudflare).
(function () {
  const $ = (id) => document.getElementById(id);
  const esc = (value) => String(value ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  let loadedAt = 0;

  async function api(url, options) {
    const response = await fetch(url, options);
    if (!response.ok) {
      const body = await response.json().catch(() => ({}));
      throw new Error(body.detail || response.statusText);
    }
    return response.json();
  }

  const statusPill = { current: ["good", "up to date"], behind: ["warn", "behind"], stale: ["bad", "stale"], missing: ["bad", "missing"], empty: ["bad", "empty"], historical: ["warn", "historical"], not_started: ["warn", "not started"] };
  const bytes = (n) => n >= 1e12 ? `${(n / 1e12).toFixed(2)} TB` : n >= 1e9 ? `${(n / 1e9).toFixed(1)} GB` : n >= 1e6 ? `${(n / 1e6).toFixed(0)} MB` : `${n} B`;
  const age = (seconds) => seconds == null ? "never" : seconds < 3600 ? `${Math.round(seconds / 60)} min ago` : seconds < 172800 ? `${Math.round(seconds / 3600)} h ago` : `${Math.round(seconds / 86400)} days ago`;

  function strip(row) {
    if (!row.last_30.length) return "";
    return `<div class="daystrip" title="Last 30 days, oldest on the left">` + row.last_30.map((d) =>
      `<span class="day ${d.files ? "has" : "none"}" title="${esc(d.date)}: ${d.files ? d.files + " file(s)" : "no data"}"></span>`).join("") + `</div>
      <div class="help">${row.present_last_30} of the last 30 days have data</div>`;
  }

  function card(row) {
    const [level, word] = statusPill[row.status] || ["warn", row.status];
    const notes = row.notes.map((n) => `<li class="note note-${n.level}">${esc(n.text)}</li>`).join("");
    return `<div class="health-card">
      <div class="health-head"><b>${esc(row.label)}</b><span class="pill pill-${level}">${esc(word)}</span></div>
      <div class="health-line">${esc(row.headline)}</div>
      <div class="help">${esc(row.why)}</div>
      ${strip(row)}
      <div class="health-meta">${row.files.toLocaleString()} files &middot; ${row.gb} GB${row.first ? ` &middot; ${esc(row.first)} to ${esc(row.last)}` : ""}${row.newest_file_written ? ` &middot; last file written ${esc(row.newest_file_written)}` : ""}</div>
      ${notes ? `<ul class="notes">${notes}</ul>` : ""}
    </div>`;
  }

  async function runFix(fix, button) {
    button.disabled = true;
    try {
      await api(`/api/sources/${fix.key}/run`, { method: "POST" });
      button.textContent = "Started - progress is in the Overview tab";
    } catch (error) { alert(error.message); button.disabled = false; }
  }

  async function load(refresh) {
    if (!refresh && Date.now() - loadedAt < 20000) return;
    $("h-refresh").disabled = true;
    $("h-refresh").textContent = "Scanning...";
    $("h-summary").className = "banner";
    $("h-summary").textContent = "Reading the data folder...";
    try {
      const data = await api(`/api/health${refresh ? "?refresh=true" : ""}`);
      loadedAt = Date.now();
      $("h-summary").className = `banner banner-${data.summary.level}`;
      $("h-summary").innerHTML = `<b>${esc(data.summary.title)}</b> <span class="muted">&middot; ${esc(data.root)}</span>`;
      $("h-scanned").textContent = `scanned ${data.scanned_at} (${data.seconds}s)`;
      $("h-waiting").innerHTML = data.waiting
        ? `<div class="banner banner-warn"><b>Downloaded but not unpacked.</b> ${esc(data.waiting.text)} <button class="fix" id="h-fix">${esc(data.waiting.fix.label)}</button></div>` : "";
      if (data.waiting) $("h-fix").addEventListener("click", (event) => runFix(data.waiting.fix, event.target));
      const order = { stale: 0, missing: 0, empty: 0, behind: 1, current: 2, historical: 3, not_started: 4 };
      $("h-datasets").innerHTML = data.datasets.slice().sort((a, b) => (order[a.status] ?? 2) - (order[b.status] ?? 2)).map(card).join("");
    } catch (error) {
      $("h-summary").className = "banner banner-bad";
      $("h-summary").textContent = `Could not scan: ${error.message}`;
    } finally {
      $("h-refresh").disabled = false;
      $("h-refresh").textContent = "Scan again";
    }
    loadCloudflare();
  }

  async function loadCloudflare() {
    const box = $("h-cloudflare");
    let data;
    try { data = await api("/api/health/cloudflare"); } catch (error) { box.innerHTML = `<p class="error">${esc(error.message)}</p>`; return; }
    const open = `<a class="linkbtn" href="${esc(data.url)}/" target="_blank" rel="noopener">Open the Data Manager</a>`;
    if (data.state !== "ok") {
      box.innerHTML = `<div class="banner banner-warn">${esc(data.text)}</div>${data.state === "offline" ? "" : open}`;
      return;
    }
    if (!data.has_inventory) {
      box.innerHTML = `<div class="banner banner-warn">The Data Manager has not listed Cloudflare yet. In it, open <b>Download &rarr; Refresh R2 inventory</b>, then come back.</div>${open}`;
      return;
    }
    const total = data.r2_bytes || 1;
    const pct = (n) => `${Math.max(0, Math.min(100, (n / total) * 100)).toFixed(1)}%`;
    box.innerHTML = `
      ${data.stale ? `<div class="banner banner-warn">The Cloudflare list was taken ${age(data.age_seconds)}. Refresh it in the Data Manager before deleting anything.</div>` : ""}
      <div class="bar" title="Cloudflare storage"><span class="bar-safe" style="width:${pct(data.free_bytes)}"></span><span class="bar-have" style="width:${pct(Math.max(0, data.local_bytes - data.free_bytes))}"></span></div>
      <table class="mini"><tbody>
        <tr><td>On Cloudflare</td><td class="r"><b>${bytes(data.r2_bytes)}</b> (${data.r2_files.toLocaleString()} files)</td></tr>
        <tr><td>Also on your drives</td><td class="r">${bytes(data.local_bytes)}</td></tr>
        <tr><td>Only on Cloudflare (no copy of yours)</td><td class="r ${data.only_r2_bytes ? "warn-text" : ""}">${bytes(data.only_r2_bytes)}</td></tr>
        <tr><td><b>Safe to free</b> (copy on your drive verified by checksum)</td><td class="r good-text"><b>${bytes(data.free_bytes)}</b> (${data.free_files.toLocaleString()} files)</td></tr>
        ${data.free_size_only_bytes ? `<tr class="muted"><td>Probably safe, size match only (no checksum)</td><td class="r">${bytes(data.free_size_only_bytes)}</td></tr>` : ""}
      </tbody></table>
      <p class="help">Nothing is deleted from here. To free space, open the Data Manager &rarr; <b>Cloudflare</b> tab, press Preview, and confirm.</p>${open}`;
  }

  window.loadHealth = load;
  $("h-refresh").addEventListener("click", () => load(true));
})();
