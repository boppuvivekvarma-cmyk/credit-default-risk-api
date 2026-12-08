// Browser-only UI state. Model predictions and persistence live in FastAPI.
const state = { config: null, last: null, batch: [], history: [], low: 0.07 };

// Shared formatting and escaping helpers used by every screen.
const $ = (id) => document.getElementById(id);
const money = (value) =>
  value == null
    ? "N/A"
    : "₹" + Math.round(Number(value)).toLocaleString("en-IN");
const percent = (value) => (Number(value) * 100).toFixed(1) + "%";
const thresholdText = (value, decimals = 2) =>
  `${Number(value).toFixed(decimals)} (${percent(value)})`;
const escapeHtml = (value) =>
  String(value ?? "").replace(
    /[&<>"']/g,
    (c) =>
      ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[
        c
      ],
  );
/** Show one success or validation message at the top of the workspace. */
function notify(message, error = false) {
  const box = $("message");
  box.textContent = message;
  box.className = error ? "error" : "success";
  box.hidden = false;
  window.scrollTo({ top: 0, behavior: "smooth" });
}
/** Fetch JSON from FastAPI and turn error responses into readable messages. */
async function api(url, options = {}) {
  const response = await fetch(url, options);
  let result;
  try {
    result = await response.json();
  } catch {
    throw Error("Server returned an unexpected response.");
  }
  if (!response.ok)
    throw Error(
      typeof result.detail === "string"
        ? result.detail
        : JSON.stringify(result.detail),
    );
  return result;
}
/** Switch visible pages without reloading; refresh pages that use saved data. */
function show(page) {
  document
    .querySelectorAll(".page")
    .forEach((item) => (item.hidden = item.id !== page));
  document
    .querySelectorAll("#navigation button")
    .forEach((button) =>
      button.classList.toggle("active", button.dataset.page === page),
    );
  $("message").hidden = true;
  history.replaceState(null, "", "#" + page);
  if (page === "overview") loadOverview();
  if (page === "history") loadHistory();
  if (page === "policy") loadPolicy();
  window.scrollTo(0, 0);
}
function badge(priority) {
  return `<span class="badge ${priority.startsWith("Priority") ? "high" : priority.startsWith("Manual") ? "medium" : ""}">${escapeHtml(priority)}</span>`;
}
function bar(label, count, total, tone) {
  return `<div class="bar-row"><span>${escapeHtml(label)}</span><div class="bar ${tone}"><i style="width:${total ? (count / total) * 100 : 0}%"></i></div><strong>${count.toLocaleString()}</strong></div>`;
}
/** Build dashboard cards and charts from actual saved account summaries. */
async function loadOverview() {
  try {
    const data = await api("/api/overview"),
      c = data.counts;
    const items = [
      ["Total accounts analyzed", c.total],
      ["High-risk accounts", c.high],
      ["Medium-risk accounts", c.medium],
      ["Low-risk accounts", c.low],
      ["Predicted defaults", c.defaults],
      ["Portfolio exposure", "N/A"],
    ];
    $("kpis").innerHTML = items
      .map(
        ([label, value]) =>
          `<div class="kpi"><span>${label}</span><strong>${typeof value === "number" ? value.toLocaleString() : value}</strong></div>`,
      )
      .join("");
    $("risk-chart").innerHTML =
      bar("Low", c.low, c.total, "low") +
      bar("Medium", c.medium, c.total, "medium") +
      bar("High", c.high, c.total, "high");
    $("default-chart").innerHTML =
      bar("Flagged", c.defaults, c.total, "high") +
      bar("Not flagged", c.total - c.defaults, c.total, "");
    $("recent-rows").innerHTML =
      data.recent
        .map(
          (row) =>
            `<tr><td>${escapeHtml(row.account)}</td><td>${percent(row.default_probability)}</td><td>${escapeHtml(row.risk_category)}</td><td>${badge(row.review_priority)}</td></tr>`,
        )
        .join("") || '<tr><td colspan="4">No accounts analyzed yet.</td></tr>';
    $("top-status").textContent =
      data.storage === "MySQL"
        ? "Shared anonymized demo records · MySQL"
        : "Temporary server records";
  } catch (error) {
    notify(error.message, true);
  }
}
/** Generate the same three fields for each of the six statement months. */
function makeMonths() {
  for (let i = 1; i <= 6; i++) {
    const row = document.createElement("div");
    row.className = "month-row";
    row.innerHTML = `<b>Month ${i}</b><label>Repayment status<select name="PAY_${i}" required><option value="">Choose a status</option><option value="-1">Paid on time</option><option value="0">Revolving balance / no delay</option>${Array.from({ length: 8 }, (_, n) => `<option value="${n + 1}">${n + 1} month${n ? "s" : ""} late</option>`).join("")}</select></label><label>Bill (INR)<input name="BILL_AMT${i}" type="number" step="0.01" required placeholder="Bill amount"></label><label>Paid (INR)<input name="PAY_AMT${i}" type="number" min="0" step="0.01" required placeholder="Payment amount"></label>`;
    $("months").append(row);
  }
}
/** Present a scored account's source amounts in INR for officer verification. */
function historyTable(account) {
  return `<div class="table-wrap"><table><thead><tr><th>Month</th><th>Repayment status</th><th>Bill</th><th>Paid</th></tr></thead><tbody>${Array.from(
    { length: 6 },
    (_, n) => {
      const i = n + 1,
        v = account["PAY_" + i];
      return `<tr><td>${i}${i === 1 ? " · latest" : ""}</td><td>${v === -1 ? "Paid on time" : v === -2 ? "No spending recorded" : v === 0 ? "Revolving / no delay" : v + " month(s) late"}</td><td>${money(account["BILL_AMT" + i])}</td><td>${money(account["PAY_AMT" + i])}</td></tr>`;
    },
  ).join("")}</tbody></table></div>`;
}
/** Score one account, unless an upload endpoint already returned its score. */
async function analyze(account, source, presaved = null) {
  try {
    const result =
      presaved ||
      (await api("/api/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ account, source, low_cutoff: state.low }),
      }));
    state.last = result;
    const reasons = result.reasons.length
      ? `<h3>Points to check</h3><ul>${result.reasons.map((r) => `<li>${escapeHtml(r.text)} — ${r.impact >= 0 ? "raised" : "lowered"} the estimate by ${(Math.abs(r.impact) * 100).toFixed(1)} percentage points</li>`).join("")}</ul>`
      : '<p class="muted">Individual model attributions are unavailable for this account.</p>';
    $("single-result").innerHTML =
      `<article class="panel"><div class="result-head"><div><h2>Review summary</h2><p class="muted">Estimated chance of default next month</p></div>${badge(result.review_priority)}</div><div class="result-number">${percent(result.default_probability)}</div><div class="meter"><i style="width:${result.default_probability * 100}%"></i></div><p class="muted">${result.risk_band} risk band · ${result.prediction} at the saved ${thresholdText(result.threshold)} review cutoff. This is not a lending decision.</p><div class="metrics"><div>Review priority<strong>${escapeHtml(result.review_priority)}</strong></div><div>Approximate expected loss<strong>${money(result.estimated_loss_inr_approx)}</strong></div><div>Credit limit<strong>${money(result.account.LIMIT_BAL)}</strong></div></div>${result.paid_on_time_scenario != null ? `<p>If the latest repayment were paid on time, the estimate would be ${percent(result.paid_on_time_scenario)}. This is a model scenario, not a promise.</p>` : ""}<p class="muted">SHAP points show model associations, not causes or official lending reasons.</p>${reasons}<h3>Six-month history</h3>${historyTable(result.account)}<button id="save-result">Save result to history</button><button class="secondary" onclick="window.print()">Print or save as PDF</button></article>`;
    $("single-result").hidden = false;
    $("save-result").onclick = async () => {
      try {
        await api("/api/history", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            account: result.account,
            source,
            low_cutoff: state.low,
          }),
        });
        notify("Result saved to prediction history.");
      } catch (error) {
        notify(error.message, true);
      }
    };
    $("single-result").scrollIntoView({ behavior: "smooth" });
  } catch (error) {
    notify(error.message, true);
  }
}
/** Find exact customer IDs in the selected CSV; let officers resolve duplicates. */
async function lookupAccount() {
  const file = $("search-file").files[0],
    id = $("search-id").value;
  if (!file) {
    notify("Upload a customer CSV before searching.", true);
    return;
  }
  const form = new FormData();
  form.append("file", file);
  try {
    const result = await api(
      "/api/lookup?customer_id=" + encodeURIComponent(id),
      { method: "POST", body: form },
    );
    $("search-matches").innerHTML =
      `<p>${result.duplicate ? "Several exact matches were found. Choose the correct row." : "Account found. Check its history before analyzing."}</p>` +
      result.matches
        .map(
          (match, index) =>
            `<button class="secondary" data-match="${index}">CSV row ${match.csv_row} · ${escapeHtml(match.account.ID)} · ${money(match.account.LIMIT_BAL)}</button>`,
        )
        .join("");
    $("search-matches")
      .querySelectorAll("[data-match]")
      .forEach(
        (button) =>
          (button.onclick = () => {
            const account =
              result.matches[Number(button.dataset.match)].account;
            $("search-matches").innerHTML =
              `<h3>Account ${escapeHtml(account.ID)}</h3><p>Credit limit: ${money(account.LIMIT_BAL)} · Latest bill: ${money(account.BILL_AMT1)}</p>${historyTable(account)}<button id="analyze-match">Analyze credit risk</button>`;
            $("analyze-match").onclick = () =>
              analyze(account, "CSV ID search");
          }),
      );
  } catch (error) {
    notify(error.message, true);
  }
}
/** Send a one-row CSV to FastAPI for validation and scoring. */
async function analyzeSingleFile() {
  const file = $("single-file").files[0];
  if (!file) {
    notify("Choose a one-row CSV first.", true);
    return;
  }
  try {
    const form = new FormData();
    form.append("file", file);
    const result = await api("/api/single?low_cutoff=" + state.low, {
      method: "POST",
      body: form,
    });
    await analyze(result.account, "Single CSV", result);
  } catch (error) {
    notify(error.message, true);
  }
}
/** Score a CSV queue and keep returned rows available for filtering/export. */
async function runBatch() {
  const file = $("batch-file").files[0];
  if (!file) {
    notify("Choose a CSV file first.", true);
    return;
  }
  const form = new FormData();
  form.append("file", file);
  const cap = $("capacity").value;
  let url = "/api/batch?low_cutoff=" + state.low;
  if (cap !== "") url += "&manual_capacity=" + encodeURIComponent(cap);
  try {
    const result = await api(url, { method: "POST", body: form });
    state.batch = result.rows.sort(
      (a, b) => b.default_probability - a.default_probability || a.csv_row - b.csv_row,
    );
    const s = result.summary;
    $("batch-results").hidden = false;
    $("batch-results").innerHTML =
      `<div class="panel"><h2>File summary</h2><div class="metrics"><div>Accounts<strong>${s.total.toLocaleString()}</strong></div><div>Priority reviews<strong>${s.priority.toLocaleString()}</strong></div><div>Average default estimate<strong>${percent(s.average_probability)}</strong></div></div><p class="muted">Approximate expected loss: ${money(s.estimated_loss_inr_approx)}. Assumes credit limit as exposure and 60% loss given default.</p><p class="muted">Results are sorted by default estimate, highest percentage first. The scored CSV uses the same order.</p><label>Review priority<select id="queue-filter"><option>All</option><option>Priority review</option><option>Manual review</option><option>Routine review</option></select></label><label>Find exact ID or CSV row<input id="queue-search" placeholder="Optional"></label><div class="table-wrap"><table><thead><tr><th>CSV row</th><th>Customer ID</th><th>Review priority</th><th>Default estimate</th><th>Approx. expected loss</th><th></th></tr></thead><tbody id="queue-rows"></tbody></table></div><button id="download-scored">Download scored CSV</button> <button id="save-batch-history" class="secondary">Save results to history</button></div><div id="batch-detail"></div>`;
    $("queue-filter").onchange = renderQueue;
    $("queue-search").oninput = renderQueue;
    $("download-scored").onclick = downloadScored;
    $("save-batch-history").onclick = async () => {
      const upload = new FormData();
      upload.append("file", file);
      try {
        const saved = await api(
          "/api/batch/history?low_cutoff=" + result.low_cutoff,
          { method: "POST", body: upload },
        );
        notify(`Saved ${saved.saved} results to history.`);
      } catch (error) {
        notify(error.message, true);
      }
    };
    renderQueue();
    $("batch-results").scrollIntoView({ behavior: "smooth" });
  } catch (error) {
    notify(error.message, true);
  }
}
/** Filter the already-scored queue without another model request. */
function renderQueue() {
  const filter = $("queue-filter").value,
    query = $("queue-search").value.trim();
  const rows = state.batch
    .filter(
      (row) =>
        (filter === "All" || row.review_priority === filter) &&
        (!query ||
          String(row.ID ?? "") === query ||
          String(row.csv_row) === query),
    );
  $("queue-rows").innerHTML =
    rows
      .slice(0, 500)
      .map(
        (row) =>
          `<tr><td>${row.csv_row}</td><td>${escapeHtml(row.ID ?? "—")}</td><td>${badge(row.review_priority)}</td><td>${percent(row.default_probability)}</td><td>${money(row.estimated_loss_inr_approx)}</td><td><button class="secondary" data-row="${row.csv_row}">History</button></td></tr>`,
      )
      .join("") || '<tr><td colspan="6">No matching accounts.</td></tr>';
  $("queue-rows")
    .querySelectorAll("[data-row]")
    .forEach(
      (button) =>
        (button.onclick = () => {
          const row = state.batch.find(
            (x) => x.csv_row === Number(button.dataset.row),
          );
          $("batch-detail").innerHTML =
            `<article class="panel"><h2>Six-month history · row ${row.csv_row}</h2>${historyTable(row)}</article>`;
          $("batch-detail").scrollIntoView({ behavior: "smooth" });
        }),
    );
}
/** Download a generated CSV from browser memory; uploads are not retained here. */
function download(name, content, type = "text/csv") {
  const link = document.createElement("a");
  link.href = URL.createObjectURL(new Blob([content], { type }));
  link.download = name;
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 1000);
}
/** Export all scored rows, including the six months supplied by the officer. */
function downloadScored() {
  const rows = state.batch,
    head = [
      "csv_row",
      "ID",
      ...state.config.model_columns,
      "default_probability",
      "review_priority",
      "prediction",
      "estimated_loss_inr_approx",
    ];
  download(
    "scored_customers.csv",
    [
      head.join(","),
      ...rows.map((row) =>
        head.map((key) => JSON.stringify(row[key] ?? "")).join(","),
      ),
    ].join("\n"),
  );
}
/** Recalculate the validation cost curve when hypothetical costs change. */
async function loadPolicy() {
  try {
    const fp = Number($("cost-fp").value),
      fn = Number($("cost-fn").value),
      selected = Number($("chosen-threshold").value);
    $("threshold-label").value = thresholdText(selected);
    const result = await api("/api/policy", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        cost_fp: fp,
        cost_fn: fn,
        selected_threshold: selected,
      }),
    });
    $("policy-results").innerHTML =
      `<div class="panel"><h2>Validation result</h2><div class="metrics"><div>Lowest-cost cutoff<strong>${thresholdText(result.optimal_threshold)}</strong></div><div>Missed defaults at selected cutoff<strong>${result.selected.false_negative}</strong></div><div>False alarms at selected cutoff<strong>${result.selected.false_positive}</strong></div></div><p>Estimated business cost at ${thresholdText(selected)}: <strong>${result.selected.total_cost.toLocaleString()} assumed units</strong>.</p><p class="muted">Theoretical break-even: ${result.theoretical_threshold == null ? "N/A" : thresholdText(result.theoretical_threshold, 4)}. This formula assumes calibrated probabilities; the measured minimum uses validation data.</p><h3>Assumed 2 × 2 cost matrix</h3><div class="table-wrap"><table><tr><th>Actual outcome</th><th>Not flagged</th><th>Flagged</th></tr><tr><td>No default</td><td>0</td><td>${fp.toLocaleString()}</td></tr><tr><td>Default</td><td>${fn.toLocaleString()}</td><td>0</td></tr></table></div><h3>Threshold versus cost</h3><canvas id="cost-canvas" width="720" height="230"></canvas><h3>Cost ratio sensitivity</h3><div class="table-wrap"><table><tr><th>Missed-default / false-alarm cost</th><th>Best validation cutoff</th></tr>${result.sensitivity.map((row) => `<tr><td>${row.FN_to_FP_ratio}:1</td><td>${thresholdText(row.best_threshold)}</td></tr>`).join("")}</table></div></div>`;
    drawCurve(result.curve, result.optimal_threshold, selected);
  } catch (error) {
    notify(error.message, true);
  }
}
/** Draw the measured cost curve and mark the optimal and chosen cutoffs. */
function drawCurve(points, best, chosen) {
  const canvas = $("cost-canvas"),
    ctx = canvas.getContext("2d"),
    w = canvas.width,
    h = canvas.height,
    pad = 35,
    max = Math.max(...points.map((p) => p.total_cost), 1),
    min = Math.min(...points.map((p) => p.total_cost));
  ctx.clearRect(0, 0, w, h);
  ctx.strokeStyle = "#ccd8d0";
  ctx.beginPath();
  ctx.moveTo(pad, 8);
  ctx.lineTo(pad, h - pad);
  ctx.lineTo(w - 8, h - pad);
  ctx.stroke();
  ctx.strokeStyle = "#286b52";
  ctx.lineWidth = 2;
  ctx.beginPath();
  points.forEach((p, i) => {
    const x = pad + p.threshold * (w - pad - 10),
      y = h - pad - ((p.total_cost - min) / (max - min || 1)) * (h - pad - 18);
    i ? ctx.lineTo(x, y) : ctx.moveTo(x, y);
  });
  ctx.stroke();
  [
    [best, "#2c8a54"],
    [chosen, "#cc842f"],
  ].forEach(([v, color]) => {
    ctx.strokeStyle = color;
    ctx.setLineDash([4, 4]);
    ctx.beginPath();
    const x = pad + v * (w - pad - 10);
    ctx.moveTo(x, 8);
    ctx.lineTo(x, h - pad);
    ctx.stroke();
  });
  ctx.setLineDash([]);
  ctx.fillStyle = "#567064";
  ctx.font = "12px Segoe UI";
  ctx.fillText("0", pad, h - 9);
  ctx.fillText("1", w - 15, h - 9);
  ctx.fillText("Assumed cost", pad + 7, 17);
}
/** Load only results the officer explicitly saved to history. */
async function loadHistory() {
  try {
    state.history = (await api("/api/history")).rows;
    renderHistory();
  } catch (error) {
    notify(error.message, true);
  }
}
/** Search saved history locally after the API has returned it. */
function renderHistory() {
  const query = $("history-search").value.toLowerCase();
  $("history-rows").innerHTML =
    state.history
      .filter(
        (row) =>
          !query ||
          row.account.toLowerCase().includes(query) ||
          row.source.toLowerCase().includes(query),
      )
      .map(
        (row) =>
          `<tr><td>${escapeHtml(row.saved_at)}</td><td>${escapeHtml(row.source)}</td><td>${escapeHtml(row.account)}</td><td>${percent(row.default_probability)}</td><td>${badge(row.review_priority)}</td></tr>`,
      )
      .join("") || '<tr><td colspan="5">No saved results.</td></tr>';
}
// Reviewed educational answers; this assistant does not call an AI service.
const answers = {
  "Why might an account be high risk?":
    "Recorded delays, statement balances and payments may affect the estimate. Review an account to see its model attributions. They are associations, not causes.",
  "What does the default percentage mean?":
    "It estimates the chance of default next month for an account with these recorded inputs. It is uncertain and is not an official credit score.",
  "Which details affect the estimate?":
    "The model uses credit limit and six months of repayment statuses, bills and payments, plus summaries derived from them. ID and demographic fields are not model inputs.",
  "What do review priorities mean?":
    "Routine, manual and priority are queues for officer review. None approves or rejects credit.",
  "How can someone improve financial readiness?":
    "General habits include paying on time, managing balances and checking credit reports for mistakes. No action guarantees a changed estimate.",
  "Why is portfolio exposure N/A?":
    "The file has credit limits and bills, but no verified outstanding loan balance. We do not present those fields as actual exposure.",
  "What if a statement amount is wrong?":
    "Correct the source CSV or manual entry and analyze again. The latest dashboard score is updated; saved history remains a separate record.",
  "Is this a lending decision?":
    "No. This is an educational risk estimate and review priority. An officer must review the full record and make any lending decision.",
};
/** Connect buttons and forms to the page functions above. */
function bind() {
  document
    .querySelectorAll("[data-page]")
    .forEach((b) => (b.onclick = () => show(b.dataset.page)));
  document
    .querySelectorAll("[data-go]")
    .forEach((b) => (b.onclick = () => show(b.dataset.go)));
  $("manual-form").onsubmit = (e) => {
    e.preventDefault();
    const form = new FormData(e.target),
      account = {};
    for (const [key, value] of form) account[key] = Number(value);
    analyze(account, "Manual entry");
  };
  $("search-button").onclick = lookupAccount;
  $("search-clear").onclick = () => {
    $("search-id").value = "";
    $("search-matches").innerHTML = "";
  };
  $("single-button").onclick = analyzeSingleFile;
  $("batch-button").onclick = runBatch;
  $("sample-button").onclick = () => {
    const n = Number($("sample-count").value);
    if (!Number.isInteger(n) || n < 1 || n > 500) {
      notify("Choose 1 to 500 accounts.", true);
      return;
    }
    location.href = "/api/sample?count=" + n;
  };
  $("policy-button").onclick = loadPolicy;
  $("chosen-threshold").oninput = () => {
    $("threshold-label").value = thresholdText($("chosen-threshold").value);
  };
  $("history-search").oninput = renderHistory;
  $("history-download").onclick = () => {
    const head = [
      "saved_at",
      "source",
      "account",
      "default_probability",
      "review_priority",
    ];
    download(
      "prediction_history.csv",
      [
        head.join(","),
        ...state.history.map((row) =>
          head.map((k) => JSON.stringify(row[k] ?? "")).join(","),
        ),
      ].join("\n"),
    );
  };
  $("question").innerHTML += [...Object.keys(answers)]
    .map((q) => `<option>${escapeHtml(q)}</option>`)
    .join("");
  $("ask-button").onclick = () => {
    $("answer").textContent =
      answers[$("question").value] || "Choose a question first.";
  };
}
/** Read saved model settings once, then initialize the interface. */
async function start() {
  try {
    state.config = await api("/api/config");
    state.low = state.config.low_cutoff;
    $("cost-fp").value = state.config.cost_fp;
    $("cost-fn").value = state.config.cost_fn;
    $("chosen-threshold").value = state.config.threshold;
    makeMonths();
    bind();
    show(
      [
        "overview",
        "single",
        "batch",
        "policy",
        "history",
        "assistant",
      ].includes(location.hash.slice(1))
        ? location.hash.slice(1)
        : "overview",
    );
  } catch (error) {
    notify(error.message, true);
  }
}
start();
