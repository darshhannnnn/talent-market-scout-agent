(function () {
  "use strict";

  const PIPELINE_NODES = [
    "intake",
    "assess_clarity",
    "clarify",
    "plan_search",
    "fetch_postings",
    "clean_dedupe",
    "analyse",
    "write_brief",
    "render_outputs",
  ];

  const searchForm = document.getElementById("search-form");
  const requestInput = document.getElementById("request-input");
  const runBtn = document.getElementById("run-btn");
  const runBtnLabel = runBtn.querySelector(".btn-label");
  const runBtnSpinner = runBtn.querySelector(".btn-spinner");
  const sampleSelect = document.getElementById("sample-select");
  const sampleModeBadge = document.getElementById("sample-mode-badge");
  const statusBanner = document.getElementById("status-banner");

  const pipelineSection = document.getElementById("pipeline-section");
  const pipelineStepper = document.getElementById("pipeline-stepper");
  const broadenBadge = document.getElementById("broaden-badge");
  const threadChip = document.getElementById("thread-chip");
  const countsChip = document.getElementById("counts-chip");

  const clarifySection = document.getElementById("clarify-section");
  const clarifyThreadNote = document.getElementById("clarify-thread-note");
  const clarifyRoundBadge = document.getElementById("clarify-round-badge");
  const clarifyForm = document.getElementById("clarify-form");
  const clarifyQuestionsEl = document.getElementById("clarify-questions");
  const clarifySubmitBtn = document.getElementById("clarify-submit-btn");

  const briefSection = document.getElementById("brief-section");
  const dataLimitedBadge = document.getElementById("data-limited-badge");
  const briefRoleMeta = document.getElementById("brief-role-meta");
  const outlookBadgeCard = document.getElementById("outlook-badge-card");
  const outlookRating = document.getElementById("outlook-rating");
  const outlookReason = document.getElementById("outlook-reason");
  const briefSummary = document.getElementById("brief-summary");

  const kpiRelevant = document.getElementById("kpi-relevant");
  const kpiEmployers = document.getElementById("kpi-employers");
  const kpiRecency = document.getElementById("kpi-recency");
  const kpiPay = document.getElementById("kpi-pay");
  const insightsGrid = document.getElementById("insights-grid");
  const salaryWarningBadge = document.getElementById("salary-warning-badge");
  const salaryViz = document.getElementById("salary-viz");
  const skillsNoteBadge = document.getElementById("skills-note-badge");
  const skillsBars = document.getElementById("skills-bars");
  const employersSection = document.getElementById("employers-section");
  const employersBars = document.getElementById("employers-bars");
  const runNotesBody = document.getElementById("run-notes-body");

  const downloadJsonBtn = document.getElementById("download-json-btn");
  const downloadMdBtn = document.getElementById("download-md-btn");
  const copySummaryBtn = document.getElementById("copy-summary-btn");
  const newSearchBtn = document.getElementById("new-search-btn");

  let activeThreadId = null;
  let lastBrief = null;
  let lastMarkdown = "";
  let isBusy = false;
  const nodeStates = {};

  function setBusy(busy) {
    isBusy = busy;
    runBtn.disabled = busy;
    sampleSelect.disabled = busy;
    clarifySubmitBtn.disabled = busy;
    runBtnLabel.textContent = busy ? "Running..." : "Run Scout";
    runBtnSpinner.classList.toggle("hidden", !busy);
  }

  function showBanner(kind, message) {
    statusBanner.className = `banner banner-${kind}`;
    statusBanner.textContent = message;
    statusBanner.classList.remove("hidden");
  }

  function clearBanner() {
    statusBanner.classList.add("hidden");
    statusBanner.textContent = "";
  }

  function resetViews(sampleMode) {
    clearBanner();
    sampleModeBadge.classList.toggle("hidden", !sampleMode);
    clarifySection.classList.add("hidden");
    briefSection.classList.add("hidden");
    pipelineSection.classList.remove("hidden");
    broadenBadge.classList.add("hidden");
    threadChip.classList.add("hidden");
    countsChip.classList.add("hidden");
    lastBrief = null;
    lastMarkdown = "";

    for (const name of PIPELINE_NODES) {
      nodeStates[name] = { status: "pending", summary: "" };
    }
    renderStepper();
  }

  function iconForStatus(status) {
    if (status === "done") return "\u2713";
    if (status === "paused") return "\u23F8";
    if (status === "running") return "\u25CF";
    if (status === "skipped") return "\u2014";
    return "\u2022";
  }

  function renderStepper() {
    pipelineStepper.replaceChildren();
    for (const name of PIPELINE_NODES) {
      const state = nodeStates[name] || { status: "pending", summary: "" };
      const li = document.createElement("li");
      li.className = `step-item status-${state.status}`;

      const head = document.createElement("div");
      head.className = "step-head";

      const title = document.createElement("span");
      title.className = "step-name";
      title.textContent = name;

      const icon = document.createElement("span");
      icon.className = "step-icon";
      icon.setAttribute("aria-label", state.status);
      icon.textContent = iconForStatus(state.status);

      head.append(title, icon);
      li.appendChild(head);

      const summary = document.createElement("p");
      summary.className = "step-summary";
      summary.textContent = state.summary || (state.status === "skipped" ? "Skipped (request clear)" : state.status);
      li.appendChild(summary);

      pipelineStepper.appendChild(li);
    }
  }

  function summarizeNodeUpdate(nodeName, summaryLines, counts) {
    if (nodeName === "clean_dedupe" && counts) {
      return `fetched ${counts.fetched_count || 0} · unique ${counts.unique_count || 0} · relevant ${counts.relevant_count || 0}`;
    }
    if (Array.isArray(summaryLines) && summaryLines.length > 0) {
      const line = String(summaryLines[summaryLines.length - 1]);
      return line.length > 100 ? line.slice(0, 97) + "..." : line;
    }
    return "Completed";
  }

  function updateCountsChip(counts) {
    if (!counts) return;
    countsChip.textContent = `fetched=${counts.fetched_count || 0} unique=${counts.unique_count || 0} relevant=${counts.relevant_count || 0}`;
    countsChip.classList.remove("hidden");
    if ((counts.retry_count || 0) > 0) {
      broadenBadge.textContent = `Broaden Retry ${counts.retry_count}`;
      broadenBadge.classList.remove("hidden");
    }
  }

  function handleNodeEvent(evt) {
    const nodeName = evt.node;
    updateCountsChip(evt.counts);
    if (nodeName === "broaden_search") {
      broadenBadge.textContent = `Broaden Retry ${(evt.counts && evt.counts.retry_count) || 1}`;
      broadenBadge.classList.remove("hidden");
      return;
    }
    if (nodeName === "plan_search" && nodeStates.clarify && nodeStates.clarify.status === "pending") {
      nodeStates.clarify = { status: "skipped", summary: "Skipped (clear request)" };
    }
    const summaryText = summarizeNodeUpdate(nodeName, evt.summary, evt.counts);
    if (nodeStates[nodeName]) {
      nodeStates[nodeName] = { status: "done", summary: summaryText };
    }
    const idx = PIPELINE_NODES.indexOf(nodeName);
    if (idx >= 0 && idx + 1 < PIPELINE_NODES.length) {
      const nextNode = PIPELINE_NODES[idx + 1];
      if (nodeStates[nextNode] && nodeStates[nextNode].status === "pending") {
        nodeStates[nextNode] = { status: "running", summary: "Running..." };
      }
    }
    renderStepper();
  }

  function handleInterruptEvent(evt) {
    activeThreadId = evt.thread_id;
    threadChip.textContent = `thread: ${evt.thread_id}`;
    threadChip.classList.remove("hidden");

    nodeStates.clarify = { status: "paused", summary: "Waiting for user clarification" };
    renderStepper();

    clarifyThreadNote.textContent = `Resuming on thread ${evt.thread_id}`;
    clarifyRoundBadge.textContent = `Round ${evt.round || 1}`;
    clarifyQuestionsEl.replaceChildren();

    (evt.questions || []).forEach((q, idx) => {
      const wrap = document.createElement("div");
      wrap.className = "clarify-field";

      const label = document.createElement("label");
      const inputId = `clarify-ans-${idx}`;
      label.setAttribute("for", inputId);
      label.textContent = `${idx + 1}. ${q}`;

      const input = document.createElement("input");
      input.type = "text";
      input.id = inputId;
      input.name = inputId;
      input.required = true;
      input.maxLength = 300;
      input.placeholder = "Type your answer...";

      wrap.append(label, input);
      clarifyQuestionsEl.appendChild(wrap);
    });

    clarifySection.classList.remove("hidden");
    const firstInput = clarifyQuestionsEl.querySelector("input");
    if (firstInput) firstInput.focus();
  }

  function formatNumber(val) {
    if (val === null || val === undefined || Number.isNaN(Number(val))) return "-";
    return Number(val).toLocaleString(undefined, { maximumFractionDigits: 0 });
  }

  function renderBrief(payload) {
    const brief = payload.brief;
    const analysis = payload.analysis || {};
    const demand = analysis.demand || {};
    const comp = analysis.compensation || {};
    const skillsList = (analysis.skills && analysis.skills.skills) || [];
    const graphTrace = payload.graph_trace || {};

    lastBrief = brief;
    lastMarkdown = payload.markdown || "";

    clarifySection.classList.add("hidden");
    briefSection.classList.remove("hidden");

    if (payload.thread_id || graphTrace.thread_id) {
      threadChip.textContent = `thread: ${payload.thread_id || graphTrace.thread_id}`;
      threadChip.classList.remove("hidden");
    }
    updateCountsChip({
      fetched_count: graphTrace.fetched_count ?? brief.run_notes.postings_fetched,
      unique_count: graphTrace.unique_count ?? brief.run_notes.postings_analysed,
      relevant_count: graphTrace.relevant_count ?? brief.run_notes.postings_analysed,
      retry_count: graphTrace.retry_count ?? 0,
    });

    const rn = brief.run_notes || {};
    const rec = brief.recommendations || {};
    dataLimitedBadge.classList.toggle("hidden", !rn.data_limited);
    briefRoleMeta.textContent = `${rec.job_title || "Target Role"} · Request: "${rn.original_request || ""}"`;
    briefSummary.textContent = brief.summary || "";

    if ((rn.postings_analysed || 0) === 0) {
      showBanner("warn", "No data retrieved for this query. Review Run Notes below for API details.");
    }

    const outlook = brief.hiring_outlook || {};
    outlookRating.textContent = outlook.rating || "-";
    outlookReason.textContent = outlook.reason || "";
    outlookBadgeCard.className = "outlook-pill";
    if (outlook.rating === "Favourable") {
      outlookBadgeCard.classList.add("outlook-favourable");
    } else if (outlook.rating === "Hard to fill") {
      outlookBadgeCard.classList.add("outlook-hard");
    } else {
      outlookBadgeCard.classList.add("outlook-competitive");
    }

    const relevantCount = rn.postings_analysed ?? 0;
    const recencyInsight = (brief.insights || []).find((i) => i.metric === "recency_14d");
    const compInsight = (brief.insights || []).find((i) => i.metric === "compensation");

    const uniqueEmp =
      demand.unique_employer_count ??
      (() => {
        const empIns = (brief.insights || []).find((i) => i.metric === "employer_breadth");
        const m = empIns && empIns.text.match(/spans\s+(\d+)\s+unique/i);
        return m ? Number(m[1]) : "-";
      })();

    const within14Pct =
      relevantCount > 0 && recencyInsight
        ? `${((recencyInsight.n_postings / relevantCount) * 100).toFixed(1)}%`
        : "0%";
    const nDisclosed = comp.n_disclosed ?? (compInsight ? compInsight.n_postings : 0);
    const payPct =
      comp.pct_disclosed !== undefined
        ? `${Number(comp.pct_disclosed).toFixed(1)}%`
        : relevantCount > 0
          ? `${((nDisclosed / relevantCount) * 100).toFixed(1)}%`
          : "0%";

    kpiRelevant.textContent = formatNumber(relevantCount);
    kpiEmployers.textContent = uniqueEmp === "-" ? "-" : formatNumber(uniqueEmp);
    kpiRecency.textContent = within14Pct;
    kpiPay.textContent = payPct;

    insightsGrid.replaceChildren();
    for (const ins of brief.insights || []) {
      const card = document.createElement("article");
      card.className = "insight-card";

      const meta = document.createElement("div");
      meta.className = "insight-meta";

      const tag = document.createElement("span");
      tag.className = "metric-tag";
      tag.textContent = ins.metric;

      const pill = document.createElement("span");
      const confLower = String(ins.confidence || "Low").toLowerCase();
      pill.className = `conf-pill conf-${confLower}`;
      pill.textContent = ins.confidence;
      pill.title = ins.confidence_reason || "";

      meta.append(tag, pill);

      const text = document.createElement("p");
      text.className = "insight-text";
      text.textContent = ins.text;

      const foot = document.createElement("div");
      foot.className = "insight-foot";
      foot.textContent = `Backing postings: n=${ins.n_postings} · ${ins.confidence_reason || ""}`;

      card.append(meta, text, foot);
      insightsGrid.appendChild(card);
    }

    // Salary Band visualization
    const sb = rec.salary_band || {};
    salaryViz.replaceChildren();
    if (sb.basis && /indicative/i.test(sb.basis)) {
      const labelMatch = sb.basis.match(/indicative\s*\([^)]+\)/i);
      salaryWarningBadge.textContent = labelMatch ? labelMatch[0] : `indicative (${nDisclosed} postings)`;
      salaryWarningBadge.classList.remove("hidden");
    } else {
      salaryWarningBadge.classList.add("hidden");
    }

    if (sb.min !== null && sb.min !== undefined && sb.max !== null && sb.max !== undefined) {
      const rangeMin = comp.min !== null && comp.min !== undefined ? Math.min(comp.min, sb.min) : sb.min;
      const rangeMax = comp.max !== null && comp.max !== undefined ? Math.max(comp.max, sb.max) : sb.max;
      const span = Math.max(1, rangeMax - rangeMin);
      const leftPct = Math.max(0, Math.min(100, ((sb.min - rangeMin) / span) * 100));
      const widthPct = Math.max(6, Math.min(100 - leftPct, ((sb.max - sb.min) / span) * 100));

      const numbers = document.createElement("div");
      numbers.className = "salary-numbers";
      const q1El = document.createElement("span");
      q1El.textContent = `Q1: ${sb.currency} ${formatNumber(sb.min)}`;
      const q3El = document.createElement("span");
      q3El.textContent = `Q3: ${sb.currency} ${formatNumber(sb.max)}`;
      numbers.append(q1El, q3El);

      const track = document.createElement("div");
      track.className = "salary-track";
      const fill = document.createElement("div");
      fill.className = "salary-fill";
      fill.style.left = `${leftPct}%`;
      fill.style.width = `${widthPct}%`;
      track.appendChild(fill);

      if (comp.median !== null && comp.median !== undefined) {
        const medPct = Math.max(0, Math.min(100, ((comp.median - rangeMin) / span) * 100));
        const pin = document.createElement("div");
        pin.className = "salary-median-pin";
        pin.style.left = `${medPct}%`;
        pin.title = `Median: ${sb.currency} ${formatNumber(comp.median)}`;
        track.appendChild(pin);
      }

      salaryViz.append(numbers, track);
      if (comp.median !== null && comp.median !== undefined) {
        const medText = document.createElement("p");
        medText.className = "salary-median-label";
        medText.textContent = `Median (${sb.period || "annual"}): ${sb.currency} ${formatNumber(comp.median)}`;
        salaryViz.appendChild(medText);
      }
      const basisP = document.createElement("p");
      basisP.className = "salary-basis";
      basisP.textContent = sb.basis || "";
      salaryViz.appendChild(basisP);
    } else {
      const noSal = document.createElement("p");
      noSal.className = "muted-text";
      noSal.textContent = `No disclosed salaries available (${sb.basis || "0 postings"}).`;
      salaryViz.appendChild(noSal);
    }

    // Top Skills bars
    skillsNoteBadge.textContent = rec.skills_note || "Lower bound from truncated snippets";
    skillsBars.replaceChildren();
    const skillRows =
      skillsList.length > 0
        ? skillsList.slice(0, 10)
        : (rec.top_skills || []).map((name) => ({ skill: name, count: 0, pct: 0 }));

    if (skillRows.length === 0) {
      const empty = document.createElement("p");
      empty.className = "muted-text";
      empty.textContent = "No concrete skills extracted.";
      skillsBars.appendChild(empty);
    } else {
      const maxCount = Math.max(1, ...skillRows.map((s) => Number(s.count || 0)));
      for (const s of skillRows) {
        const row = document.createElement("div");
        row.className = "bar-row";

        const label = document.createElement("span");
        label.className = "bar-label";
        label.textContent = s.skill;
        label.title = s.skill;

        const track = document.createElement("div");
        track.className = "bar-track";
        const fill = document.createElement("div");
        fill.className = "bar-fill";
        const width = s.count > 0 ? Math.max(6, (Number(s.count) / maxCount) * 100) : 12;
        fill.style.width = `${width}%`;
        track.appendChild(fill);

        const cnt = document.createElement("span");
        cnt.className = "bar-count";
        cnt.textContent = s.count > 0 ? `${s.count} (${s.pct}%)` : "listed";

        row.append(label, track, cnt);
        skillsBars.appendChild(row);
      }
    }

    // Top Employers bars
    const topEmployers = demand.top_employers || [];
    employersBars.replaceChildren();
    if (topEmployers.length > 0) {
      employersSection.classList.remove("hidden");
      const maxEmp = Math.max(1, ...topEmployers.map((e) => Number(e.count || 0)));
      for (const emp of topEmployers) {
        const row = document.createElement("div");
        row.className = "bar-row";

        const label = document.createElement("span");
        label.className = "bar-label";
        label.textContent = emp.employer;
        label.title = emp.employer;

        const track = document.createElement("div");
        track.className = "bar-track";
        const fill = document.createElement("div");
        fill.className = "bar-fill";
        fill.style.width = `${Math.max(6, (Number(emp.count) / maxEmp) * 100)}%`;
        track.appendChild(fill);

        const cnt = document.createElement("span");
        cnt.className = "bar-count";
        cnt.textContent = `${emp.count}`;

        row.append(label, track, cnt);
        employersBars.appendChild(row);
      }
    } else {
      employersSection.classList.add("hidden");
    }

    // Run Notes accordion
    runNotesBody.replaceChildren();
    const sections = [
      { title: "Original Request & Counts", items: [`Request: ${rn.original_request || ""}`, `Fetched / Analysed: ${rn.postings_fetched ?? 0} / ${rn.postings_analysed ?? 0}`, `Data Limited: ${Boolean(rn.data_limited)}`] },
      { title: "Clarification Questions", items: rn.clarification_questions && rn.clarification_questions.length ? rn.clarification_questions : ["None, request was clear"] },
      { title: "Clarification Answers", items: rn.clarification_answers && rn.clarification_answers.length ? rn.clarification_answers : ["None, request was clear"] },
      { title: "Assumptions", items: rn.assumptions || [] },
      { title: "Limitations", items: rn.limitations || [] },
      { title: "Failures / Fallbacks", items: rn.failures || [] },
      { title: "Full Run Log", items: payload.full_run_notes || [] },
    ];
    for (const sec of sections) {
      if (!sec.items || sec.items.length === 0) continue;
      const block = document.createElement("div");
      block.className = "notes-block";
      const h4 = document.createElement("h4");
      h4.textContent = sec.title;
      const ul = document.createElement("ul");
      for (const item of sec.items) {
        const li = document.createElement("li");
        li.textContent = String(item);
        ul.appendChild(li);
      }
      block.append(h4, ul);
      runNotesBody.appendChild(block);
    }
  }

  async function consumeSseResponse(response) {
    if (!response.ok) {
      let msg = `Request failed (${response.status})`;
      try {
        const errJson = await response.json();
        msg = errJson.detail || errJson.error || msg;
      } catch (_err) {
        // Keep generic message
      }
      throw new Error(msg);
    }

    const reader = response.body.getReader();
    const decoder = new TextDecoder("utf-8");
    let buffer = "";

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const chunks = buffer.split("\n\n");
      buffer = chunks.pop() || "";

      for (const chunk of chunks) {
        const dataLines = chunk
          .split("\n")
          .filter((l) => l.startsWith("data:"))
          .map((l) => l.slice(5).trim());
        if (dataLines.length === 0) continue;

        const evt = JSON.parse(dataLines.join("\n"));
        if (evt.type === "node") {
          handleNodeEvent(evt);
        } else if (evt.type === "interrupt") {
          handleInterruptEvent(evt);
        } else if (evt.type === "done") {
          renderBrief(evt);
        } else if (evt.type === "error") {
          showBanner("error", evt.message || "Run failed.");
        }
      }
    }
  }

  async function startLiveRun(requestText) {
    if (isBusy) return;
    resetViews(false);
    setBusy(true);
    nodeStates.intake = { status: "running", summary: "Starting..." };
    renderStepper();

    try {
      const resp = await fetch("/api/runs/start", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ request: requestText }),
      });
      await consumeSseResponse(resp);
    } catch (err) {
      showBanner("error", err.message || "Failed to execute run.");
    } finally {
      setBusy(false);
    }
  }

  async function resumeLiveRun(threadId, answers) {
    if (isBusy) return;
    setBusy(true);
    clarifySection.classList.add("hidden");
    nodeStates.clarify = { status: "running", summary: "Applying answers..." };
    renderStepper();

    try {
      const resp = await fetch("/api/runs/resume", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ thread_id: threadId, answers }),
      });
      await consumeSseResponse(resp);
    } catch (err) {
      showBanner("error", err.message || "Failed to resume clarification.");
    } finally {
      setBusy(false);
    }
  }

  async function replaySavedSample(name) {
    if (!name || isBusy) return;
    resetViews(true);
    setBusy(true);

    try {
      const resp = await fetch(`/api/samples/${encodeURIComponent(name)}`);
      if (!resp.ok) {
        const err = await resp.json().catch(() => ({}));
        throw new Error(err.detail || `Failed to load sample '${name}'.`);
      }
      const data = await resp.json();
      requestInput.value = data.request || "";

      const trace = data.graph_trace || {};
      const order = Array.isArray(trace.node_order) ? trace.node_order : [];
      const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
      const stepDelay = reducedMotion ? 0 : 120;

      if (!trace.interrupt_fired && nodeStates.clarify) {
        nodeStates.clarify = { status: "skipped", summary: "Skipped (clear request)" };
      }

      for (const nodeName of order) {
        if (nodeStates[nodeName]) {
          nodeStates[nodeName] = { status: "running", summary: "Replaying..." };
          renderStepper();
        }
        if (stepDelay > 0) {
          await new Promise((r) => setTimeout(r, stepDelay));
        }
        if (nodeName === "clarify" && trace.interrupt_fired && data.questions && data.questions.length) {
          nodeStates.clarify = {
            status: "done",
            summary: `Clarified (${data.answers ? data.answers.length : 0} answer(s))`,
          };
        } else if (nodeStates[nodeName]) {
          const note =
            nodeName === "clean_dedupe"
              ? `fetched ${trace.fetched_count || 0} · unique ${trace.unique_count || 0} · relevant ${trace.relevant_count || 0}`
              : "Replayed from sample";
          nodeStates[nodeName] = { status: "done", summary: note };
        }
        renderStepper();
      }

      renderBrief(data);
      showBanner("info", `Replaying saved sample "${name}" offline (zero live API calls).`);
    } catch (err) {
      showBanner("error", err.message || "Failed to replay saved sample.");
    } finally {
      setBusy(false);
    }
  }

  async function loadSamplesDropdown() {
    try {
      const resp = await fetch("/api/samples");
      if (!resp.ok) return;
      const data = await resp.json();
      for (const item of data.samples || []) {
        const opt = document.createElement("option");
        opt.value = item.name;
        opt.textContent = item.label || item.name;
        sampleSelect.appendChild(opt);
      }
    } catch (_err) {
      // Ignore sample list errors cleanly
    }
  }

  function triggerDownload(filename, content, mimeType) {
    const blob = new Blob([content], { type: mimeType });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
  }

  searchForm.addEventListener("submit", (e) => {
    e.preventDefault();
    const val = requestInput.value.trim();
    if (!val) {
      showBanner("warn", "Please enter a job role and location first.");
      requestInput.focus();
      return;
    }
    sampleSelect.value = "";
    startLiveRun(val);
  });

  clarifyForm.addEventListener("submit", (e) => {
    e.preventDefault();
    if (!activeThreadId) return;
    const inputs = Array.from(clarifyQuestionsEl.querySelectorAll("input"));
    const answers = inputs.map((inp) => inp.value.trim());
    if (answers.some((a) => !a)) {
      showBanner("warn", "Please answer all clarification questions before submitting.");
      return;
    }
    clearBanner();
    resumeLiveRun(activeThreadId, answers);
  });

  document.querySelectorAll(".chip[data-example]").forEach((chip) => {
    chip.addEventListener("click", () => {
      requestInput.value = chip.getAttribute("data-example") || "";
      requestInput.focus();
    });
  });

  sampleSelect.addEventListener("change", () => {
    if (sampleSelect.value) {
      replaySavedSample(sampleSelect.value);
    }
  });

  downloadJsonBtn.addEventListener("click", () => {
    if (!lastBrief) return;
    triggerDownload("brief.json", JSON.stringify(lastBrief, null, 2), "application/json");
  });

  downloadMdBtn.addEventListener("click", () => {
    if (!lastMarkdown) return;
    triggerDownload("brief.md", lastMarkdown, "text/markdown");
  });

  copySummaryBtn.addEventListener("click", async () => {
    if (!lastBrief || !lastBrief.summary) return;
    try {
      await navigator.clipboard.writeText(lastBrief.summary);
      const prev = copySummaryBtn.textContent;
      copySummaryBtn.textContent = "Copied!";
      setTimeout(() => {
        copySummaryBtn.textContent = prev;
      }, 1500);
    } catch (_err) {
      showBanner("warn", "Clipboard access is unavailable in this browser context.");
    }
  });

  newSearchBtn.addEventListener("click", () => {
    sampleSelect.value = "";
    sampleModeBadge.classList.add("hidden");
    requestInput.value = "";
    clearBanner();
    pipelineSection.classList.add("hidden");
    clarifySection.classList.add("hidden");
    briefSection.classList.add("hidden");
    requestInput.focus();
  });

  loadSamplesDropdown();
})();
