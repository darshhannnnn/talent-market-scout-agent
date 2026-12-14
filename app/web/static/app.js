/* Talent Market Scout Web UI — concept-aligned SPA with real SSE & sample replay */

(function () {
  "use strict";

  const GRAPH_STEPS = [
    {
      num: 1,
      node: "intake",
      label: "Read request",
      actor: "Model",
      bullets: [
        "Parse role, location, seniority, work mode, and currency",
        "Fall back to comma split if structured extraction fails",
      ],
    },
    {
      num: 2,
      node: "assess_clarity",
      label: "Check clarity",
      actor: "Model",
      bullets: [
        "Verify role discipline and city-level location specificity",
        "Prepare 1 to 3 targeted clarification questions if ambiguous",
      ],
    },
    {
      num: 3,
      node: "clarify",
      label: "Ask questions",
      actor: "You",
      optional: true,
      bullets: [
        "Pause run via LangGraph interrupt on this thread",
        "Update role and location from your answers (max 2 rounds)",
      ],
    },
    {
      num: 4,
      node: "plan_search",
      label: "Plan search",
      actor: "Model",
      bullets: [
        "Choose Adzuna country code and city/region query",
        "Generate 3 to 5 clean title variants for coverage",
      ],
    },
    {
      num: 5,
      node: "fetch_postings",
      label: "Fetch postings",
      actor: "Model + Adzuna API",
      bullets: [
        "Fetch every title variant page 1 (25 per page) before paging deeper",
        "Track cache hits, timeouts, and total available counts",
      ],
    },
    {
      num: 6,
      node: "clean_dedupe",
      label: "Clean and dedupe",
      actor: "Plain Python",
      bullets: [
        "Deduplicate by Adzuna id and normalized title + company + location",
        "Filter off-role postings with deterministic role-family rules",
      ],
    },
    {
      num: 7,
      node: "broaden_search",
      label: "Enough postings?",
      actor: "Plain Python",
      optional: true,
      bullets: [
        "Compare relevant postings against MIN_POSTINGS (30)",
        "Broaden variants, date window, or region up to 2 retries if short",
      ],
    },
    {
      num: 8,
      node: "analyse",
      label: "Crunch numbers",
      actor: "Plain Python for the numbers, model only reads skills",
      bullets: [
        "Compute recency buckets, employer counts, and annual salary quartiles",
        "Merge batched skill extraction counts (once per posting)",
      ],
    },
    {
      num: 9,
      node: "write_brief",
      label: "Write brief",
      actor: "Python computes the facts, model writes the wording",
      bullets: [
        "Score confidence per insight and compute demand-side outlook",
        "Validate narrative wording against exact analysis numbers",
      ],
    },
    {
      num: 10,
      node: "render_outputs",
      label: "Save report",
      actor: "Plain Python",
      bullets: [
        "Write brief.json, brief.md, postings.json, and analysis.json",
        "Assemble run notes and traceable artifacts",
      ],
    },
  ];

  const STEP_BY_NODE = Object.fromEntries(GRAPH_STEPS.map((s) => [s.node, s]));

  const appState = {
    mode: "live", // "live" | "replay"
    runKind: "live", // "live" | "sample"
    serverConfig: { hosted: false, live_requires_code: false, fresh_allowed: true },
    accessCode: "", // kept in memory only, never persisted
    samplesList: [],
    clearSampleCache: null,
    threadId: "",
    requestText: "",
    status: "idle", // "idle" | "running" | "paused" | "complete" | "stopped" | "error"
    currentStepNum: 1,
    completedNodes: new Set(),
    skippedNodes: new Set(),
    pausedNode: null,
    pauseKind: null, // "clarification" | "plan_approval"
    runningNode: null,
    counts: { fetched_count: 0, unique_count: 0, relevant_count: 0, retry_count: 0 },
    activityLogs: [],
    questions: [],
    clarificationRound: 1,
    planToReview: null,
    planVariants: [],
    briefData: null,
    analysisData: null,
    markdownText: "",
    fullRunNotes: [],
    skillsRankedOnly: false,
    elapsedSeconds: null,
    timerInterval: null,
    runStartMs: 0,
    abortController: null,
    showGraph: false,
    replayHandle: null,
    replayContext: null,
  };

  function el(id) {
    return document.getElementById(id);
  }

  function clearChildren(node) {
    while (node.firstChild) node.removeChild(node.firstChild);
  }

  function nodeText(tag, className, text) {
    const n = document.createElement(tag);
    if (className) n.className = className;
    if (text !== undefined && text !== null) n.textContent = String(text);
    return n;
  }

  function formatMoney(amount, currency) {
    if (amount === null || amount === undefined || Number.isNaN(Number(amount))) {
      return "Not disclosed";
    }
    const val = Number(amount);
    const cur = (currency || "").toUpperCase();
    if (cur === "INR") {
      if (val >= 10000000) return "\u20B9" + (val / 10000000).toFixed(1) + " Cr";
      if (val >= 100000) return "\u20B9" + (val / 100000).toFixed(1) + " L";
      return "\u20B9" + Math.round(val).toLocaleString("en-IN");
    }
    if (cur === "USD") {
      if (val >= 1000) return "$" + Math.round(val / 1000) + "K";
      return "$" + Math.round(val).toLocaleString("en-US");
    }
    if (cur === "GBP") {
      if (val >= 1000) return "\u00A3" + Math.round(val / 1000) + "K";
      return "\u00A3" + Math.round(val).toLocaleString("en-GB");
    }
    return (cur ? cur + " " : "") + Math.round(val).toLocaleString();
  }

  function formatTimer(totalSec) {
    const s = Math.max(0, Math.floor(totalSec));
    const mm = String(Math.floor(s / 60)).padStart(2, "0");
    const ss = String(s % 60).padStart(2, "0");
    return mm + ":" + ss;
  }

  function stopLiveTimer() {
    if (appState.timerInterval) {
      clearInterval(appState.timerInterval);
      appState.timerInterval = null;
    }
  }

  function startLiveTimer() {
    stopLiveTimer();
    appState.runStartMs = Date.now();
    el("run-timer").textContent = "00:00";
    appState.timerInterval = setInterval(() => {
      const sec = (Date.now() - appState.runStartMs) / 1000;
      el("run-timer").textContent = formatTimer(sec);
    }, 500);
  }

  function cancelReplayTimer() {
    if (appState.replayHandle) {
      clearTimeout(appState.replayHandle);
      appState.replayHandle = null;
    }
  }

  function outlookClass(rating) {
    const r = (rating || "").toLowerCase();
    if (r === "favourable") return "outlook-favourable";
    if (r === "hard to fill") return "outlook-hard";
    return "outlook-competitive";
  }

  function classifyLogTag(line) {
    const text = String(line || "");
    if (
      text.startsWith("applied remembered preference:") ||
      text.startsWith("load_preferences:") ||
      text.startsWith("save_preferences:")
    ) {
      return "memory";
    }
    if (text.startsWith("intake:")) return "intake";
    if (text.startsWith("assess_clarity:")) return "clarity";
    if (text.startsWith("clarify")) return "clarify";
    if (text.startsWith("plan_search:") || text.startsWith("approve_plan:")) return "plan";
    if (text.startsWith("fetch_postings")) return "tool";
    if (text.startsWith("clean_dedupe:")) return "clean";
    if (text.startsWith("broaden_search:")) return "check";
    if (text.startsWith("analyse")) return "stats";
    if (text.startsWith("write_brief:")) return "brief";
    if (text.startsWith("render_outputs:")) return "save";
    return "note";
  }

  function navigateTo(hashRoute) {
    if (window.location.hash !== hashRoute) {
      window.location.hash = hashRoute;
    } else {
      renderRoute();
    }
  }

  function setBodyTheme(route) {
    document.body.className = "";
    if (route === "landing") {
      document.body.classList.add("view-landing");
    } else if (route === "start") {
      document.body.classList.add("view-start-bg");
    } else if (route === "run") {
      document.body.classList.add(appState.status === "paused" ? "view-paused-bg" : "view-run-bg");
    } else if (route === "brief") {
      document.body.classList.add("view-brief-bg");
    }
  }

  function updateHeader() {
    const tagline = el("header-tagline");
    const chip = el("header-thread-chip");
    const badge = el("header-status-badge");
    const route = currentRoute();

    if (route === "start") {
      tagline.hidden = false;
      chip.hidden = true;
      badge.hidden = true;
      return;
    }

    tagline.hidden = true;
    if (appState.runKind === "live" && appState.threadId) {
      const shortId = appState.threadId.slice(0, 8);
      chip.textContent = "thread " + shortId;
      chip.title = appState.threadId;
      chip.hidden = false;
    } else {
      chip.textContent = "";
      chip.removeAttribute("title");
      chip.hidden = true;
    }

    badge.className = "status-badge";
    badge.hidden = false;

    if (route === "run") {
      if (appState.runKind === "sample") {
        badge.classList.add("status-sample");
        badge.textContent = "Saved sample";
      } else if (appState.status === "paused") {
        badge.classList.add("status-paused");
        badge.textContent = "Paused, waiting for you";
      } else if (appState.status === "error" || appState.status === "stopped") {
        badge.classList.add("status-error");
        badge.textContent = appState.status === "stopped" ? "Stopped" : "Run issue";
      } else {
        badge.classList.add("status-live");
        badge.textContent = "Live run";
      }
      return;
    }

    if (route === "brief") {
      if (appState.runKind === "sample") {
        badge.classList.add("status-sample");
        badge.textContent = "Saved sample";
      } else {
        badge.classList.add("status-complete");
        const sec = appState.elapsedSeconds;
        badge.textContent =
          sec !== null && sec !== undefined
            ? "Run complete in " + Math.round(Number(sec)) + " s"
            : "Run complete";
      }
    }
  }

  function currentRoute() {
    const h = (window.location.hash || "#/").replace(/^#/, "");
    const path = h.split("?")[0];
    if (path.startsWith("/start")) return "start";
    if (path.startsWith("/run")) return "run";
    if (path.startsWith("/brief")) return "brief";
    return "landing";
  }

  function routeModeParam() {
    const h = window.location.hash || "";
    const qIdx = h.indexOf("?");
    if (qIdx === -1) return null;
    const params = new URLSearchParams(h.slice(qIdx + 1));
    const mode = params.get("mode");
    return mode === "replay" || mode === "live" ? mode : null;
  }

  function renderRoute() {
    const route = currentRoute();
    setBodyTheme(route);

    el("view-landing").hidden = route !== "landing";
    el("inner-shell").hidden = route === "landing";
    el("view-start").hidden = route !== "start";
    el("view-run").hidden = route !== "run";
    el("view-brief").hidden = route !== "brief";
    el("crowd-backdrop").hidden = !(route === "start" || (route === "run" && appState.status === "paused"));

    if (route === "start") {
      loadMemoryPreferences();
      const requestedMode = routeModeParam();
      if (requestedMode) {
        setRunMode(requestedMode);
      }
    } else if (route === "run") {
      renderRunView();
    } else if (route === "brief") {
      if (!appState.briefData) {
        navigateTo("#/start");
        return;
      }
      renderBriefView();
    }

    updateHeader();
  }

  /* ---------------- LANDING PREVIEW DATA ---------------- */

  async function hydrateLandingPreview() {
    try {
      const resp = await fetch("/api/samples/clear_request");
      if (!resp.ok) return;
      const data = await resp.json();
      appState.clearSampleCache = data;
      const brief = data.brief || {};
      const notes = brief.run_notes || {};
      const analysis = data.analysis || {};
      const skills = ((analysis.skills || {}).skills) || [];
      const rankedOnly = Boolean(data.skills_ranked_only);
      const comp = analysis.compensation || {};
      const demand = analysis.demand || {};

      const analysed = Number(notes.postings_analysed ?? demand.relevant_count ?? 0);
      const disclosedRaw = comp.n_disclosed ?? (brief.insights || []).find((i) => i.metric === "compensation")?.n_postings;
      const disclosed = disclosedRaw !== undefined && disclosedRaw !== null ? Number(disclosedRaw) : null;
      if (analysed > 0) {
        el("hero-score-text").textContent = String(analysed);
        el("hero-score-group").setAttribute("opacity", "1");
      }
      if (analysed > 0 && disclosed !== null) {
        el("landing-stat-num").textContent = disclosed + " of " + analysed;
        el("landing-stat-cap").textContent = "postings state pay, so Scout marks salary as indicative";
        el("landing-stat-card").hidden = false;
      }

      // Skills card + confidence row
      const chipWrap = el("landing-skills-chips");
      clearChildren(chipWrap);
      const topSkills = skills.length
        ? skills.slice(0, 5)
        : (brief.recommendations?.top_skills || []).slice(0, 5).map((name) => ({ skill: name, pct: null }));
      const chipClasses = ["c1", "c2", "c3", "c4", "c2"];

      topSkills.forEach((item, idx) => {
        const chip = nodeText("span", "chip " + chipClasses[idx % chipClasses.length]);
        chip.appendChild(document.createTextNode(item.skill + " "));
        if (!rankedOnly && item.pct !== null && item.pct !== undefined) {
          chip.appendChild(nodeText("b", "", Math.round(Number(item.pct)) + "%"));
        }
        chipWrap.appendChild(chip);
      });

      const demandInsight = (brief.insights || []).find((i) => i.metric === "demand_volume") || (brief.insights || [])[0];
      if (demandInsight) {
        const dotsWrap = el("landing-evidence-dots");
        clearChildren(dotsWrap);
        const filled = demandInsight.confidence === "High" ? 3 : demandInsight.confidence === "Medium" ? 2 : 1;
        for (let i = 0; i < 3; i++) {
          dotsWrap.appendChild(nodeText("i", i < filled ? "" : "is-empty"));
        }
        el("landing-evidence-text").textContent =
          demandInsight.confidence + " confidence · " + demandInsight.n_postings + " postings";
      }
      if (topSkills.length > 0) {
        el("landing-skills-card").hidden = false;
      }

      // Salary preview card
      const cur = comp.currency || brief.recommendations?.salary_band?.currency || "INR";
      const minV = comp.min;
      const q1V = comp.q1 ?? brief.recommendations?.salary_band?.min;
      const medV = comp.median;
      const q3V = comp.q3 ?? brief.recommendations?.salary_band?.max;
      const maxV = comp.max;
      const nDisclosed = comp.n_disclosed ?? 0;

      el("landing-meta-req").textContent = notes.original_request || data.request || "";
      el("landing-meta-outlook").textContent =
        "Hiring outlook: " + (brief.hiring_outlook?.rating || "");

      if (minV !== undefined && minV !== null && maxV !== undefined && maxV !== null && maxV > minV) {
        el("landing-salary-count").textContent = nDisclosed + " postings";
        const pct = (v) => Math.max(0, Math.min(100, ((Number(v) - Number(minV)) / (Number(maxV) - Number(minV))) * 100));
        const q1P = pct(q1V ?? minV);
        const q3P = pct(q3V ?? maxV);
        const medP = pct(medV ?? q1V ?? minV);

        el("landing-salary-iqr").style.left = q1P.toFixed(1) + "%";
        el("landing-salary-iqr").style.width = Math.max(4, q3P - q1P).toFixed(1) + "%";
        el("landing-salary-med").style.left = medP.toFixed(1) + "%";
        el("landing-salary-medl").style.left = medP.toFixed(1) + "%";
        el("landing-salary-medl").textContent = "Median " + formatMoney(medV, cur);

        const scaleWrap = el("landing-salary-scale");
        clearChildren(scaleWrap);
        const minLbl = nodeText("span", "", formatMoney(minV, cur));
        minLbl.style.left = "0";
        minLbl.style.transform = "none";
        const q1Lbl = nodeText("span", "", formatMoney(q1V, cur));
        q1Lbl.style.left = q1P.toFixed(1) + "%";
        const q3Lbl = nodeText("span", "", formatMoney(q3V, cur));
        q3Lbl.style.left = q3P.toFixed(1) + "%";
        const maxLbl = nodeText("span", "", formatMoney(maxV, cur));
        maxLbl.style.right = "0";
        maxLbl.style.transform = "none";
        scaleWrap.append(minLbl, q1Lbl, q3Lbl, maxLbl);
      } else {
        el("landing-salary-count").textContent = nDisclosed + " disclosing pay";
        el("landing-salary-medl").textContent = "Pay disclosure limited";
      }

      el("landing-brief-card").hidden = false;
    } catch (_err) {
      // Sample unavailable: keep preview cards hidden cleanly.
    }
  }

  /* ---------------- PUBLIC CONFIG & START SCREEN ---------------- */

  async function loadPublicConfig() {
    try {
      const resp = await fetch("/api/config");
      if (!resp.ok) return;
      const cfg = await resp.json();
      appState.serverConfig = {
        hosted: Boolean(cfg.hosted),
        live_requires_code: Boolean(cfg.live_requires_code),
        fresh_allowed: cfg.fresh_allowed === undefined ? true : Boolean(cfg.fresh_allowed),
      };

      const accessWrap = el("hosted-access-wrap");
      const replayBadge = el("replay-open-badge");
      const hostedNote = el("hosted-live-note");

      if (appState.serverConfig.hosted) {
        if (accessWrap) accessWrap.hidden = !appState.serverConfig.live_requires_code;
        if (replayBadge) replayBadge.hidden = false;
        if (hostedNote) {
          hostedNote.textContent = appState.serverConfig.fresh_allowed
            ? "Hosted demo: live runs require an access code and are limited per day to protect API quotas."
            : "Hosted demo: live runs are limited per day, require an access code, and run saved queries only (run locally for new searches).";
        }
      } else {
        if (accessWrap) accessWrap.hidden = true;
        if (replayBadge) replayBadge.hidden = true;
      }
    } catch (_err) {
      // Keep default local-mode presentation if config fails to load.
    }
  }

  function renderMemoryChip(memData) {
    const chip = el("memory-pref-chip");
    const valsEl = el("memory-pref-values");
    if (!chip || !valsEl) return;
    if (!memData || !memData.enabled) {
      chip.hidden = true;
      valsEl.textContent = "";
      return;
    }
    const parts = [];
    if (memData.currency) parts.push("currency=" + memData.currency);
    if (memData.default_country) parts.push("default_country=" + memData.default_country);
    if (!parts.length) {
      chip.hidden = true;
      valsEl.textContent = "";
      return;
    }
    valsEl.textContent = parts.join(", ");
    chip.hidden = false;
  }

  async function loadMemoryPreferences() {
    try {
      const resp = await fetch("/api/memory");
      if (!resp.ok) return;
      const data = await resp.json();
      renderMemoryChip(data);
    } catch (_err) {
      renderMemoryChip(null);
    }
  }

  async function forgetMemoryPreferences() {
    try {
      const resp = await fetch("/api/memory", { method: "DELETE" });
      if (!resp.ok) return;
      const data = await resp.json();
      renderMemoryChip(data);
    } catch (_err) {}
  }

  function buildAuthHeaders(includeJsonContentType) {
    const headers = {};
    if (includeJsonContentType) {
      headers["Content-Type"] = "application/json";
    }
    if (appState.accessCode) {
      headers["X-Access-Code"] = appState.accessCode;
    }
    return headers;
  }

  async function loadSamplesList() {
    const grid = el("sample-cards-grid");
    try {
      const resp = await fetch("/api/samples");
      if (!resp.ok) throw new Error("Could not load saved samples.");
      const data = await resp.json();
      appState.samplesList = data.samples || [];
      clearChildren(grid);

      if (!appState.samplesList.length) {
        grid.appendChild(nodeText("div", "sample-loading", "No saved sample runs found."));
        return;
      }

      appState.samplesList.forEach((sample) => {
        const card = nodeText("div", "sample-card");
        const top = nodeText("div", "sample-card-top");
        const info = nodeText("div");
        info.appendChild(nodeText("div", "sample-card-title", sample.request));
        const subText = sample.interrupt_fired
          ? sample.relevant_count + " postings · Paused for " + sample.questions_count + " question" + (sample.questions_count === 1 ? "" : "s")
          : sample.relevant_count + " postings · no clarification needed";
        info.appendChild(nodeText("div", "sample-card-meta", subText));

        const outlookPill = nodeText(
          "span",
          "outlook-badge-sm " + outlookClass(sample.outlook),
          sample.outlook || "Saved"
        );
        top.append(info, outlookPill);

        const replayBtn = nodeText("button", "btn-replay", "Replay this run");
        replayBtn.type = "button";
        replayBtn.addEventListener("click", () => startSampleReplay(sample.name));

        card.append(top, replayBtn);
        grid.appendChild(card);
      });
    } catch (_err) {
      clearChildren(grid);
      grid.appendChild(nodeText("div", "sample-loading", "Saved sample runs unavailable."));
    }
  }

  function setRunMode(mode) {
    appState.mode = mode;
    const liveCard = el("live-mode-card");
    const liveBtn = el("mode-live-btn");
    const replayBtn = el("mode-replay-btn");
    const runBtn = el("run-scout-btn");
    const isLive = mode === "live";

    if (liveCard) liveCard.classList.toggle("is-selected", isLive);
    liveBtn.classList.toggle("is-selected", isLive);
    liveBtn.setAttribute("aria-pressed", String(isLive));
    replayBtn.classList.toggle("is-selected", !isLive);
    replayBtn.setAttribute("aria-pressed", String(!isLive));
    runBtn.textContent = isLive ? "Run Scout" : "Replay sample";
  }

  /* ---------------- RUN STATE & SSE ---------------- */

  function resetRunProgress(requestText, kind) {
    cancelReplayTimer();
    stopLiveTimer();
    appState.runKind = kind;
    appState.requestText = requestText;
    appState.status = "running";
    appState.currentStepNum = 1;
    appState.completedNodes = new Set();
    appState.skippedNodes = new Set();
    appState.pausedNode = null;
    appState.pauseKind = null;
    appState.runningNode = "intake";
    appState.counts = { fetched_count: 0, unique_count: 0, relevant_count: 0, retry_count: 0 };
    appState.activityLogs = [];
    appState.questions = [];
    appState.clarificationRound = 1;
    appState.planToReview = null;
    appState.planVariants = [];
    appState.briefData = null;
    appState.analysisData = null;
    appState.markdownText = "";
    appState.fullRunNotes = [];
    appState.skillsRankedOnly = false;
    appState.elapsedSeconds = null;
    appState.replayContext = null;

    el("run-error-banner").hidden = true;
    el("clarify-error-banner").hidden = true;
    if (el("plan-error-banner")) el("plan-error-banner").hidden = true;
    el("stop-note").hidden = true;
    el("stop-run-btn").disabled = false;
  }

  function addActivityLines(lines) {
    const elapsedText =
      appState.runKind === "sample"
        ? "sample"
        : formatTimer((Date.now() - appState.runStartMs) / 1000);
    (lines || []).forEach((line) => {
      appState.activityLogs.push({
        ts: elapsedText,
        tag: classifyLogTag(line),
        text: String(line),
      });
    });
  }

  function handleNodeCompleted(nodeName, summaryLines, counts) {
    const step = STEP_BY_NODE[nodeName];
    let filteredSummary = summaryLines;
    if (nodeName === "load_preferences") {
      // Fold preference loading into step 1 (intake) while keeping 10 visible steps.
      appState.completedNodes.add("intake");
      appState.runningNode = "assess_clarity";
      appState.currentStepNum = 1;
      filteredSummary = (summaryLines || []).filter(
        (line) => !String(line).includes("no remembered preferences applied")
      );
    } else if (nodeName === "save_preferences") {
      // Fold preference saving before plan_search while keeping 10 visible steps.
      appState.completedNodes.add("assess_clarity");
      if (!appState.completedNodes.has("clarify")) {
        appState.skippedNodes.add("clarify");
      }
      appState.runningNode = "plan_search";
      appState.currentStepNum = 4;
      filteredSummary = (summaryLines || []).filter(
        (line) => !String(line).includes("no explicit user preferences to save")
      );
    } else if (nodeName === "assess_clarity") {
      // Marked clear unless clarify fires next
      appState.completedNodes.add("assess_clarity");
      appState.runningNode = "clarify";
    } else if (nodeName === "clarify") {
      appState.pausedNode = null;
      appState.pauseKind = null;
      appState.completedNodes.add("clarify");
      appState.skippedNodes.delete("clarify");
      appState.runningNode = "plan_search";
    } else if (nodeName === "approve_plan") {
      appState.pausedNode = null;
      appState.pauseKind = null;
      appState.completedNodes.add("plan_search");
      appState.runningNode = "fetch_postings";
      appState.currentStepNum = 5;
    } else {
      appState.completedNodes.add(nodeName);
      if (nodeName === "plan_search" && !appState.completedNodes.has("clarify")) {
        appState.skippedNodes.add("clarify");
      }
      if (nodeName === "analyse" && !appState.completedNodes.has("broaden_search")) {
        appState.skippedNodes.add("broaden_search");
      }
      if (step && step.num < 10) {
        const nextStep = GRAPH_STEPS[step.num];
        appState.runningNode = nextStep ? nextStep.node : null;
      } else {
        appState.runningNode = null;
      }
    }

    if (step) {
      appState.currentStepNum = step.num;
    }
    if (counts) {
      appState.counts = {
        fetched_count: Number(counts.fetched_count || 0),
        unique_count: Number(counts.unique_count || 0),
        relevant_count: Number(counts.relevant_count || 0),
        retry_count: Number(counts.retry_count || 0),
      };
    }
    if (filteredSummary && filteredSummary.length) {
      addActivityLines(filteredSummary);
    }
  }

  async function readSseStream(response) {
    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const chunks = buffer.split("\n\n");
      buffer = chunks.pop() || "";

      for (const chunk of chunks) {
        const lines = chunk
          .split("\n")
          .filter((l) => l.startsWith("data:"))
          .map((l) => l.slice(5).trim());
        if (!lines.length) continue;

        let evt;
        try {
          evt = JSON.parse(lines.join("\n"));
        } catch (_e) {
          continue;
        }
        processSseEvent(evt);
      }
    }
  }

  function processSseEvent(evt) {
    if (evt.type === "node") {
      if (evt.thread_id && appState.runKind === "live") {
        appState.threadId = evt.thread_id;
      }
      if (evt.node === "plan_search" && appState.status === "paused") {
        appState.status = "running";
      }
      handleNodeCompleted(evt.node, evt.summary, evt.counts);
      if (evt.node === "assess_clarity" && appState.completedNodes.has("assess_clarity")) {
        // Stay on step 2/3 until clarify or plan_search arrives
        appState.currentStepNum = 2;
      }
      const nextStep = STEP_BY_NODE[appState.runningNode];
      if (nextStep) {
        appState.currentStepNum = nextStep.num;
      }
      renderRunView();
      updateHeader();
    } else if (evt.type === "interrupt") {
      stopLiveTimer();
      appState.threadId = evt.thread_id;
      appState.status = "paused";
      const kind = evt.kind || (evt.plan ? "plan_approval" : "clarification");
      appState.pauseKind = kind;
      if (kind === "plan_approval") {
        appState.planToReview = evt.plan || {};
        appState.planVariants = Array.isArray(appState.planToReview.title_variants)
          ? [...appState.planToReview.title_variants]
          : [];
        appState.pausedNode = "plan_search";
        appState.runningNode = "plan_search";
        appState.currentStepNum = 4;
      } else {
        appState.questions = evt.questions || [];
        appState.clarificationRound = evt.round || 1;
        appState.pausedNode = "clarify";
        appState.runningNode = "clarify";
        appState.currentStepNum = 3;
      }
      setBodyTheme("run");
      renderRunView();
      updateHeader();
    } else if (evt.type === "done") {
      stopLiveTimer();
      appState.threadId = evt.thread_id || appState.threadId;
      appState.status = "complete";
      appState.runningNode = null;
      appState.pausedNode = null;
      appState.currentStepNum = 10;
      appState.completedNodes.add("render_outputs");
      appState.briefData = evt.brief;
      appState.analysisData = evt.analysis || {};
      appState.markdownText = evt.markdown || "";
      appState.fullRunNotes = evt.full_run_notes || [];
      appState.skillsRankedOnly = Boolean(evt.skills_ranked_only);
      appState.elapsedSeconds = evt.elapsed_seconds;
      el("run-scout-btn").disabled = false;
      loadMemoryPreferences();
      navigateTo("#/brief");
    } else if (evt.type === "error") {
      stopLiveTimer();
      appState.status = evt.stopped ? "stopped" : "error";
      appState.runningNode = null;
      el("run-scout-btn").disabled = false;
      el("stop-run-btn").disabled = true;
      const errBanner = el("run-error-banner");
      errBanner.textContent = evt.message || "An error occurred during the run.";
      errBanner.hidden = false;
      renderRunView();
      updateHeader();
    }
  }

  async function startLiveRun(requestText) {
    el("start-error-banner").hidden = true;
    el("run-scout-btn").disabled = true;
    resetRunProgress(requestText, "live");
    appState.threadId = "";
    startLiveTimer();
    navigateTo("#/run");

    const controller = new AbortController();
    appState.abortController = controller;

    try {
      const approvePlan = Boolean(el("approve-plan-checkbox")?.checked);
      const resp = await fetch("/api/runs/start", {
        method: "POST",
        headers: buildAuthHeaders(true),
        body: JSON.stringify({ request: requestText, approve_plan: approvePlan }),
        signal: controller.signal,
      });

      if (!resp.ok) {
        let msg = "Failed to start run (" + resp.status + ")";
        try {
          const errJson = await resp.json();
          msg = errJson.detail || msg;
        } catch (_e) {}
        stopLiveTimer();
        el("run-scout-btn").disabled = false;
        el("start-error-banner").textContent = msg;
        el("start-error-banner").hidden = false;
        navigateTo("#/start");
        return;
      }

      await readSseStream(resp);
    } catch (err) {
      stopLiveTimer();
      el("run-scout-btn").disabled = false;
      if (err && err.name === "AbortError") return;
      appState.status = "error";
      el("run-error-banner").textContent = "Connection error while streaming run updates.";
      el("run-error-banner").hidden = false;
      renderRunView();
      updateHeader();
    } finally {
      appState.abortController = null;
    }
  }

  async function resumeLiveRun(answers) {
    if (appState.runKind === "sample") {
      resumeSampleReplay(answers);
      return;
    }

    el("clarify-error-banner").hidden = true;
    appState.status = "running";
    appState.pausedNode = null;
    appState.pauseKind = null;
    appState.runningNode = "clarify";
    appState.completedNodes.add("clarify");
    startLiveTimer();
    setBodyTheme("run");
    renderRunView();
    updateHeader();

    try {
      const resp = await fetch("/api/runs/resume", {
        method: "POST",
        headers: buildAuthHeaders(true),
        body: JSON.stringify({ thread_id: appState.threadId, answers: answers }),
      });

      if (!resp.ok) {
        let msg = "Failed to resume run (" + resp.status + ")";
        try {
          const errJson = await resp.json();
          msg = errJson.detail || msg;
        } catch (_e) {}
        stopLiveTimer();
        appState.status = "error";
        el("run-error-banner").textContent = msg;
        el("run-error-banner").hidden = false;
        renderRunView();
        updateHeader();
        return;
      }

      await readSseStream(resp);
    } catch (_err) {
      stopLiveTimer();
      appState.status = "error";
      el("run-error-banner").textContent = "Connection error while resuming run.";
      el("run-error-banner").hidden = false;
      renderRunView();
      updateHeader();
    }
  }

  async function resumePlanDecision(decision) {
    if (el("plan-error-banner")) el("plan-error-banner").hidden = true;
    appState.status = "running";
    appState.pausedNode = null;
    appState.pauseKind = null;
    appState.runningNode = "fetch_postings";
    appState.completedNodes.add("plan_search");
    appState.currentStepNum = 5;
    startLiveTimer();
    setBodyTheme("run");
    renderRunView();
    updateHeader();

    try {
      const resp = await fetch("/api/runs/resume", {
        method: "POST",
        headers: buildAuthHeaders(true),
        body: JSON.stringify({ thread_id: appState.threadId, plan_decision: decision }),
      });

      if (!resp.ok) {
        let msg = "Failed to resume plan review (" + resp.status + ")";
        try {
          const errJson = await resp.json();
          msg = errJson.detail || msg;
        } catch (_e) {}
        stopLiveTimer();
        appState.status = "error";
        el("run-error-banner").textContent = msg;
        el("run-error-banner").hidden = false;
        renderRunView();
        updateHeader();
        return;
      }

      await readSseStream(resp);
    } catch (_err) {
      stopLiveTimer();
      appState.status = "error";
      el("run-error-banner").textContent = "Connection error while resuming plan review.";
      el("run-error-banner").hidden = false;
      renderRunView();
      updateHeader();
    }
  }

  async function handleStopRun() {
    el("stop-run-btn").disabled = true;
    const stopNote = el("stop-note");
    stopNote.textContent = "Stop requested. Note: any in-flight API call cannot be aborted and may finish on the server.";
    stopNote.hidden = false;

    if (appState.runKind === "sample") {
      cancelReplayTimer();
      appState.status = "stopped";
      renderRunView();
      updateHeader();
      return;
    }

    try {
      await fetch("/api/runs/stop", {
        method: "POST",
        headers: buildAuthHeaders(true),
        body: JSON.stringify({ thread_id: appState.threadId || null }),
      });
    } catch (_e) {}
  }

  /* ---------------- SAMPLE REPLAY ---------------- */

  async function startSampleReplay(sampleName) {
    el("start-error-banner").hidden = true;
    try {
      const resp = await fetch("/api/samples/" + encodeURIComponent(sampleName));
      if (!resp.ok) throw new Error("Sample not found");
      const sample = await resp.json();
      const trace = sample.graph_trace || {};
      const nodeOrder = trace.node_order || [
        "intake", "assess_clarity", "plan_search", "fetch_postings",
        "clean_dedupe", "analyse", "write_brief", "render_outputs"
      ];

      resetRunProgress(sample.request || sample.brief?.run_notes?.original_request || sampleName, "sample");
      appState.threadId = "";
      appState.replayContext = {
        sample: sample,
        nodeOrder: nodeOrder,
        cursor: 0,
        notes: sample.full_run_notes || [],
      };
      el("run-timer").textContent = "Saved sample";
      navigateTo("#/run");
      stepSampleReplay();
    } catch (_err) {
      el("start-error-banner").textContent = "Could not load saved sample '" + sampleName + "'.";
      el("start-error-banner").hidden = false;
    }
  }

  function notesForNode(allNotes, nodeName) {
    return (allNotes || []).filter((line) => line.startsWith(nodeName));
  }

  function stepSampleReplay() {
    const ctx = appState.replayContext;
    if (!ctx || appState.status === "stopped") return;

    if (ctx.cursor >= ctx.nodeOrder.length) {
      const s = ctx.sample;
      appState.status = "complete";
      appState.briefData = s.brief;
      appState.analysisData = s.analysis || {};
      appState.markdownText = s.markdown || "";
      appState.fullRunNotes = s.full_run_notes || [];
      appState.skillsRankedOnly = Boolean(s.skills_ranked_only);
      appState.elapsedSeconds = null;
      navigateTo("#/brief");
      return;
    }

    const nodeName = ctx.nodeOrder[ctx.cursor];
    const trace = ctx.sample.graph_trace || {};
    const step = STEP_BY_NODE[nodeName];

    // Pause before finishing clarify on interrupted samples so user sees the saved questions & clicks Resume
    if (nodeName === "clarify" && !ctx.resumedClarify && (ctx.sample.questions || []).length > 0) {
      appState.questions = ctx.sample.questions;
      appState.clarificationRound = 1;
      appState.status = "paused";
      appState.pausedNode = "clarify";
      appState.runningNode = "clarify";
      appState.currentStepNum = 3;
      setBodyTheme("run");
      renderRunView(ctx.sample.answers || []);
      updateHeader();
      return;
    }

    ctx.cursor += 1;
    const partialCounts = {
      fetched_count: ["fetch_postings", "clean_dedupe", "broaden_search", "analyse", "write_brief", "render_outputs"].includes(nodeName)
        ? Number(trace.fetched_count || 0)
        : 0,
      unique_count: ["clean_dedupe", "analyse", "write_brief", "render_outputs"].includes(nodeName)
        ? Number(trace.unique_count || 0)
        : 0,
      relevant_count: ["clean_dedupe", "analyse", "write_brief", "render_outputs"].includes(nodeName)
        ? Number(trace.relevant_count || 0)
        : 0,
      retry_count: ["broaden_search", "analyse", "write_brief", "render_outputs"].includes(nodeName)
        ? Number(trace.retry_count || 0)
        : 0,
    };

    handleNodeCompleted(nodeName, notesForNode(ctx.notes, nodeName), partialCounts);
    if (step) appState.currentStepNum = step.num;
    renderRunView();
    updateHeader();

    const prefersReduced = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    const delayMs = prefersReduced ? 40 : 280;
    appState.replayHandle = setTimeout(stepSampleReplay, delayMs);
  }

  function resumeSampleReplay(_answers) {
    const ctx = appState.replayContext;
    if (!ctx) return;
    ctx.resumedClarify = true;
    appState.status = "running";
    appState.pausedNode = null;
    setBodyTheme("run");
    stepSampleReplay();
  }

  /* ---------------- RENDER RUN & CLARIFY VIEWS ---------------- */

  function renderRunView(prefillAnswers) {
    el("run-request-title").textContent = appState.requestText || "—";
    if (appState.runKind === "sample") {
      el("run-timer").textContent = "Saved sample";
    }

    const activeStep =
      GRAPH_STEPS.find((s) => s.node === (appState.pausedNode || appState.runningNode)) ||
      GRAPH_STEPS[appState.currentStepNum - 1] ||
      GRAPH_STEPS[0];

    el("step-counter").textContent = "Step " + activeStep.num + " of 10";
    el("step-label").textContent = activeStep.label;

    const retryBadge = el("broaden-badge");
    if (appState.counts.retry_count > 0 || activeStep.node === "broaden_search") {
      retryBadge.textContent = "retry " + appState.counts.retry_count + " of 2";
      retryBadge.hidden = false;
    } else {
      retryBadge.hidden = true;
    }

    // Segmented progress bar
    const segWrap = el("progress-segments");
    clearChildren(segWrap);
    GRAPH_STEPS.forEach((step) => {
      const seg = nodeText("span", "seg");
      if (appState.pausedNode === step.node) {
        seg.classList.add("is-paused");
      } else if (appState.runningNode === step.node && appState.status === "running") {
        seg.classList.add("is-running");
      } else if (appState.skippedNodes.has(step.node)) {
        seg.classList.add("is-skipped");
      } else if (appState.completedNodes.has(step.node)) {
        seg.classList.add("is-done");
      }
      segWrap.appendChild(seg);
    });

    if (appState.showGraph) {
      renderWorkflowSvg();
    }

    const isPaused = appState.status === "paused";
    const isPlanPause = isPaused && appState.pauseKind === "plan_approval";
    const isClarifyPause = isPaused && !isPlanPause;
    el("run-live-pane").hidden = isPaused;
    el("clarify-form").hidden = !isClarifyPause;
    if (el("plan-approval-form")) el("plan-approval-form").hidden = !isPlanPause;
    el("stop-run-btn").hidden = isPaused;

    if (isPlanPause) {
      renderPlanApprovalForm();
      return;
    }
    if (isClarifyPause) {
      renderClarifyForm(prefillAnswers);
      return;
    }

    // Current step card (factual bullets ticked on node completion)
    const eyebrow = el("current-step-eyebrow");
    if (appState.status === "complete") {
      eyebrow.textContent = "Completed";
    } else if (appState.status === "stopped") {
      eyebrow.textContent = "Stopped";
    } else if (appState.status === "error") {
      eyebrow.textContent = "Stopped on error";
    } else {
      eyebrow.textContent = "Now running";
    }
    el("current-step-title").textContent = activeStep.label;
    el("current-step-actor").textContent = activeStep.actor;

    const checklist = el("current-step-checklist");
    clearChildren(checklist);
    const stepDone = appState.completedNodes.has(activeStep.node);
    const stepRunning = appState.status === "running" && appState.runningNode === activeStep.node;
    activeStep.bullets.forEach((bText) => {
      const li = document.createElement("li");
      if (stepDone) {
        const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
        svg.setAttribute("class", "step-bullet-done");
        svg.setAttribute("viewBox", "0 0 24 24");
        svg.setAttribute("fill", "none");
        svg.setAttribute("stroke", "#2E9E6E");
        svg.setAttribute("stroke-width", "2.8");
        svg.setAttribute("stroke-linecap", "round");
        svg.setAttribute("stroke-linejoin", "round");
        svg.setAttribute("aria-hidden", "true");
        const p = document.createElementNS("http://www.w3.org/2000/svg", "path");
        p.setAttribute("d", "M5 12 L10 17 L19 7");
        svg.appendChild(p);
        li.appendChild(svg);
      } else if (stepRunning) {
        li.appendChild(nodeText("span", "step-bullet-spin"));
      } else {
        li.appendChild(nodeText("span", "step-bullet-wait"));
      }
      li.appendChild(nodeText("span", "", bText));
      checklist.appendChild(li);
    });

    // 10-step summary strip
    const allList = el("all-steps-list");
    clearChildren(allList);
    GRAPH_STEPS.forEach((step) => {
      const item = nodeText("li", "all-step-pill");
      if (appState.completedNodes.has(step.node)) {
        item.classList.add("is-done");
      } else if (appState.skippedNodes.has(step.node)) {
        item.classList.add("is-skipped");
      } else if (appState.runningNode === step.node && appState.status === "running") {
        item.classList.add("is-running");
      }
      item.appendChild(nodeText("span", "all-step-num", String(step.num)));
      let lbl = step.label;
      if (step.node === "broaden_search" && appState.counts.retry_count > 0) {
        lbl += " (retry " + appState.counts.retry_count + " of 2)";
      } else if (appState.skippedNodes.has(step.node)) {
        lbl += " (skipped)";
      }
      item.appendChild(nodeText("span", "", lbl));
      allList.appendChild(item);
    });

    // Activity log & counts
    const logEl = el("activity-log");
    clearChildren(logEl);
    appState.activityLogs.forEach((entry) => {
      const row = nodeText("div", "log-row");
      row.appendChild(nodeText("span", "log-ts", entry.ts));
      row.appendChild(nodeText("span", "log-tag", entry.tag));
      row.appendChild(nodeText("span", "", entry.text));
      logEl.appendChild(row);
    });
    logEl.scrollTop = logEl.scrollHeight;

    const fetched = Number(appState.counts.fetched_count || 0);
    const unique = Number(appState.counts.unique_count || 0);
    const kept = Number(appState.counts.relevant_count || 0);
    const retries = Number(appState.counts.retry_count || 0);
    const dupes = unique > 0 ? Math.max(0, fetched - unique) : 0;

    el("stat-fetched").textContent = String(fetched);
    el("stat-kept").textContent = String(kept);
    el("stat-dupes").textContent = String(dupes);
    el("stat-retries").textContent = retries + " of 2";
  }

  function detectQuickReplies(questionText) {
    const q = (questionText || "").toLowerCase();
    if (/(discipline|kind of engineer|type of engineer|field of engineering|specialization)/.test(q)) {
      return ["Software Engineer", "Data Engineer", "Mechanical Engineer", "Civil Engineer", "Electrical Engineer"];
    }
    if (/(seniority|experience level|how senior|level of seniority)/.test(q)) {
      return ["Entry", "Mid", "Senior", "Any level"];
    }
    if (/(work mode|remote|hybrid|onsite|on-site|in-office)/.test(q)) {
      return ["Remote", "Hybrid", "Onsite", "Any"];
    }
    return [];
  }

  function renderClarifyForm(prefillAnswers) {
    const qs = appState.questions || [];
    const n = qs.length;
    el("clarify-pill").textContent =
      "Clarification round " + appState.clarificationRound + " · " + n + " question" + (n === 1 ? "" : "s");

    const sub = el("clarify-subtitle");
    clearChildren(sub);
    sub.appendChild(document.createTextNode("You asked for "));
    sub.appendChild(nodeText("strong", "", appState.requestText));
    sub.appendChild(
      document.createTextNode(
        ". Answer below and I will pick up right where I stopped."
      )
    );

    const container = el("clarify-questions-container");
    clearChildren(container);

    qs.forEach((question, idx) => {
      const fs = nodeText("fieldset", "q-fieldset");
      const label = nodeText("label", "q-label");
      const inputId = "clarify-q-" + idx;
      label.setAttribute("for", inputId);
      label.appendChild(nodeText("span", "q-idx", idx + 1 + " of " + n));
      label.appendChild(document.createTextNode(question));
      fs.appendChild(label);

      const input = document.createElement("input");
      input.id = inputId;
      input.type = "text";
      input.className = "q-input";
      input.maxLength = 300;
      input.required = true;
      input.placeholder = "Type your answer…";
      if (prefillAnswers && prefillAnswers[idx]) {
        input.value = prefillAnswers[idx];
      }

      const quickOptions = detectQuickReplies(question);
      if (quickOptions.length > 0) {
        const chipsWrap = nodeText("div", "q-chips");
        quickOptions.forEach((opt) => {
          const btn = nodeText("button", "q-chip", opt);
          btn.type = "button";
          btn.setAttribute("aria-pressed", String(input.value.trim().toLowerCase() === opt.toLowerCase()));
          btn.addEventListener("click", () => {
            input.value = opt;
            Array.from(chipsWrap.querySelectorAll(".q-chip")).forEach((b) => {
              b.setAttribute("aria-pressed", String(b === btn));
            });
          });
          chipsWrap.appendChild(btn);
        });
        input.addEventListener("input", () => {
          const cur = input.value.trim().toLowerCase();
          Array.from(chipsWrap.querySelectorAll(".q-chip")).forEach((b) => {
            b.setAttribute("aria-pressed", String(b.textContent.toLowerCase() === cur));
          });
        });
        fs.appendChild(chipsWrap);
      }

      fs.appendChild(input);
      container.appendChild(fs);
    });

    if (appState.runKind === "sample") {
      el("clarify-thread-note").textContent =
        "Saved sample replay. Your answers continue the recorded clarification preview.";
    } else {
      el("clarify-thread-note").textContent =
        "Resuming on thread " +
        appState.threadId +
        ". Your answers are saved on this thread and appear in the brief's run notes.";
    }
  }

  function renderPlanVariantChips() {
    const wrap = el("plan-variants-chips");
    if (!wrap) return;
    clearChildren(wrap);
    (appState.planVariants || []).forEach((variant, idx) => {
      const chip = nodeText("span", "plan-variant-chip");
      chip.appendChild(nodeText("span", "", variant));
      const remBtn = nodeText("button", "plan-chip-remove", "×");
      remBtn.type = "button";
      remBtn.setAttribute("aria-label", "Remove " + variant);
      remBtn.addEventListener("click", () => {
        appState.planVariants.splice(idx, 1);
        renderPlanVariantChips();
      });
      chip.appendChild(remBtn);
      wrap.appendChild(chip);
    });
  }

  function renderPlanApprovalForm() {
    const plan = appState.planToReview || {};
    const sub = el("plan-approval-subtitle");
    clearChildren(sub);
    sub.appendChild(document.createTextNode("Country: "));
    sub.appendChild(nodeText("strong", "", String(plan.country || "").toUpperCase()));
    sub.appendChild(document.createTextNode(". Approve the planned queries or adjust them before fetching."));

    renderPlanVariantChips();
    el("plan-location-input").value = plan.location || "";
    const daysSel = el("plan-days-select");
    const daysVal = String(plan.max_days_old || 30);
    if ([...daysSel.options].some((o) => o.value === daysVal)) {
      daysSel.value = daysVal;
    } else {
      daysSel.value = "30";
    }
    el("plan-target-input").value = String(plan.target_postings || 100);
    el("plan-thread-note").textContent =
      "Resuming on thread " +
      appState.threadId +
      ". Approved or edited parameters pass directly into fetch_postings.";
  }

  function renderWorkflowSvg() {
    const container = el("graph-svg-container");
    clearChildren(container);

    const nodes = [
      { id: "intake", label: "intake", x: 18, y: 54 },
      { id: "assess_clarity", label: "assess_clarity", x: 112, y: 54 },
      { id: "clarify", label: "clarify", x: 222, y: 12 },
      { id: "plan_search", label: "plan_search", x: 222, y: 88 },
      { id: "fetch_postings", label: "fetch_postings", x: 338, y: 54 },
      { id: "clean_dedupe", label: "clean_dedupe", x: 458, y: 54 },
      { id: "broaden_search", label: "broaden_search", x: 458, y: 124 },
      { id: "analyse", label: "analyse", x: 582, y: 54 },
      { id: "write_brief", label: "write_brief", x: 682, y: 54 },
      { id: "render_outputs", label: "render_outputs", x: 786, y: 54 },
    ];

    const edges = [
      ["intake", "assess_clarity"],
      ["assess_clarity", "clarify"],
      ["assess_clarity", "plan_search"],
      ["clarify", "plan_search"],
      ["plan_search", "fetch_postings"],
      ["fetch_postings", "clean_dedupe"],
      ["clean_dedupe", "broaden_search"],
      ["broaden_search", "fetch_postings"],
      ["clean_dedupe", "analyse"],
      ["analyse", "write_brief"],
      ["write_brief", "render_outputs"],
    ];

    const map = Object.fromEntries(nodes.map((n) => [n.id, n]));
    const svgNS = "http://www.w3.org/2000/svg";
    const svg = document.createElementNS(svgNS, "svg");
    svg.setAttribute("viewBox", "0 0 900 170");
    svg.setAttribute("width", "100%");
    svg.setAttribute("height", "168");
    svg.setAttribute("role", "img");
    svg.setAttribute("aria-label", "LangGraph execution workflow");

    edges.forEach(([aId, bId]) => {
      const a = map[aId];
      const b = map[bId];
      const line = document.createElementNS(svgNS, "line");
      line.setAttribute("x1", String(a.x + 44));
      line.setAttribute("y1", String(a.y + 16));
      line.setAttribute("x2", String(b.x + 44));
      line.setAttribute("y2", String(b.y + 16));
      line.setAttribute("stroke", "#8794B0");
      line.setAttribute("stroke-width", "1.6");
      svg.appendChild(line);
    });

    nodes.forEach((n) => {
      const g = document.createElementNS(svgNS, "g");
      const rect = document.createElementNS(svgNS, "rect");
      rect.setAttribute("x", String(n.x));
      rect.setAttribute("y", String(n.y));
      rect.setAttribute("width", "92");
      rect.setAttribute("height", "32");
      rect.setAttribute("rx", "9");

      let fill = "#FFFFFF";
      let stroke = "#DAD8C2";
      let textColor = "#172447";

      if (appState.pausedNode === n.id) {
        fill = "#FEF3C7";
        stroke = "#8A5A12";
        textColor = "#8A5A12";
      } else if (appState.runningNode === n.id && appState.status === "running") {
        fill = "#83D7EA";
        stroke = "#304B8E";
      } else if (appState.completedNodes.has(n.id)) {
        fill = "#304B8E";
        stroke = "#304B8E";
        textColor = "#FFFFFF";
      } else if (appState.skippedNodes.has(n.id)) {
        fill = "#F0EFE0";
        stroke = "#B8B59B";
        textColor = "#5A6A8C";
      }

      rect.setAttribute("fill", fill);
      rect.setAttribute("stroke", stroke);
      rect.setAttribute("stroke-width", "2");

      const txt = document.createElementNS(svgNS, "text");
      txt.setAttribute("x", String(n.x + 46));
      txt.setAttribute("y", String(n.y + 20));
      txt.setAttribute("text-anchor", "middle");
      txt.setAttribute("font-size", "10.5");
      txt.setAttribute("font-weight", "600");
      txt.setAttribute("font-family", "Inter, system-ui, sans-serif");
      txt.setAttribute("fill", textColor);
      txt.textContent = n.label;

      g.append(rect, txt);
      svg.appendChild(g);
    });

    container.appendChild(svg);
  }

  /* ---------------- BRIEF VIEW ---------------- */

  function tidyBriefTitle(rawTitle) {
    let text = String(rawTitle || "").trim().replace(/\s+/g, " ");
    text = text.replace(/\s*,\s*/g, ", ");
    return text.replace(/[A-Za-z]+/g, (part) => {
      if (part.length >= 2 && part === part.toUpperCase()) {
        return part;
      }
      return part.charAt(0).toUpperCase() + part.slice(1).toLowerCase();
    });
  }

  function parseClarifyResolvedLine(runNotes) {
    const matches = (runNotes || []).filter((line) =>
      String(line || "").trim().toLowerCase().startsWith("clarify resolved:")
    );
    if (!matches.length) return null;
    const line = String(matches[matches.length - 1]);
    const roleMatch = line.match(/role=(['"])(.*?)\1/);
    const locMatch = line.match(/,\s*location=(['"])(.*?)\1/);
    const role = roleMatch ? roleMatch[2].trim() : "";
    const loc = locMatch ? locMatch[2].trim() : "";
    if (!role && !loc) return null;
    return role && loc ? role + ", " + loc : role || loc;
  }

  function renderBriefView() {
    const brief = appState.briefData;
    const analysis = appState.analysisData || {};
    const notes = brief.run_notes || {};
    const demand = analysis.demand || {};
    const comp = analysis.compensation || {};
    const skillsObj = analysis.skills || {};
    const rec = brief.recommendations || {};
    const outlook = brief.hiring_outlook || {};

    const rawTitle = notes.original_request || appState.requestText || "Market Brief";
    el("brief-request-title").textContent = tidyBriefTitle(rawTitle) || "Market Brief";

    const searchedAsEl = el("brief-searched-as");
    if (searchedAsEl) {
      const resolved = parseClarifyResolvedLine(appState.fullRunNotes);
      if (resolved) {
        searchedAsEl.textContent = "Searched as: " + resolved;
        searchedAsEl.hidden = false;
      } else {
        searchedAsEl.textContent = "";
        searchedAsEl.hidden = true;
      }
    }

    el("brief-subtitle").textContent =
      (notes.postings_analysed ?? 0) + " postings from Adzuna · generated " + (brief.generated_at || "").slice(0, 10);

    // Outlook card
    const oPill = el("brief-outlook-pill");
    oPill.className = "outlook-pill " + outlookClass(outlook.rating);
    oPill.textContent = outlook.rating || "Competitive";
    el("brief-outlook-reason").textContent = outlook.reason || "";

    const scaleWrap = el("brief-outlook-scale");
    clearChildren(scaleWrap);
    [
      { label: "Favourable", cls: "is-active-favourable" },
      { label: "Competitive", cls: "is-active-competitive" },
      { label: "Hard to fill", cls: "is-active-hard" },
    ].forEach((item) => {
      const span = nodeText("span", "scale-item", item.label);
      if (item.label === outlook.rating) {
        span.classList.add(item.cls);
      }
      scaleWrap.appendChild(span);
    });

    // KPI tiles
    el("kpi-postings").textContent = String(notes.postings_analysed ?? 0);
    const medAge = demand.recency?.median_age_days;
    el("kpi-age").textContent =
      medAge !== undefined && medAge !== null ? medAge + " days" : "N/A";
    const cur = comp.currency || rec.salary_band?.currency || "";
    const nDisclosed = comp.n_disclosed ?? 0;
    el("kpi-salary").textContent =
      nDisclosed > 0 && comp.median !== null && comp.median !== undefined
        ? formatMoney(comp.median, cur)
        : "Not disclosed";
    el("kpi-disclosed").textContent = String(nDisclosed);

    // Summary
    el("brief-summary-text").textContent = brief.summary || "";
    const briefNotice = el("brief-notice-banner");
    if (briefNotice) {
      const failures = notes.failures || [];
      if (Number(notes.postings_analysed ?? 0) === 0 && failures.length > 0) {
        briefNotice.textContent = String(failures[0]);
        briefNotice.hidden = false;
      } else {
        briefNotice.textContent = "";
        briefNotice.hidden = true;
      }
    }

    // Insights
    const insightsGrid = el("brief-insights-grid");
    clearChildren(insightsGrid);
    (brief.insights || []).forEach((ins, idx) => {
      const card = nodeText("article", "insight-card");
      const top = nodeText("div", "insight-top");
      const confCls =
        ins.confidence === "High"
          ? "conf-high"
          : ins.confidence === "Medium"
          ? "conf-medium"
          : "conf-low";
      const pill = nodeText("span", "conf-pill " + confCls);
      const dots = nodeText("span", "conf-dots");
      const filled = ins.confidence === "High" ? 3 : ins.confidence === "Medium" ? 2 : 1;
      for (let i = 0; i < 3; i++) {
        dots.appendChild(nodeText("span", i < filled ? "" : "is-off"));
      }
      pill.appendChild(dots);
      pill.appendChild(document.createTextNode(ins.confidence + " confidence"));
      pill.title = ins.confidence_reason || "";

      const nTag = nodeText("span", "muted-small", ins.n_postings + " postings");
      top.append(pill, nTag);

      const textP = nodeText("p", "insight-text", ins.text);
      card.append(top, textP);

      const reasonText = String(ins.confidence_reason || "").trim();
      if (reasonText) {
        const panelId = "insight-reason-panel-" + idx;
        const reasonWrap = nodeText("div", "insight-reason");
        const toggleBtn = document.createElement("button");
        toggleBtn.type = "button";
        toggleBtn.className = "insight-reason-toggle";
        toggleBtn.setAttribute("aria-expanded", "false");
        toggleBtn.setAttribute("aria-controls", panelId);
        toggleBtn.appendChild(nodeText("span", "", "Confidence basis"));

        const svgNS = "http://www.w3.org/2000/svg";
        const chev = document.createElementNS(svgNS, "svg");
        chev.setAttribute("class", "insight-chevron");
        chev.setAttribute("width", "14");
        chev.setAttribute("height", "14");
        chev.setAttribute("viewBox", "0 0 24 24");
        chev.setAttribute("fill", "none");
        chev.setAttribute("stroke", "currentColor");
        chev.setAttribute("stroke-width", "2.4");
        chev.setAttribute("stroke-linecap", "round");
        chev.setAttribute("stroke-linejoin", "round");
        chev.setAttribute("aria-hidden", "true");
        const chevPath = document.createElementNS(svgNS, "path");
        chevPath.setAttribute("d", "M6 9 L12 15 L18 9");
        chev.appendChild(chevPath);
        toggleBtn.appendChild(chev);

        const panel = nodeText("p", "insight-reason-panel", reasonText);
        panel.id = panelId;
        panel.hidden = true;

        toggleBtn.addEventListener("click", () => {
          const nextExpanded = toggleBtn.getAttribute("aria-expanded") !== "true";
          toggleBtn.setAttribute("aria-expanded", String(nextExpanded));
          panel.hidden = !nextExpanded;
        });

        reasonWrap.append(toggleBtn, panel);
        card.appendChild(reasonWrap);
      }

      insightsGrid.appendChild(card);
    });

    // Salary range chart
    const compInsight = (brief.insights || []).find((i) => i.metric === "compensation");
    const payLowConf = compInsight?.confidence === "Low" || nDisclosed < 10;
    el("brief-salary-basis").textContent = "Based on " + nDisclosed + " postings that state pay";
    const indBadge = el("brief-salary-indicative-badge");
    if (payLowConf && nDisclosed > 0) {
      indBadge.textContent = "indicative (" + nDisclosed + " postings)";
      indBadge.hidden = false;
    } else {
      indBadge.hidden = true;
    }

    const salChart = el("brief-salary-chart");
    clearChildren(salChart);
    const minV = comp.min;
    const q1V = comp.q1 ?? rec.salary_band?.min;
    const medV = comp.median;
    const q3V = comp.q3 ?? rec.salary_band?.max;
    const maxV = comp.max;

    if (nDisclosed > 0 && minV !== undefined && minV !== null && maxV !== undefined && maxV !== null) {
      const spanRange = Number(maxV) - Number(minV);
      const pos = (v) => {
        if (spanRange <= 0) return 50;
        return 10 + ((Number(v) - Number(minV)) / spanRange) * 80;
      };
      const minP = pos(minV);
      const q1P = pos(q1V ?? minV);
      const medP = pos(medV ?? q1V ?? minV);
      const q3P = pos(q3V ?? maxV);
      const maxP = pos(maxV);

      salChart.appendChild(nodeText("div", "sal-track-bg"));
      const whisker = nodeText("div", "sal-whisker");
      whisker.style.left = minP.toFixed(1) + "%";
      whisker.style.width = Math.max(0, maxP - minP).toFixed(1) + "%";

      const iqr = nodeText("div", "sal-iqr");
      iqr.style.left = q1P.toFixed(1) + "%";
      iqr.style.width = Math.max(3, q3P - q1P).toFixed(1) + "%";

      const tick = nodeText("div", "sal-med-tick");
      tick.style.left = medP.toFixed(1) + "%";

      const medLbl = nodeText("span", "sal-med-label", "Median " + formatMoney(medV, cur));
      medLbl.style.left = medP.toFixed(1) + "%";

      const lblMin = nodeText("span", "sal-tick-lbl", "Min " + formatMoney(minV, cur));
      lblMin.style.left = minP.toFixed(1) + "%";
      const lblQ1 = nodeText("span", "sal-tick-lbl is-q", "Q1 " + formatMoney(q1V, cur));
      lblQ1.style.left = q1P.toFixed(1) + "%";
      const lblQ3 = nodeText("span", "sal-tick-lbl is-q", "Q3 " + formatMoney(q3V, cur));
      lblQ3.style.left = q3P.toFixed(1) + "%";
      const lblMax = nodeText("span", "sal-tick-lbl", "Max " + formatMoney(maxV, cur));
      lblMax.style.left = maxP.toFixed(1) + "%";

      salChart.append(whisker, iqr, tick, medLbl, lblMin, lblQ1, lblQ3, lblMax);
    } else {
      salChart.appendChild(nodeText("p", "muted-small", "No disclosed annual salary figures available in retrieved postings."));
    }

    // Skills chart
    const skillsList = skillsObj.skills || [];
    const skillsWrap = el("brief-skills-list");
    clearChildren(skillsWrap);

    if (appState.skillsRankedOnly) {
      el("brief-skills-caption").textContent =
        "Ranked top skills from saved brief (lower bound from truncated snippets; percentages omitted where sample replay counts differ).";
      const ol = nodeText("ol", "ranked-skills-list");
      skillsList.slice(0, 10).forEach((item) => {
        ol.appendChild(nodeText("li", "", item.skill));
      });
      skillsWrap.appendChild(ol);
    } else {
      el("brief-skills-caption").textContent =
        "Share of the " +
        (notes.postings_analysed ?? 0) +
        " postings that mention each skill. Each posting counts once (lower bound from truncated snippets).";
      const top10 = skillsList.slice(0, 10);
      if (!top10.length) {
        skillsWrap.appendChild(nodeText("p", "muted-small", "No concrete technical skills extracted."));
      } else {
        top10.forEach((item) => {
          const row = nodeText("div", "bar-row");
          row.appendChild(nodeText("span", "bar-name", item.skill)).title = item.skill;
          const track = nodeText("div", "bar-track");
          const fill = nodeText("div", "bar-fill");
          fill.style.width = Math.min(100, Math.max(2, Number(item.pct || 0))).toFixed(1) + "%";
          track.appendChild(fill);
          row.append(
            track,
            nodeText("span", "bar-val", Math.round(Number(item.pct || 0)) + "% (" + item.count + ")")
          );
          skillsWrap.appendChild(row);
        });
      }
    }

    // Top hiring employers
    const empWrap = el("brief-employers-list");
    clearChildren(empWrap);
    const employers = (demand.top_employers || []).slice(0, 8);
    if (!employers.length) {
      empWrap.appendChild(nodeText("p", "muted-small", "No employer breakdown available."));
    } else {
      const maxEmp = Math.max(1, ...employers.map((e) => Number(e.count || 0)));
      employers.forEach((emp) => {
        const row = nodeText("div", "bar-row");
        row.appendChild(nodeText("span", "bar-name", emp.employer)).title = emp.employer;
        const track = nodeText("div", "bar-track is-employer");
        const fill = nodeText("div", "bar-fill");
        fill.style.width = ((Number(emp.count || 0) / maxEmp) * 100).toFixed(1) + "%";
        track.appendChild(fill);
        row.append(track, nodeText("span", "bar-val", String(emp.count)));
        empWrap.appendChild(row);
      });
    }

    // Recommendations
    el("rec-job-title").textContent = rec.job_title || "—";
    const band = rec.salary_band || {};
    if (band.min !== null && band.min !== undefined && band.max !== null && band.max !== undefined) {
      el("rec-salary-band").textContent =
        formatMoney(band.min, band.currency) + " to " + formatMoney(band.max, band.currency) + " a year";
    } else {
      el("rec-salary-band").textContent = "Not established";
    }
    el("rec-salary-basis").textContent = band.basis || "";

    const recChips = el("rec-skills-chips");
    clearChildren(recChips);
    (rec.top_skills || []).forEach((sk) => {
      recChips.appendChild(nodeText("span", "rec-chip", sk));
    });
    const recSkillsNote = el("rec-skills-note");
    if (rec.skills_note) {
      recSkillsNote.textContent = rec.skills_note;
      recSkillsNote.hidden = false;
    } else {
      recSkillsNote.hidden = true;
    }

    // Run notes accordions
    const qaWrap = el("notes-qa");
    clearChildren(qaWrap);
    const qs = notes.clarification_questions || [];
    const ans = notes.clarification_answers || [];
    if (!qs.length && !ans.length) {
      qaWrap.appendChild(nodeText("p", "", "None, request was clear."));
    } else {
      const ul = document.createElement("ul");
      qs.forEach((q, idx) => {
        const li = document.createElement("li");
        li.textContent = q + " → " + (ans[idx] || "Not answered");
        ul.appendChild(li);
      });
      qaWrap.appendChild(ul);
    }

    renderNotesList(el("notes-assumptions"), notes.assumptions, "None recorded.");
    renderNotesList(el("notes-limitations"), notes.limitations, "None recorded.");
    renderNotesList(el("notes-failures"), notes.failures, "None.");

    const logContainer = el("notes-full-log");
    clearChildren(logContainer);
    const logLines = appState.fullRunNotes || [];
    if (!logLines.length) {
      logContainer.appendChild(nodeText("p", "", "No execution log recorded."));
    } else {
      const ul = nodeText("ul", "notes-log-list");
      logLines.forEach((line) => {
        ul.appendChild(nodeText("li", "", line));
      });
      logContainer.appendChild(ul);
    }
  }

  function renderNotesList(container, items, emptyText) {
    clearChildren(container);
    if (!items || !items.length) {
      container.appendChild(nodeText("p", "", emptyText));
      return;
    }
    const ul = document.createElement("ul");
    items.forEach((item) => {
      ul.appendChild(nodeText("li", "", item));
    });
    container.appendChild(ul);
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
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  /* ---------------- EVENT WIRING ---------------- */

  function bindEvents() {
    window.addEventListener("hashchange", renderRoute);

    el("mode-live-btn").addEventListener("click", () => setRunMode("live"));
    el("mode-replay-btn").addEventListener("click", () => setRunMode("replay"));
    const forgetBtn = el("forget-memory-btn");
    if (forgetBtn) {
      forgetBtn.addEventListener("click", forgetMemoryPreferences);
    }

    const accessInput = el("access-code-input");
    if (accessInput) {
      accessInput.addEventListener("focus", () => setRunMode("live"));
      accessInput.addEventListener("input", () => {
        appState.accessCode = accessInput.value.trim();
        setRunMode("live");
      });
    }

    document.querySelectorAll(".example-chip").forEach((chip) => {
      chip.addEventListener("click", () => {
        el("request-input").value = chip.getAttribute("data-query") || "";
        el("request-input").focus();
      });
    });

    el("start-form").addEventListener("submit", (e) => {
      e.preventDefault();
      const raw = (el("request-input").value || "").trim();
      if (appState.mode === "replay") {
        const lower = raw.toLowerCase();
        const match =
          appState.samplesList.find((s) => s.request.toLowerCase() === lower) ||
          appState.samplesList[0];
        if (match) {
          startSampleReplay(match.name);
        } else {
          el("start-error-banner").textContent = "No saved samples available to replay.";
          el("start-error-banner").hidden = false;
        }
        return;
      }

      if (!raw) {
        el("start-error-banner").textContent = "Please enter a job role and location first.";
        el("start-error-banner").hidden = false;
        return;
      }
      startLiveRun(raw);
    });

    el("toggle-graph-btn").addEventListener("click", () => {
      appState.showGraph = !appState.showGraph;
      const btn = el("toggle-graph-btn");
      btn.setAttribute("aria-expanded", String(appState.showGraph));
      btn.querySelector("span").textContent = appState.showGraph ? "Hide graph" : "Show graph";
      el("graph-drawer").hidden = !appState.showGraph;
      if (appState.showGraph) renderWorkflowSvg();
    });

    el("stop-run-btn").addEventListener("click", handleStopRun);

    const approveChk = el("approve-plan-checkbox");
    if (approveChk) {
      approveChk.addEventListener("change", () => setRunMode("live"));
    }

    const addVarBtn = el("plan-variant-add-btn");
    const addVarInput = el("plan-variant-input");
    if (addVarBtn && addVarInput) {
      const _addVariant = () => {
        const val = addVarInput.value.trim();
        const errBanner = el("plan-error-banner");
        if (errBanner) errBanner.hidden = true;
        if (!val) return;
        if (appState.planVariants.length >= 6) {
          if (errBanner) {
            errBanner.textContent = "At most 6 title variants are allowed.";
            errBanner.hidden = false;
          }
          return;
        }
        if (!appState.planVariants.some((v) => v.toLowerCase() === val.toLowerCase())) {
          appState.planVariants.push(val);
        }
        addVarInput.value = "";
        renderPlanVariantChips();
      };
      addVarBtn.addEventListener("click", _addVariant);
      addVarInput.addEventListener("keydown", (e) => {
        if (e.key === "Enter") {
          e.preventDefault();
          _addVariant();
        }
      });
    }

    const approveBtn = el("approve-plan-btn");
    if (approveBtn) {
      approveBtn.addEventListener("click", () => {
        resumePlanDecision({ action: "approve" });
      });
    }

    const planForm = el("plan-approval-form");
    if (planForm) {
      planForm.addEventListener("submit", (e) => {
        e.preventDefault();
        const errBanner = el("plan-error-banner");
        if (errBanner) errBanner.hidden = true;

        const variants = (appState.planVariants || []).map((v) => v.trim()).filter(Boolean);
        const loc = (el("plan-location-input").value || "").trim();
        const days = parseInt(el("plan-days-select").value || "30", 10);
        const target = parseInt(el("plan-target-input").value || "100", 10);

        if (!variants.length) {
          if (errBanner) {
            errBanner.textContent = "Keep at least one title variant before fetching.";
            errBanner.hidden = false;
          }
          return;
        }
        if (!loc) {
          if (errBanner) {
            errBanner.textContent = "Location must not be empty.";
            errBanner.hidden = false;
          }
          return;
        }
        if (Number.isNaN(target)) {
          if (errBanner) {
            errBanner.textContent = "Target postings must be a valid number.";
            errBanner.hidden = false;
          }
          return;
        }

        resumePlanDecision({
          action: "edit",
          title_variants: variants,
          location: loc,
          max_days_old: days,
          target_postings: target,
        });
      });
    }

    el("clarify-form").addEventListener("submit", (e) => {
      e.preventDefault();
      const inputs = Array.from(el("clarify-questions-container").querySelectorAll(".q-input"));
      const answers = inputs.map((inp) => inp.value.trim());
      if (answers.some((a) => !a)) {
        el("clarify-error-banner").textContent =
          "Please answer each question or click 'Skip and use assumptions'.";
        el("clarify-error-banner").hidden = false;
        return;
      }
      el("clarify-error-banner").hidden = true;
      resumeLiveRun(answers);
    });

    el("skip-assumptions-btn").addEventListener("click", () => {
      el("clarify-error-banner").hidden = true;
      const answers = (appState.questions || []).map(() => "Not specified");
      resumeLiveRun(answers);
    });

    el("brief-run-again-btn").addEventListener("click", () => {
      el("request-input").value = "";
      navigateTo("#/start");
    });

    el("brief-download-json-btn").addEventListener("click", () => {
      if (!appState.briefData) return;
      triggerDownload("brief.json", JSON.stringify(appState.briefData, null, 2), "application/json");
    });

    el("brief-download-md-btn").addEventListener("click", () => {
      if (!appState.markdownText) return;
      triggerDownload("brief.md", appState.markdownText, "text/markdown;charset=utf-8");
    });

    el("brief-copy-summary-btn").addEventListener("click", async () => {
      if (!appState.briefData?.summary) return;
      try {
        await navigator.clipboard.writeText(appState.briefData.summary);
        const toast = el("brief-copy-feedback");
        toast.hidden = false;
        setTimeout(() => {
          toast.hidden = true;
        }, 2500);
      } catch (_e) {}
    });
  }

  document.addEventListener("DOMContentLoaded", () => {
    bindEvents();
    loadPublicConfig();
    loadMemoryPreferences();
    hydrateLandingPreview();
    loadSamplesList();
    renderRoute();
  });
})();
