(() => {
        "use strict";

        /* ------------------------------------------------------------------
         * GeneWeaver dashboard
         * API contract used (all relative to the page origin):
         *   GET  /backends                -> {items:[{id,label,available,message,gpu_name}]}
         *   GET  /genomes                 -> {items:[{genome_id,name,source_type,total_length,n_count,sequences:[{name,length,offset}]}]}
         *   POST /genomes                 (multipart FASTA upload, or JSON for a synthetic genome)
         *   POST /genomes/demo            DELETE /genomes/{id}
         *   GET  /guides                  POST /guides/batch {guides:[{name,sequence}]}
         *   GET  /jobs                    POST /jobs   GET /jobs/{id}   DELETE /jobs/{id}  (cancel)
         *   GET  /jobs/{id}/hits?limit&offset&mismatches&strand&chromosome -> {total,items}
         *   GET  /jobs/{id}/summary       -> {mismatch_histogram, scoring_model}   (optional; computed client-side if missing)
         *   GET  /benchmarks              -> {items:[...]}
         * ------------------------------------------------------------------ */

        // Base of mismatch_positions in the API: 0 = index into site_sequence, 1 = 1-based. Change if your backend differs.
        const MM_POS_BASE = 0;
        const PAGE_FETCH = 500;
        const PLOT_CAP = 2000;
        const COMPARE_CAP = 5000;
        const EXPORT_CAP = 50000;
        const JOB_WAIT_MS = 180000;
        const TERMINAL = ["COMPLETED", "FAILED", "CANCELLED"];
        const COLORS = ["#34d399", "#38bdf8", "#a78bfa", "#fbbf24", "#f87171"];

        const state = {
            genomes: [],
            guides: [],
            jobs: [],
            backends: [],
            activeJobId: null,
            job: null,
            pollTimer: null,
            watchStart: 0,
            tickTimer: null,
            hitsOffset: 0,
            hitsLimit: 25,
            hitsTotal: 0,
            allHits: [],
            allHitsTruncated: false,
            online: false,
            busy: false,
        };

        const el = (id) => document.getElementById(id);
        const isNum = (v) => typeof v === "number" && Number.isFinite(v);
        const fmtNum = (n) => (n == null || !Number.isFinite(Number(n)) ? "—" : Number(n).toLocaleString());
        const fmtFixed = (v, d, unit = "") => (isNum(v) ? v.toFixed(d) + unit : "—");
        const mbpOf = (bp) => (isNum(bp) ? (bp / 1 _000_000).toFixed(4) : "—");
        const colorFor = (k) => COLORS[Math.min(Math.max(Number(k) || 0, 0), COLORS.length - 1)];

        function escapeHtml(value) {
            return String(value ? ? "").replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;").replace(/'/g, "&#39;");
        }

        function showToast(msg, isError = false) {
            const toast = el("toast");
            toast.textContent = msg;
            toast.style.borderColor = isError ? "var(--danger)" : "var(--primary)";
            toast.classList.remove("hidden");
            clearTimeout(showToast._t);
            showToast._t = setTimeout(() => toast.classList.add("hidden"), 4500);
        }

        async function apiFetch(url, options = {}) {
            let res;
            try {
                res = await fetch(url, options);
            } catch (err) {
                throw new Error("Cannot reach the GeneWeaver API. Is the backend running?");
            }
            let data = null;
            try { data = await res.json(); } catch { data = null; }
            if (!res.ok) {
                const msg = (data && (data.message || data.detail)) || `Request failed (${res.status})`;
                throw new Error(typeof msg === "string" ? msg : JSON.stringify(msg));
            }
            return data;
        }
        const items = (data) => (data && Array.isArray(data.items) ? data.items : Array.isArray(data) ? data : []);
        const postJson = (url, body) => apiFetch(url, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });

        async function withBusy(buttons, fn) {
            buttons.forEach((b) => (b.disabled = true));
            try { return await fn(); } finally { buttons.forEach((b) => (b.disabled = false)); }
        }

        /* ---------------- backends ---------------- */
        async function loadBackends() {
            state.backends = items(await apiFetch("/backends"));
            const select = el("backendSelect");
            select.innerHTML = "";
            let gpuItem = null;
            for (const b of state.backends) {
                const opt = document.createElement("option");
                opt.value = b.id;
                opt.textContent = b.available ? b.label : `${b.label} (Unavailable)`;
                opt.disabled = !b.available;
                select.appendChild(opt);
                if (b.id === "gpu_cuda") gpuItem = b;
            }
            const preferred = state.backends.find((b) => b.id === "cpu_numpy" && b.available) || state.backends.find((b) => b.available);
            if (preferred) select.value = preferred.id;
            el("btnRunSearch").disabled = !preferred;

            const badge = el("gpuBadge");
            if (gpuItem && gpuItem.available) {
                badge.className = "badge badge-ok";
                badge.textContent = `CUDA GPU: ${gpuItem.gpu_name || "Available"}`;
            } else {
                badge.className = "badge badge-warn";
                badge.textContent = "CPU Mode (No CUDA GPU)";
            }
            updateBackendNote();
        }

        function updateBackendNote() {
            const found = state.backends.find((b) => b.id === el("backendSelect").value);
            const gpuInfo = state.backends.find((b) => b.id === "gpu_cuda");
            let note = found ? found.message || "" : "";
            if (gpuInfo && !gpuInfo.available && gpuInfo.message) note += (note ? " | " : "") + `GPU status: ${gpuInfo.message}`;
            el("backendNote").textContent = note;
        }

        /* ---------------- genomes ---------------- */
        async function loadGenomes(selectId = null) {
            state.genomes = items(await apiFetch("/genomes"));
            const select = el("genomeSelect");
            const prev = selectId || select.value;
            select.innerHTML = "";
            for (const g of state.genomes) {
                const opt = document.createElement("option");
                opt.value = g.genome_id;
                opt.textContent = `${g.name} (${fmtNum(g.total_length)} bp, ${(g.sequences || []).length} chr)`;
                select.appendChild(opt);
            }
            if (prev && state.genomes.some((g) => g.genome_id === prev)) select.value = prev;
            else if (state.genomes.length) select.value = state.genomes[0].genome_id;
            renderGenomeSummary();
        }

        function selectedGenome() {
            return state.genomes.find((g) => g.genome_id === el("genomeSelect").value) || null;
        }

        function renderGenomeSummary() {
            const box = el("genomeSummary");
            const chromFilter = el("filterChrom");
            const g = selectedGenome();
            chromFilter.innerHTML = '<option value="">All chromosomes</option>';
            el("btnRunSearch").disabled = !g || !state.backends.some((b) => b.available);
            if (!g) {
                box.className = "summary-box empty-state";
                box.textContent = "No genome selected. Load Demo Genome, upload FASTA, or generate synthetic.";
                el("btnDeleteGenome").disabled = true;
                return;
            }
            el("btnDeleteGenome").disabled = false;
            box.className = "summary-box";
            const seqs = g.sequences || [];
            const chromTags = seqs.slice(0, 8).map((c) => `${escapeHtml(c.name)} (${fmtNum(c.length)} bp)`).join(", ");
            const extra = seqs.length > 8 ? ` +${seqs.length - 8} more` : "";
            box.innerHTML = `
      <div><strong>${escapeHtml(g.name)}</strong> ${g.source_type ? `<span class="badge badge-muted">${escapeHtml(g.source_type)}</span>` : ""}</div>
      <div style="margin-top:0.35rem;">
        Length: <strong>${fmtNum(g.total_length)} bp</strong> (${mbpOf(g.total_length)} Mbp) &middot;
        Chromosomes: <strong>${seqs.length}</strong> &middot;
        N bases: <strong>${fmtNum(g.n_count)}</strong>
      </div>
      <div class="hint" style="margin-top:0.25rem;">${chromTags}${extra}</div>`;
    for (const c of seqs) {
      const opt = document.createElement("option");
      opt.value = c.name;
      opt.textContent = c.name;
      chromFilter.appendChild(opt);
    }
  }

  /* ---------------- guides ---------------- */
  async function loadGuides(autoSelectAll = false) {
    const prevChecked = new Set(getSelectedGuideIds());
    state.guides = items(await apiFetch("/guides"));
    const box = el("guideChecklist");
    box.innerHTML = "";
    if (!state.guides.length) {
      box.innerHTML = '<span class="hint">No guides registered yet.</span>';
      return;
    }
    state.guides.forEach((g, idx) => {
      const lbl = document.createElement("label");
      lbl.className = "check-item";
      const cb = document.createElement("input");
      cb.type = "checkbox";
      cb.value = g.guide_id;
      cb.checked = autoSelectAll || prevChecked.has(g.guide_id) || (prevChecked.size === 0 && idx === 0);
      const nameSpan = document.createElement("span");
      nameSpan.textContent = g.name;
      const code = document.createElement("code");
      code.textContent = g.sequence;
      lbl.append(cb, nameSpan, code);
      box.appendChild(lbl);
    });
  }

  function getSelectedGuideIds() {
    return Array.from(el("guideChecklist").querySelectorAll("input[type=checkbox]:checked")).map((cb) => cb.value);
  }

  const guideName = (id) => (state.guides.find((g) => g.guide_id === id) || {}).name || id;

  /* ---------------- jobs ---------------- */
  async function refreshJobList() {
    state.jobs = items(await apiFetch("/jobs"));
    const select = el("jobSelect");
    select.innerHTML = "";
    for (const j of state.jobs) {
      const opt = document.createElement("option");
      opt.value = j.job_id;
      opt.textContent = `${j.job_id} | ${j.backend} | k=${j.max_mismatches} | ${j.status} (${fmtNum(j.total_hits)} hits)`;
      select.appendChild(opt);
    }
    if (state.activeJobId && state.jobs.some((j) => j.job_id === state.activeJobId)) select.value = state.activeJobId;
  }

  async function loadJobs(selectJobId = null) {
    if (selectJobId) state.activeJobId = selectJobId;
    await refreshJobList();
    if (!state.jobs.some((j) => j.job_id === state.activeJobId)) state.activeJobId = state.jobs[0] ? state.jobs[0].job_id : null;
    if (state.activeJobId) {
      el("jobSelect").value = state.activeJobId;
      await refreshActiveJob();
    } else {
      stopPolling();
      state.job = null;
      resetJobPanels();
    }
  }

  function resetJobPanels() {
    const panel = el("jobStatusPanel");
    panel.className = "summary-box empty-state";
    panel.textContent = "Submit a search job to monitor execution state and timings.";
    el("progressBarWrap").classList.add("hidden");
    el("btnCancelJob").disabled = true;
    for (const id of ["perfBackend", "perfSize", "perfGuides", "perfTotal", "perfTransfer", "perfKernel", "perfThroughput", "perfSkippedN"]) el(id).textContent = "—";
    clearResults();
  }

  function clearResults() {
    state.allHits = [];
    state.hitsTotal = 0;
    el("hitsTableBody").innerHTML = '<tr><td colspan="9" class="empty-cell">No hits to display.</td></tr>';
    el("hitsPaginationInfo").textContent = "0 hits";
    el("btnPrevPage").disabled = true;
    el("btnNextPage").disabled = true;
    el("btnExportCsv").disabled = true;
    el("summaryScoreTag").textContent = "";
    el("histogramContainer").innerHTML = '<p class="hint">Run a search job to view mismatch distribution.</p>';
    el("positionPlotContainer").innerHTML = '<p class="hint">Run a search job to plot hit coordinates.</p>';
  }

  function statusBadgeClass(status) {
    if (status === "COMPLETED") return "badge-ok";
    if (status === "PENDING" || status === "RUNNING") return "badge-warn";
    if (status === "FAILED") return "badge-danger";
    return "badge-muted";
  }

  function stopPolling() {
    clearTimeout(state.pollTimer);
    clearInterval(state.tickTimer);
    state.pollTimer = null;
    state.tickTimer = null;
  }

  function startPolling() {
    if (state.pollTimer) return;
    if (!state.watchStart) state.watchStart = performance.now();
    state.pollTimer = setTimeout(async () => {
      state.pollTimer = null;
      try { await refreshActiveJob(); } catch (err) { stopPolling(); showToast(err.message, true); }
    }, 400);
    if (!state.tickTimer) {
      state.tickTimer = setInterval(() => {
        const node = el("jobElapsed");
        if (node) node.textContent = fmtFixed((performance.now() - state.watchStart) / 1000, 1, " s");
      }, 200);
    }
  }

  async function refreshActiveJob() {
    const id = state.activeJobId;
    if (!id) return;
    const job = await apiFetch(`/jobs/${encodeURIComponent(id)}`);
    if (id !== state.activeJobId) return; // user switched jobs while this request was in flight
    state.job = job;
    const inFlight = job.status === "PENDING" || job.status === "RUNNING";
    el("btnCancelJob").disabled = !inFlight;
    el("progressBarWrap").classList.toggle("hidden", !inFlight);

    const t = job.timings || {};
    const genome = state.genomes.find((g) => g.genome_id === job.genome_id);
    const guideCount = (job.guide_ids || []).length;
    const elapsed = inFlight ? fmtFixed((performance.now() - state.watchStart) / 1000, 1, " s") : fmtFixed(t.total_seconds, 3, " s");

    const panel = el("jobStatusPanel");
    panel.className = "summary-box";
    panel.innerHTML = `
      <div class="row-between">
        <strong>Job ${escapeHtml(job.job_id)}</strong>
        <span class="badge ${statusBadgeClass(job.status)}">${escapeHtml(job.status)}</span>
      </div>
      <div style="margin-top:0.35rem;">
        PAM: <code>${escapeHtml(job.pam)}</code> &middot;
        k &le; ${escapeHtml(job.max_mismatches)} &middot;
        Guides: ${guideCount} &middot;
        Hits: <strong>${fmtNum(job.total_hits)}</strong> &middot;
        Elapsed: <span id="jobElapsed">${elapsed}</span>
      </div>
      ${job.error_message ? `<div style="color:var(--danger);margin-top:0.3rem;">${escapeHtml(job.error_message)}</div>` : ""}`;

    el("perfBackend").textContent = job.backend || "—";
    el("perfSize").textContent = genome ? `${mbpOf(genome.total_length)} Mbp` : "—";
    el("perfGuides").textContent = String(guideCount);
    el("perfTotal").textContent = fmtFixed(t.total_seconds, 4, " s");
    el("perfTransfer").textContent = fmtFixed(t.transfer_seconds, 4, " s");
    el("perfKernel").textContent = fmtFixed(t.kernel_seconds, 4, " s");
    el("perfThroughput").textContent = fmtFixed(t.throughput_mbps, 2, " Mbp/s");
    el("perfSkippedN").textContent = fmtNum(job.skipped_n_sites);

    if (inFlight) {
      clearResults();
      startPolling();
      return;
    }
    stopPolling();
    state.watchStart = 0;
    refreshJobList().catch(() => {});
    if (job.status === "COMPLETED") {
      await loadAllHits(id);
      if (id !== state.activeJobId) return;
      await Promise.all([loadJobHits(), loadJobSummary()]);
    } else {
      clearResults();
    }
  }

  /* ---------------- hits / charts ---------------- */
  async function fetchHitsPaged(jobId, params, cap) {
    const out = [];
    let total = 0;
    while (out.length < cap) {
      const p = new URLSearchParams(params);
      p.set("limit", String(Math.min(PAGE_FETCH, cap - out.length)));
      p.set("offset", String(out.length));
      const page = await apiFetch(`/jobs/${encodeURIComponent(jobId)}/hits?${p.toString()}`);
      const batch = items(page);
      total = page && page.total != null ? page.total : out.length + batch.length;
      out.push(...batch);
      if (!batch.length || out.length >= total) break;
    }
    return { items: out, total };
  }

  async function loadAllHits(jobId) {
    const r = await fetchHitsPaged(jobId, {}, PLOT_CAP);
    state.allHits = r.items;
    state.allHitsTruncated = r.total > r.items.length;
    renderPositionPlot();
  }

  async function loadJobSummary() {
    if (!state.activeJobId) return;
    let hist = null;
    try {
      const summary = await apiFetch(`/jobs/${encodeURIComponent(state.activeJobId)}/summary`);
      el("summaryScoreTag").textContent = summary.scoring_model || "";
      hist = summary.mismatch_histogram;
    } catch {
      hist = {};
      for (const h of state.allHits) hist[h.mismatches] = (hist[h.mismatches] || 0) + 1;
      el("summaryScoreTag").textContent = state.allHitsTruncated ? `computed from first ${fmtNum(state.allHits.length)} hits` : "computed from loaded hits";
    }
    renderHistogram(hist || {});
  }

  function renderHistogram(hist) {
    const box = el("histogramContainer");
    const entries = Object.entries(hist).sort((a, b) => Number(a[0]) - Number(b[0]));
    if (!entries.length) {
      box.innerHTML = '<p class="hint">No hits, so there is no distribution to show.</p>';
      return;
    }
    const maxVal = Math.max(1, ...entries.map(([, v]) => v));
    const width = 460, height = 165, startX = 48;
    const slot = Math.min(76, (width - startX - 16) / entries.length);
    const barW = slot * 0.72;
    let bars = "";
    entries.forEach(([k, count], i) => {
      const h = Math.round((count / maxVal) * 105);
      const x = startX + i * slot;
      const y = 130 - h;
      bars += `
        <rect x="${x}" y="${y}" width="${barW}" height="${h}" rx="5" fill="${colorFor(k)}" opacity="0.88"><title>k=${escapeHtml(k)}: ${count} hits</title></rect>
        <text x="${x + barW / 2}" y="${Math.max(14, y - 5)}" fill="#e2e8f0" font-size="11" text-anchor="middle">${count}</text>
        <text x="${x + barW / 2}" y="150" fill="#94a3b8" font-size="11" text-anchor="middle">k=${escapeHtml(k)}</text>`;
    });
    box.innerHTML = `
      <svg viewBox="0 0 ${width} ${height}" width="100%" height="165" role="img" aria-label="Mismatch histogram">
        <line x1="32" y1="130" x2="${width - 16}" y2="130" stroke="#334155" stroke-width="1" />
        ${bars}
      </svg>`;
  }

  async function loadJobHits() {
    if (!state.activeJobId) return;
    const params = new URLSearchParams({ limit: String(state.hitsLimit), offset: String(state.hitsOffset) });
    const mm = el("filterMismatch").value, strand = el("filterStrand").value, chrom = el("filterChrom").value;
    if (mm !== "") params.set("mismatches", mm);
    if (strand !== "") params.set("strand", strand);
    if (chrom !== "") params.set("chromosome", chrom);

    const jobId = state.activeJobId;
    const page = await apiFetch(`/jobs/${encodeURIComponent(jobId)}/hits?${params.toString()}`);
    if (jobId !== state.activeJobId) return;
    const rows = items(page);
    state.hitsTotal = page && page.total != null ? page.total : rows.length;
    renderHitsTable(rows);
    const start = state.hitsTotal === 0 ? 0 : state.hitsOffset + 1;
    const end = Math.min(state.hitsTotal, state.hitsOffset + rows.length);
    el("hitsPaginationInfo").textContent = `Showing ${fmtNum(start)}-${fmtNum(end)} of ${fmtNum(state.hitsTotal)} hits`;
    el("btnPrevPage").disabled = state.hitsOffset === 0;
    el("btnNextPage").disabled = state.hitsOffset + state.hitsLimit >= state.hitsTotal;
    el("btnExportCsv").disabled = state.hitsTotal === 0;
  }

  function highlightMismatches(seq, mmPositions) {
    const mmSet = new Set((mmPositions || []).map((p) => Number(p) - MM_POS_BASE));
    return String(seq || "").split("").map((ch, idx) => (mmSet.has(idx) ? `<span class="mm-base-hi">${escapeHtml(ch)}</span>` : escapeHtml(ch))).join("");
  }

  function renderHitsTable(hits) {
    const tbody = el("hitsTableBody");
    if (!hits.length) {
      tbody.innerHTML = '<tr><td colspan="9" class="empty-cell">No matching hits found.</td></tr>';
      return;
    }
    tbody.innerHTML = hits.map((h) => {
      const pos = h.mismatch_positions || [];
      const mmPosText = pos.length ? pos.join(", ") : "—";
      return `
        <tr>
          <td>${escapeHtml(guideName(h.guide_id))}</td>
          <td>${escapeHtml(h.chromosome)}</td>
          <td class="mono">${fmtNum(h.position)}</td>
          <td class="mono">${escapeHtml(h.strand)}</td>
          <td><strong style="color:${colorFor(h.mismatches)}">${escapeHtml(h.mismatches)}</strong></td>
          <td class="mono">${escapeHtml(mmPosText)} (seed: ${escapeHtml(h.seed_mismatches ?? "—")})</td>
          <td class="mono">${highlightMismatches(h.site_sequence, pos)}</td>
          <td class="mono">${escapeHtml(h.pam_sequence)}</td>
          <td class="mono">${isNum(Number(h.score)) && h.score != null ? Number(h.score).toFixed(4) : "—"}</td>
        </tr>`;
    }).join("");
  }

  function renderPositionPlot() {
    const box = el("positionPlotContainer");
    const hits = state.allHits;
    const job = state.job;
    const genome = job && state.genomes.find((g) => g.genome_id === job.genome_id);
    if (!hits.length || !genome) {
      box.innerHTML = '<p class="hint">No hits to plot on genome track.</p>';
      return;
    }
    const seqs = genome.sequences || [];
    const offsets = new Map(seqs.map((c) => [c.name, c.offset || 0]));
    const totalLen = Math.max(1, genome.total_length);
    const width = 460, height = 165, padX = 24, trackW = width - 2 * padX, midY = 82;

    let dividers = "";
    for (const c of seqs.slice(1, 20)) {
      const x = padX + ((c.offset || 0) / totalLen) * trackW;
      dividers += `<line x1="${x.toFixed(1)}" y1="22" x2="${x.toFixed(1)}" y2="142" stroke="#334155" stroke-dasharray="3 3" />`;
    }
    let markers = "";
    for (const h of hits) {
      const x = padX + (((offsets.get(h.chromosome) || 0) + Number(h.position)) / totalLen) * trackW;
      const lift = 12 + Math.min(h.mismatches, 5) * 9;
      const y = h.strand === "+" ? midY - lift : midY + lift;
      markers += `<circle cx="${x.toFixed(1)}" cy="${y}" r="4.5" fill="${colorFor(h.mismatches)}" opacity="0.9"><title>${escapeHtml(guideName(h.guide_id))} ${escapeHtml(h.chromosome)}:${escapeHtml(h.position)} (${escapeHtml(h.strand)}) k=${escapeHtml(h.mismatches)}</title></circle>`;
    }
    const note = state.allHitsTruncated ? `showing first ${fmtNum(hits.length)} hits` : "";
    box.innerHTML = `
      <svg viewBox="0 0 ${width} ${height}" width="100%" height="165" role="img" aria-label="Genome position plot">
        <line x1="${padX}" y1="${midY}" x2="${width - padX}" y2="${midY}" stroke="#475569" stroke-width="2" />
        <text x="${padX}" y="18" fill="#94a3b8" font-size="10">+ strand</text>
        <text x="${padX}" y="155" fill="#94a3b8" font-size="10">- strand</text>
        <text x="${width - padX}" y="155" fill="#94a3b8" font-size="10" text-anchor="end">${escapeHtml(note)}</text>
        ${dividers}${markers}
      </svg>`;
  }

  /* ---------------- CSV export ---------------- */
  async function exportCsv() {
    if (!state.activeJobId) return;
    const params = {};
    const mm = el("filterMismatch").value, strand = el("filterStrand").value, chrom = el("filterChrom").value;
    if (mm !== "") params.mismatches = mm;
    if (strand !== "") params.strand = strand;
    if (chrom !== "") params.chromosome = chrom;
    const { items: rows, total } = await fetchHitsPaged(state.activeJobId, params, EXPORT_CAP);
    const q = (v) => `"${String(v ?? "").replace(/"/g, '""')}"`;
    const head = ["guide", "chromosome", "position", "strand", "mismatches", "mismatch_positions", "seed_mismatches", "site_sequence", "pam_sequence", "score"];
    const lines = [head.join(",")];
    for (const h of rows) {
      lines.push([guideName(h.guide_id), h.chromosome, h.position, h.strand, h.mismatches, (h.mismatch_positions || []).join(" "), h.seed_mismatches, h.site_sequence, h.pam_sequence, h.score].map(q).join(","));
    }
    const a = document.createElement("a");
    a.href = URL.createObjectURL(new Blob([lines.join("\n")], { type: "text/csv" }));
    a.download = `geneweaver_${state.activeJobId}_hits.csv`;
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
    showToast(total > rows.length ? `Exported first ${fmtNum(rows.length)} of ${fmtNum(total)} hits.` : `Exported ${fmtNum(rows.length)} hits.`);
  }

  /* ---------------- benchmarks ---------------- */
  async function loadBenchmarks() {
    const rows = items(await apiFetch("/benchmarks"));
    const tbody = el("benchmarksTableBody");
    if (!rows.length) {
      tbody.innerHTML = '<tr><td colspan="9" class="empty-cell">No benchmark runs recorded in database yet.</td></tr>';
      return;
    }
    tbody.innerHTML = rows.map((r) => `
      <tr>
        <td>${escapeHtml(r.scenario)}</td>
        <td class="mono">${escapeHtml(r.backend)}</td>
        <td>${isNum(r.genome_size_bp) ? (r.genome_size_bp / 1_000_000).toFixed(2) : "—"}</td>
        <td>${escapeHtml(r.num_guides ?? "—")}</td>
        <td>${escapeHtml(r.max_mismatches ?? "—")}</td>
        <td class="mono">${fmtFixed(r.median_total_seconds, 4)}</td>
        <td class="mono">${fmtFixed(r.median_throughput_mbps, 2)}</td>
        <td>${fmtNum(r.hits_found)}</td>
        <td>${r.matches_reference == null ? "—" : r.matches_reference ? "Yes" : "No"}</td>
      </tr>`).join("");
  }

  /* ---------------- searching ---------------- */
  const IUPAC_RE = /^[ACGTNRYSWKMBDHV]{1,8}$/;

  async function submitSearch(backend) {
    const genomeId = el("genomeSelect").value;
    const guideIds = getSelectedGuideIds();
    if (!genomeId) throw new Error("Please load or select a genome first.");
    if (!guideIds.length) throw new Error("Please select at least one guide.");
    if (!backend) throw new Error("No available backend selected.");
    const pam = el("pamInput").value.trim().toUpperCase();
    if (!IUPAC_RE.test(pam)) throw new Error("PAM must use IUPAC letters only (for example NGG).");
    return postJson("/jobs", { genome_id: genomeId, guide_ids: guideIds, pam, max_mismatches: Number(el("mismatchSelect").value), backend });
  }

  async function waitForJobApi(jobId, timeoutMs = JOB_WAIT_MS) {
    const deadline = Date.now() + timeoutMs;
    while (Date.now() < deadline) {
      const job = await apiFetch(`/jobs/${encodeURIComponent(jobId)}`);
      if (TERMINAL.includes(job.status)) return job;
      await new Promise((r) => setTimeout(r, 250));
    }
    throw new Error(`Timed out waiting for job ${jobId}`);
  }

  const hitKey = (h) => [h.guide_id, h.chromosome, h.position, h.strand, h.mismatches, (h.mismatch_positions || []).join(","), h.pam_sequence].join("|");

  async function verifyBackends() {
    const banner = el("compareBanner");
    const available = state.backends.filter((b) => b.available);
    if (available.length < 2) throw new Error("Need at least two available backends to compare.");
    banner.className = "compare-box";
    banner.textContent = "Running the same search on every available backend…";

    const submitted = [];
    for (const b of available) submitted.push(await submitSearch(b.id));
    const jobs = await Promise.all(submitted.map((j) => waitForJobApi(j.job_id)));
    const failed = jobs.filter((j) => j.status !== "COMPLETED");

    const ok = jobs.filter((j) => j.status === "COMPLETED");
    const fetched = await Promise.all(ok.map((j) => fetchHitsPaged(j.job_id, {}, COMPARE_CAP)));
    const base = ok.findIndex((j) => j.backend === "reference");
    const bi = base >= 0 ? base : 0;
    const counts = new Set(ok.map((j) => j.total_hits));
    const truncated = fetched.some((f) => f.total > f.items.length);
    const baseKeys = new Set(fetched[bi] ? fetched[bi].items.map(hitKey) : []);

    const parts = ok.map((j, i) => {
      const t = (j.timings || {}).total_seconds;
      let verdict = "";
      if (i !== bi && !truncated) {
        const keys = new Set(fetched[i].items.map(hitKey));
        const missing = [...baseKeys].filter((k) => !keys.has(k)).length;
        const extra = [...keys].filter((k) => !baseKeys.has(k)).length;
        verdict = missing === 0 && extra === 0 ? " ✓ identical" : ` ✗ ${missing} missing, ${extra} extra`;
      }
      return `${escapeHtml(j.backend)}: ${fmtNum(j.total_hits)} hits (${fmtFixed(t, 4)} s)${verdict}`;
    });

    let headline;
    let good = false;
    if (failed.length) headline = `INCOMPLETE — ${failed.map((j) => escapeHtml(`${j.backend} ${j.status}`)).join(", ")}`;
    else if (truncated) { headline = counts.size === 1 ? "Hit counts identical (hit sets not compared: more than " + fmtNum(COMPARE_CAP) + " hits)" : "MISMATCH in hit counts"; good = counts.size === 1; }
    else {
      const allSame = ok.every((j, i) => i === bi || (fetched[i].items.length === fetched[bi].items.length && fetched[i].items.every((h) => baseKeys.has(hitKey(h)))));
      headline = allSame ? "IDENTICAL hit sets" : "MISMATCH between backends";
      good = allSame;
    }
    banner.className = "compare-box " + (good ? "ok" : "bad");
    banner.innerHTML = `<strong>Cross-Backend Verification:</strong> ${headline} — ${parts.join(" | ")}`;

    const preferred = ok.find((j) => j.backend === "cpu_numpy") || ok[0];
    if (preferred) {
      state.hitsOffset = 0;
      await loadJobs(preferred.job_id);
    }
  }

  /* ---------------- event bindings ---------------- */
  const guard = (fn) => async (...args) => {
    try { await fn(...args); } catch (err) { showToast(err.message, true); }
  };

  el("genomeSelect").addEventListener("change", renderGenomeSummary);
  el("backendSelect").addEventListener("change", updateBackendNote);

  el("btnLoadDemo").addEventListener("click", guard(() => withBusy([el("btnLoadDemo")], async () => {
    const g = await apiFetch("/genomes/demo", { method: "POST" });
    await loadGenomes(g.genome_id);
    await loadGuides(true);
    showToast("Loaded demo genome and sample guides.");
  })));

  el("btnDeleteGenome").addEventListener("click", guard(async () => {
    const g = selectedGenome();
    if (!g) return;
    if (!window.confirm(`Delete genome "${g.name}"? Its jobs will be affected.`)) return;
    await apiFetch(`/genomes/${encodeURIComponent(g.genome_id)}`, { method: "DELETE" });
    await loadGenomes();
    await loadJobs();
    showToast("Genome deleted.");
  }));

  el("fastaUploadForm").addEventListener("submit", guard(async (e) => {
    e.preventDefault();
    const fileInput = el("fastaFile");
    if (!fileInput.files.length) throw new Error("Choose a FASTA file first.");
    const fd = new FormData();
    fd.append("file", fileInput.files[0]);
    const nameVal = el("fastaName").value.trim();
    if (nameVal) fd.append("name", nameVal);
    await withBusy([e.submitter || e.target.querySelector("button")], async () => {
      showToast("Uploading and encoding FASTA…");
      const g = await apiFetch("/genomes", { method: "POST", body: fd });
      await loadGenomes(g.genome_id);
      e.target.reset();
      showToast(`Uploaded genome '${g.name}'.`);
    });
  }));

  el("syntheticForm").addEventListener("submit", guard(async (e) => {
    e.preventDefault();
    const nFrac = Number(el("synNFrac").value);
    const payload = {
      name: el("synName").value.trim(),
      total_length: Number(el("synLength").value),
      num_chromosomes: Number(el("synChroms").value),
      seed: Number(el("synSeed").value),
      n_fraction: Number.isFinite(nFrac) ? nFrac : 0,
    };
    await withBusy([e.submitter || e.target.querySelector("button")], async () => {
      const g = await postJson("/genomes", payload);
      await loadGenomes(g.genome_id);
      showToast(`Generated synthetic genome '${g.name}'.`);
    });
  }));

  el("guideRegisterForm").addEventListener("submit", guard(async (e) => {
    e.preventDefault();
    const lines = el("guideTextInput").value.split(/\r?\n/).map((l) => l.trim()).filter(Boolean);
    if (!lines.length) throw new Error("Enter at least one 20-nt guide sequence.");
    const guides = lines.map((line, idx) => {
      const c = line.indexOf(":");
      const name = c >= 0 ? line.slice(0, c).trim() : "";
      const sequence = (c >= 0 ? line.slice(c + 1) : line).replace(/\s+/g, "").toUpperCase();
      if (!/^[ACGT]{20}$/.test(sequence)) throw new Error(`Line ${idx + 1}: a guide must be exactly 20 nt of A/C/G/T.`);
      return { name: name || `guide_${Date.now()}_${idx + 1}`, sequence };
    });
    await postJson("/guides/batch", { guides });
    el("guideTextInput").value = "";
    await loadGuides(true);
    showToast(`Registered ${guides.length} guide(s).`);
  }));

  el("btnSelectAllGuides").addEventListener("click", () => {
    const boxes = el("guideChecklist").querySelectorAll("input[type=checkbox]");
    const allChecked = Array.from(boxes).every((b) => b.checked);
    boxes.forEach((b) => (b.checked = !allChecked));
  });

  el("btnRunSearch").addEventListener("click", guard(() => withBusy([el("btnRunSearch"), el("btnCompareBackends")], async () => {
    el("compareBanner").classList.add("hidden");
    state.hitsOffset = 0;
    state.watchStart = 0;
    const job = await submitSearch(el("backendSelect").value);
    await loadGuides();
    await loadJobs(job.job_id);
  })));

  el("btnCompareBackends").addEventListener("click", guard(() => withBusy([el("btnRunSearch"), el("btnCompareBackends")], verifyBackends)));

  el("btnCancelJob").addEventListener("click", guard(async () => {
    if (!state.activeJobId) return;
    await apiFetch(`/jobs/${encodeURIComponent(state.activeJobId)}`, { method: "DELETE" });
    await refreshActiveJob();
    showToast("Cancellation requested.");
  }));

  el("jobSelect").addEventListener("change", guard(async (e) => {
    stopPolling();
    state.watchStart = 0;
    state.activeJobId = e.target.value;
    state.hitsOffset = 0;
    await refreshActiveJob();
  }));

  for (const fid of ["filterMismatch", "filterStrand", "filterChrom"]) {
    el(fid).addEventListener("change", guard(async () => {
      state.hitsOffset = 0;
      if (state.job && state.job.status === "COMPLETED") await loadJobHits();
    }));
  }

  el("btnPrevPage").addEventListener("click", guard(async () => {
    state.hitsOffset = Math.max(0, state.hitsOffset - state.hitsLimit);
    await loadJobHits();
  }));

  el("btnNextPage").addEventListener("click", guard(async () => {
    if (state.hitsOffset + state.hitsLimit < state.hitsTotal) {
      state.hitsOffset += state.hitsLimit;
      await loadJobHits();
    }
  }));

  el("btnExportCsv").addEventListener("click", guard(exportCsv));
  el("btnRefreshBenchmarks").addEventListener("click", guard(loadBenchmarks));

  /* ---------------- init ---------------- */
  async function init() {
    const steps = [loadBackends, loadGenomes, loadGuides, loadBenchmarks];
    const results = await Promise.allSettled(steps.map((fn) => fn()));
    const offline = results[0].status === "rejected" && results[1].status === "rejected";
    state.online = !offline;
    if (offline) {
      const badge = el("gpuBadge");
      badge.className = "badge badge-danger badge-btn";
      badge.textContent = "API offline — click to retry";
      badge.title = "Retry connecting to the backend";
      el("btnRunSearch").disabled = true;
      showToast(results[0].reason.message, true);
      return;
    }
    results.filter((r) => r.status === "rejected").forEach((r) => showToast(r.reason.message, true));
    try { await loadJobs(); } catch (err) { showToast(err.message, true); }
  }

  el("gpuBadge").addEventListener("click", () => { if (!state.online) init(); });
  clearResults();
  init();
})();