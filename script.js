(() => {
  "use strict";

  const tables = window.WEBRELAY_RESULTS.tables;
  const state = {
    tab: "main",
    sort: null,
    direction: "desc",
    query: "",
    group: "all",
  };

  const tableEl = document.querySelector("#leaderboard");
  const searchInput = document.querySelector("#model-search");
  const groupSelect = document.querySelector("#model-group");
  const resetOrderBtn = document.querySelector("#reset-order");
  const resultCount = document.querySelector("#result-count");
  const metricNote = document.querySelector("#metric-note");

  const escapeHtml = (value) =>
    String(value).replace(
      /[&<>"']/g,
      (ch) =>
        ({
          "&": "&amp;",
          "<": "&lt;",
          ">": "&gt;",
          '"': "&quot;",
          "'": "&#39;",
        })[ch],
    );

  function matchesGroup(row, tabConfig) {
    if (!tabConfig.supportsGroupFilter || state.group === "all") return true;
    if (state.group === "open") {
      return row.filterGroup === "open" || row.filterGroup === "ours";
    }
    return row.filterGroup === state.group;
  }

  function rowsForView() {
    const tab = tables[state.tab];
    const query = tab.supportsSearch === false ? "" : state.query;
    const filtered = tab.rows.filter(
      (row) =>
        matchesGroup(row, tab) &&
        row.model.toLowerCase().includes(query),
    );
    if (!state.sort) return filtered;

    return [...filtered].sort((a, b) => {
      if (a.summary && !b.summary) return 1;
      if (!a.summary && b.summary) return -1;
      const left = state.sort === "model" ? a.model : a.values[state.sort];
      const right = state.sort === "model" ? b.model : b.values[state.sort];
      if (left == null && right == null) return a.model.localeCompare(b.model);
      if (left == null) return 1;
      if (right == null) return -1;
      const diff =
        typeof left === "string" ? left.localeCompare(right) : left - right;
      return (
        (state.direction === "asc" ? diff : -diff) ||
        a.model.localeCompare(b.model)
      );
    });
  }

  function computeBestMap(tab) {
    const mode = tab.highlightMode;
    if (mode === "column-max") {
      const pool = tab.rows.filter((r) => !r.summary);
      const map = {};
      for (const m of tab.metrics) {
        const nums = pool
          .map((r) => r.values[m.key])
          .filter((v) => typeof v === "number" && Number.isFinite(v));
        if (nums.length) {
          map[m.key] =
            m.direction === "asc" ? Math.min(...nums) : Math.max(...nums);
        }
      }
      return { mode, map };
    }

    if (mode === "section-max") {
      const map = {};
      const sections = [...new Set(tab.rows.map((r) => r.section || "_"))];
      for (const sec of sections) {
        const pool = tab.rows.filter(
          (r) => (r.section || "_") === sec && !r.summary,
        );
        map[sec] = {};
        for (const m of tab.metrics) {
          const nums = pool
            .map((r) => r.values[m.key])
            .filter((v) => typeof v === "number" && Number.isFinite(v));
          if (nums.length) {
            map[sec][m.key] =
              m.direction === "asc" ? Math.min(...nums) : Math.max(...nums);
          }
        }
      }
      return { mode, map };
    }

    return { mode, map: null };
  }

  function isCellStrong(row, metric, bestInfo, tab) {
    const val = row.values[metric.key];
    if (typeof val !== "number" || !Number.isFinite(val)) return false;

    if (bestInfo.mode === "column-max") {
      return !row.summary && val === bestInfo.map[metric.key];
    }

    if (bestInfo.mode === "section-max") {
      const sec = row.section || "_";
      return !row.summary && val === bestInfo.map[sec]?.[metric.key];
    }

    if (bestInfo.mode === "row-metric-family" && metric.family) {
      const peerKeys = tab.metrics
        .filter((m) => m.family === metric.family)
        .map((m) => m.key);
      const vals = peerKeys
        .map((k) => row.values[k])
        .filter((v) => typeof v === "number" && Number.isFinite(v));
      if (!vals.length) return false;
      const best =
        metric.direction === "asc" ? Math.min(...vals) : Math.max(...vals);
      return val === best;
    }

    return false;
  }

  function formatDelta(delta) {
    if (typeof delta !== "number" || !Number.isFinite(delta)) return "";
    const pos = delta >= 0;
    const sign = pos ? "+" : "−";
    const cls = pos ? "delta delta-pos" : "delta delta-neg";
    return `<span class="${cls}">${sign}${Math.abs(delta).toFixed(1)}</span>`;
  }

  function renderHeader(tab) {
    const hasGroups = Array.isArray(tab.groups) && tab.groups.length > 0;
    const allowSort = tab.supportsSearch !== false;
    const modelHeader = (rowspan) => {
      const sorted = state.sort === "model";
      const ariaSort = sorted
        ? state.direction === "asc"
          ? "ascending"
          : "descending"
        : "none";
      if (!allowSort) {
        return `<th scope="col" ${rowspan ? 'rowspan="2"' : ""} class="model-column">${escapeHtml(tab.modelHeading || "Model")}</th>`;
      }
      return `<th scope="col" ${rowspan ? 'rowspan="2"' : ""} class="model-column" aria-sort="${ariaSort}"><button data-sort="model" type="button">${escapeHtml(tab.modelHeading || "Model")}</button></th>`;
    };

    const metricCell = (metric) => {
      const sortable = metric.sortable !== false;
      const sorted = state.sort === metric.key;
      const ariaSort = sorted
        ? state.direction === "asc"
          ? "ascending"
          : "descending"
        : "none";
      const arrow =
        metric.direction === "asc"
          ? " &darr;"
          : metric.direction === "desc"
            ? " &uarr;"
            : "";
      if (!sortable) {
        return `<th scope="col">${escapeHtml(metric.label)}${arrow}</th>`;
      }
      return `<th scope="col" aria-sort="${ariaSort}"><button data-sort="${metric.key}" type="button">${escapeHtml(metric.label)}${arrow}</button></th>`;
    };

    let html = "";
    if (hasGroups) {
      html += "<tr>" + modelHeader(true);
      for (const grp of tab.groups) {
        const iconHtml = grp.icon
          ? `<img class="harness-icon" src="${escapeHtml(grp.icon)}" width="18" height="18" alt="" />`
          : "";
        html += `<th class="metric-group" scope="colgroup" colspan="${grp.span}"><span class="metric-group-inner">${iconHtml}<span>${escapeHtml(grp.label)}</span></span></th>`;
      }
      html += "</tr>";
      html +=
        '<tr class="metric-row">' +
        tab.metrics.map(metricCell).join("") +
        "</tr>";
    } else {
      html +=
        '<tr class="metric-row">' +
        modelHeader(false) +
        tab.metrics.map(metricCell).join("") +
        "</tr>";
    }

    if (tab.subrow) {
      html +=
        `<tr class="subrow"><th scope="row">${escapeHtml(tab.subrow.label)}</th>` +
        tab.metrics
          .map((m) => `<td>${escapeHtml(tab.subrow.values[m.key] ?? "")}</td>`)
          .join("") +
        "</tr>";
    }

    tableEl.querySelector("thead").innerHTML = html;
  }

  function renderLeaderboard() {
    const tab = tables[state.tab];
    const showSearch = tab.supportsSearch !== false;
    searchInput.hidden = !showSearch;
    resetOrderBtn.hidden = !showSearch;
    groupSelect.hidden = !tab.supportsGroupFilter;
    tableEl.querySelector("caption").innerHTML = tab.caption;
    renderHeader(tab);

    const bestInfo = computeBestMap(tab);
    const rows = rowsForView();
    const colCount = tab.metrics.length + 1;
    const body = [];
    let prevSection = null;

    for (const row of rows) {
      if (
        !state.sort &&
        tab.sectionLabels &&
        row.section &&
        row.section !== prevSection
      ) {
        body.push(
          `<tr class="group-heading"><th scope="rowgroup" colspan="${colCount}">${escapeHtml(tab.sectionLabels[row.section])}</th></tr>`,
        );
      }
      prevSection = row.section || null;

      const rowClasses = [];
      if (row.ours) rowClasses.push("model-ours");
      if (row.summary) rowClasses.push("summary-row");

      const cells = tab.metrics
        .map((metric) => {
          const val = row.values[metric.key];
          if (val == null) {
            return '<td class="unreported" aria-label="Not reported">&mdash;</td>';
          }
          const formatted =
            typeof val === "number" && Number.isFinite(val)
              ? val.toFixed(metric.digits ?? 1)
              : escapeHtml(val);
          const strong = isCellStrong(row, metric, bestInfo, tab);
          const deltaHtml = row.deltas ? formatDelta(row.deltas[metric.key]) : "";
          return `<td class="${strong ? "metric-strong" : ""}">${formatted}${deltaHtml}</td>`;
        })
        .join("");

      body.push(
        `<tr class="${rowClasses.join(" ")}" data-model="${escapeHtml(row.model)}"><td class="model-cell"><span class="table-model">${escapeHtml(row.model)}</span></td>${cells}</tr>`,
      );
    }

    tableEl.querySelector("tbody").innerHTML =
      body.join("") ||
      `<tr><td colspan="${colCount}" class="empty-results">No entries match your search.</td></tr>`;

    const modelRows = rows.filter((r) => !r.summary).length;
    const hasSummary = rows.some((r) => r.summary);
    resultCount.textContent =
      state.tab === "layers"
        ? `${modelRows} grading configurations`
        : `${modelRows} models${hasSummary ? " + mean summary row" : ""}`;
    metricNote.textContent = tab.note;
  }

  function selectTab(button) {
    document.querySelectorAll("[data-tab]").forEach((tab) => {
      const active = tab === button;
      tab.setAttribute("aria-selected", String(active));
      tab.tabIndex = active ? 0 : -1;
    });
  }

  document.querySelectorAll("[data-tab]").forEach((button) =>
    button.addEventListener("click", () => {
      selectTab(button);
      state.tab = button.dataset.tab;
      state.sort = null;
      state.direction = "desc";
      document
        .querySelector("#leaderboard-panel")
        .setAttribute("aria-labelledby", button.id);
      renderLeaderboard();
    }),
  );

  document.querySelector("#reset-order").addEventListener("click", () => {
    state.sort = null;
    renderLeaderboard();
  });

  tableEl.querySelector("thead").addEventListener("click", (event) => {
    const button = event.target.closest("[data-sort]");
    if (!button) return;
    const key = button.dataset.sort;
    const tab = tables[state.tab];
    const defaultDir =
      key === "model"
        ? "asc"
        : tab.metrics.find((m) => m.key === key)?.direction || "desc";
    state.direction =
      state.sort === key
        ? state.direction === "asc"
          ? "desc"
          : "asc"
        : defaultDir;
    state.sort = key;
    renderLeaderboard();
    tableEl.querySelector(`[data-sort="${key}"]`)?.focus({ preventScroll: true });
  });

  searchInput.addEventListener("input", (event) => {
    state.query = event.target.value.toLowerCase().trim();
    renderLeaderboard();
  });

  groupSelect.addEventListener("change", (event) => {
    state.group = event.target.value;
    renderLeaderboard();
  });

  document.querySelector("#export-csv").addEventListener("click", () => {
    const tab = tables[state.tab];
    const quote = (value) => '"' + String(value).replaceAll('"', '""') + '"';

    const headerLabels = tab.metrics.map((m) => {
      if (state.tab === "harness") {
        const harnessName = m.key.startsWith("hermes")
          ? "Hermes"
          : m.key.startsWith("bu")
            ? "Browser Use"
            : m.key.startsWith("oc")
              ? "OpenClaw"
              : "BrowseHarness";
        return `${harnessName} ${m.label} (%)`;
      }
      return m.label + (m.unit ? ` (${m.unit})` : "");
    });

    const lines = [
      [tab.modelHeading || "Model", ...headerLabels],
      ...rowsForView().map((row) => [
        row.model,
        ...tab.metrics.map((m) => {
          const val = row.values[m.key];
          if (typeof val === "number" && Number.isFinite(val)) {
            return val.toFixed(m.digits ?? 1);
          }
          return val ?? "";
        }),
      ]),
    ];

    const url = URL.createObjectURL(
      new Blob(
        ["\ufeff" + lines.map((r) => r.map(quote).join(",")).join("\r\n")],
        { type: "text/csv;charset=utf-8" },
      ),
    );
    const link = document.createElement("a");
    link.href = url;
    link.download = `webrelay-${state.tab}.csv`;
    link.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  });

  document.querySelectorAll("[role=tablist]").forEach((list) =>
    list.addEventListener("keydown", (event) => {
      if (!["ArrowLeft", "ArrowRight", "Home", "End"].includes(event.key))
        return;
      const tabs = [...list.querySelectorAll("[role=tab]")];
      const current = tabs.indexOf(document.activeElement);
      if (current < 0) return;
      event.preventDefault();
      const next =
        event.key === "Home"
          ? 0
          : event.key === "End"
            ? tabs.length - 1
            : (current + (event.key === "ArrowRight" ? 1 : -1) + tabs.length) %
              tabs.length;
      tabs[next].focus();
      tabs[next].click();
    }),
  );

  // Expanded trajectory modal
  const dialog = document.querySelector("#trajectory-dialog");
  const inlineFrame = document.querySelector("#trajectory-frame");
  const expandedFrame = document.querySelector("#expanded-trajectory-frame");
  const viewerUrl = "./assets/trajectory_viewer_lh-042.html";

  document
    .querySelector("#expand-trajectory")
    .addEventListener("click", () => {
      let hash = "";
      try {
        hash = inlineFrame.contentWindow?.location?.hash || "";
      } catch {
        hash = "";
      }
      expandedFrame.src = viewerUrl + hash;
      dialog.showModal();
    });

  document
    .querySelector("#close-trajectory")
    .addEventListener("click", () => dialog.close());

  dialog.addEventListener("click", (event) => {
    if (event.target === dialog) {
      const box = dialog.getBoundingClientRect();
      if (
        event.clientX < box.left ||
        event.clientX > box.right ||
        event.clientY < box.top ||
        event.clientY > box.bottom
      ) {
        dialog.close();
      }
    }
  });

  dialog.addEventListener("close", () => {
    expandedFrame.src = "about:blank";
  });

  // Copy BibTeX button
  const copyBtn = document.querySelector("#copy-bibtex");
  const bibtexEl = document.querySelector("#bibtex-code");
  copyBtn?.addEventListener("click", async () => {
    const text = bibtexEl.textContent || "";
    try {
      await navigator.clipboard.writeText(text);
      copyBtn.textContent = "Copied!";
    } catch {
      const range = document.createRange();
      range.selectNodeContents(bibtexEl);
      const sel = window.getSelection();
      sel.removeAllRanges();
      sel.addRange(range);
      copyBtn.textContent = "Selected";
    }
    setTimeout(() => {
      copyBtn.textContent = "Copy BibTeX";
    }, 1800);
  });

  renderLeaderboard();
})();
