"use strict";

// Data files are written by scripts/build_leaderboard_data.py. They are loaded
// with <script> tags, not fetch(), so that the page also works from disk.
const DATA_GLOBAL = "STEB_LEADERBOARD_DATA";
const VERSIONS = ["v1", "paper"];
const DEFAULT_VERSION = "v1";
const TABS = ["operational", "attributes", "multilingual", "applications", "shared"];
const DEFAULT_TAB = "operational";

const TASK_LABELS = {
  clustering: "Clustering",
  all_to_all_pair_classification: "All-to-all pairs",
  pre_defined_pair_classification: "Pre-defined pairs",
  order_alignment: "Order alignment",
  retrieval: "Retrieval",
  probing: "Probing",
};
const MULTILINGUAL_LABELS = {
  pre_defined_pair_classification: "Verification",
  retrieval: "Retrieval",
};
const APPLICATION_LABELS = {
  ai_text_detection: "AI-text detection",
  ai_text_detection_adversarial: "Adversarial detection",
  authorship_verification: "Verification",
  authorship_verification_easy: "Verification, easy",
  authorship_verification_medium: "Verification, medium",
  authorship_verification_hard: "Verification, hard",
  authorship_retrieval: "Retrieval",
};

// Each tab shows one board, except Applications, which shows every board of
// the applications track.
const MAIN_BOARDS = {
  operational: { board: "operational", scoreLabel: "Operational score", labels: TASK_LABELS },
  attributes: { board: "definitional", scoreLabel: "Definitional score", labels: {} },
  multilingual: { board: "multilingual", scoreLabel: "Multilingual score", labels: MULTILINGUAL_LABELS },
};
const DEFAULT_APPLICATION = "ai_text_detection";

const VERSION_NOTES = {
  v1: (data) => `Shared-task version: ${countDatasets(data)} datasets, boards frozen ${data.frozen_date || "(unknown)"}. ` +
    "The causal language models were rerun after a padding fix, so their scores differ from the paper.",
  paper: (data) => `Published scores of the STEB paper, kept as a frozen reference: ${countDatasets(data)} datasets, ` +
    `paper boards frozen ${data.frozen_date || "(unknown)"}.`,
};

const TAB_NOTES = {
  operational: "Within each task, datasets are averaged inside frozen redundancy clusters, then the clusters are averaged. " +
    "The score is the mean of the six tasks.",
  attributes: "Scores against the style definition of Wegmann et al. (2026). The score is the mean of three axes: " +
    "Object of Study (the mean of its six columns), Linguistic Features and Content Independence.",
  multilingual: "Mean of the verification and retrieval means, over non-English datasets only.",
  applications: "Each application is a plain mean over its datasets. Adversarial detection is shown but not ranked. " +
    "It has three datasets, on which three models score 99 or higher, and it only asks human or machine, " +
    "while the main detection board asks models to tell individual generators apart, so the two are not comparable.",
};

const state = {
  version: DEFAULT_VERSION,
  tab: DEFAULT_TAB,
  sortKey: null,
  sortDir: -1,
  filter: "",
  category: "",
  expanded: new Set(),
};

let DATA = null;

// ---------------------------------------------------------------- loading

function loadVersion(version) {
  const loaded = (window[DATA_GLOBAL] || {})[version];
  if (loaded) return Promise.resolve(loaded);
  return new Promise((resolve, reject) => {
    const script = document.createElement("script");
    script.src = `data/${version}.js`;
    script.onload = () => {
      const data = (window[DATA_GLOBAL] || {})[version];
      data ? resolve(data) : reject(new Error(`data/${version}.js did not register version ${version}`));
    };
    script.onerror = () => reject(new Error(`could not load data/${version}.js`));
    document.head.appendChild(script);
  });
}

async function selectVersion(version) {
  state.version = version;
  try {
    DATA = indexData(await loadVersion(version));
  } catch (error) {
    DATA = null;
    showError(`No data for version ${version} (${error.message}). Run scripts/build_leaderboard_data.py first.`);
    return;
  }
  fillCategories();
  render();
}

function indexData(data) {
  const resultsByBoard = {};
  const boardsById = {};
  for (const board of data.boards) {
    boardsById[board.id] = board;
    resultsByBoard[board.id] = Object.fromEntries(board.results.map((r) => [r.model, r]));
  }
  return { ...data, boardsById, resultsByBoard };
}

// ---------------------------------------------------------------- columns

function getColumns(tab) {
  if (tab === "applications") {
    return DATA.boards
      .filter((board) => board.track === "applications")
      .map((board) => scoreColumn(board, APPLICATION_LABELS[board.id] || board.title));
  }
  const spec = MAIN_BOARDS[tab];
  const board = DATA.boardsById[spec.board];
  const columns = board.columns.map((column) => ({
    key: `${board.id}:${column.name}`,
    label: spec.labels[column.name] || column.name,
    board,
    component: column.name,
    level: column.level,
    entries: column.entries,
    metrics: column.metrics,
    ranked: board.ranked,
    isScore: false,
  }));
  // The board score comes first, right after the model, so it is never cut off.
  return [scoreColumn(board, spec.scoreLabel), ...columns];
}

function scoreColumn(board, label) {
  return {
    key: `${board.id}:score`,
    label,
    board,
    component: null,
    entries: board.entries.map((_, i) => i),
    metrics: board.metrics,
    ranked: board.ranked,
    isScore: true,
  };
}

function defaultSortKey(tab) {
  return tab === "applications" ? `${DEFAULT_APPLICATION}:score` : `${MAIN_BOARDS[tab].board}:score`;
}

// The rank shown is always a board's official rank. In Applications it is
// the rank on the sorted board, or on AI-text detection when the sorted
// column is not ranked.
function getRankBoard(columns, sortColumn) {
  if (state.tab !== "applications") return columns[0].board;
  return sortColumn && sortColumn.ranked ? sortColumn.board : DATA.boardsById[DEFAULT_APPLICATION];
}

function getValue(column, model) {
  const result = DATA.resultsByBoard[column.board.id][model];
  if (!result) return null;
  const value = column.isScore ? result.score : result.components[column.component];
  return value === undefined ? null : value;
}

function getDatasets(column) {
  return [...new Set(column.entries.map((i) => DATA.entries[column.board.entries[i].entry].dataset))];
}

function countDatasets(data) {
  return new Set(data.entries.map((entry) => entry.dataset)).size;
}

// ---------------------------------------------------------------- rendering

function render() {
  if (!DATA) return;
  writeHash();
  document.querySelectorAll("#versions button").forEach((b) => b.classList.toggle("active", b.dataset.version === state.version));
  document.querySelectorAll("#tabs .tab").forEach((b) => b.classList.toggle("active", b.dataset.tab === state.tab));
  document.getElementById("version-note").textContent = VERSION_NOTES[state.version](DATA);
  document.getElementById("data-summary").textContent =
    `${Object.keys(DATA.models).length} models · version ${DATA.version} · built ${formatDate(DATA.generated_at)}`;

  const isShared = state.tab === "shared";
  document.getElementById("board-view").hidden = isShared;
  document.getElementById("shared-view").hidden = !isShared;
  if (isShared) return;

  const columns = getColumns(state.tab);
  if (!columns.some((c) => c.key === state.sortKey)) {
    state.sortKey = defaultSortKey(state.tab);
    state.sortDir = -1;
  }
  const sortColumn = columns.find((c) => c.key === state.sortKey);
  const rankBoard = getRankBoard(columns, sortColumn);

  document.getElementById("tab-note").textContent = TAB_NOTES[state.tab];
  renderHead(columns, rankBoard);
  renderBody(columns, sortColumn, rankBoard);
  renderColumnsInfo(columns);
}

function renderHead(columns, rankBoard) {
  const head = document.getElementById("table-head");
  head.replaceChildren(
    el("th", { className: "left static", title: `Rank on ${rankBoard.title}` }, ["Rank"]),
    el("th", { className: "left static" }, ["Model"]),
  );
  for (const column of columns) {
    const datasets = getDatasets(column);
    const th = el("th", {
      className: column.isScore && state.tab !== "applications" ? "score-col" : "",
      title: `${datasets.length} datasets · metric: ${column.metrics.join(", ")}` + (column.ranked ? "" : " · not ranked"),
    }, [column.label + (column.ranked ? "" : " (not ranked)")]);
    th.appendChild(el("span", { className: "count" }, [`${datasets.length} datasets`]));
    if (!column.ranked) {
      th.classList.add("unranked");
    } else {
      if (column.key === state.sortKey) {
        th.classList.add("sorted");
        th.appendChild(el("span", { className: "arrow" }, [state.sortDir === -1 ? "▼" : "▲"]));
      }
      th.addEventListener("click", () => {
        if (state.sortKey === column.key) state.sortDir *= -1;
        else { state.sortKey = column.key; state.sortDir = -1; }
        render();
      });
    }
    head.appendChild(th);
  }
}

function renderBody(columns, sortColumn, rankBoard) {
  const models = Object.keys(DATA.models).filter((model) => {
    const info = DATA.models[model];
    return model.toLowerCase().includes(state.filter) && (!state.category || info.category === state.category);
  });
  models.sort((a, b) => compareValues(getValue(sortColumn, a), getValue(sortColumn, b)) || a.localeCompare(b));

  // Best and second best are taken over all models, so filtering does not move them.
  const highlights = Object.fromEntries(columns.map((c) => [c.key, getBestSecond(c)]));
  const rankResults = DATA.resultsByBoard[rankBoard.id];

  const body = document.getElementById("table-body");
  body.replaceChildren();
  for (const model of models) {
    const expanded = state.expanded.has(model);
    const row = el("tr", { className: "model-row" });
    const rank = rankResults[model] ? rankResults[model].rank : null;
    row.appendChild(el("td", { className: "left rank" }, [rank === null ? "—" : String(rank)]));
    row.appendChild(renderModelCell(model, expanded));
    for (const column of columns) row.appendChild(renderValueCell(column, model, highlights[column.key]));
    body.appendChild(row);
    if (expanded) body.appendChild(renderDetail(model, columns, columns.length + 2));
  }
}

function compareValues(a, b) {
  if (a === null && b === null) return 0;
  if (a === null) return 1;
  if (b === null) return -1;
  return (a - b) * state.sortDir;
}

function getBestSecond(column) {
  if (!column.ranked) return {};
  const values = [...new Set(Object.keys(DATA.models).map((m) => getValue(column, m)).filter((v) => v !== null))]
    .sort((a, b) => b - a);
  return { best: values[0], second: values[1] };
}

function renderModelCell(model, expanded) {
  const info = DATA.models[model];
  const toggle = el("button", { className: "expand", title: "Show per-dataset scores" }, [expanded ? "▾" : "▸"]);
  toggle.addEventListener("click", () => {
    expanded ? state.expanded.delete(model) : state.expanded.add(model);
    render();
  });
  const name = info.url
    ? el("a", { className: "model-link", href: info.url, target: "_blank", rel: "noopener" }, [model])
    : el("span", {}, [model]);
  const cell = el("td", { className: "left model" }, [el("div", { className: "model-name" }, [toggle, name])]);
  if (info.category) cell.appendChild(el("span", { className: "category" }, [info.category]));
  return cell;
}

function renderValueCell(column, model, highlight) {
  const value = getValue(column, model);
  if (value === null) {
    const result = DATA.resultsByBoard[column.board.id][model];
    const lacking = result ? countLacking(column, result) : column.entries.length;
    return el("td", { className: "null", title: `${lacking} of ${column.entries.length} entries missing` }, ["—"]);
  }
  const cell = el("td", { className: column.isScore && state.tab !== "applications" ? "score-col" : "" }, [value.toFixed(2)]);
  if (!column.ranked) cell.classList.add("unranked-cell");
  else if (value === highlight.best) cell.classList.add("best");
  else if (value === highlight.second) cell.classList.add("second");
  return cell;
}

function countLacking(column, result) {
  const lacking = new Set([...result.missing, ...result.mismatched.map((m) => m.entry)]);
  return column.entries.filter((i) => lacking.has(column.board.entries[i].entry)).length;
}

// Per-dataset scores of one model, grouped by the tab's columns.
function renderDetail(model, columns, span) {
  const container = el("div");
  for (const column of columns) {
    if (column.isScore && state.tab !== "applications") continue;
    if (column.level === "axis") continue;
    container.appendChild(el("h3", {}, [column.isScore ? column.board.title : column.label]));
    container.appendChild(renderEntryTable(model, column));
  }
  container.className = "detail-inner";
  return el("tr", { className: "detail" }, [el("td", { colSpan: span }, [container])]);
}

function renderEntryTable(model, column) {
  const result = DATA.resultsByBoard[column.board.id][model] || { missing: [], mismatched: [] };
  const missing = new Set(result.missing);
  const mismatched = Object.fromEntries(result.mismatched.map((m) => [m.entry, m]));
  const values = DATA.values[model] || [];
  const getGroup = (boardEntry) => boardEntry.cluster || "";
  const hasGroups = column.entries.some((i) => getGroup(column.board.entries[i]));
  const headers = ["Dataset", "Task", "Metric", "Episodes", ...(hasGroups ? ["Cluster"] : []), "Score"];

  const table = el("table", {}, [
    el("thead", {}, [el("tr", {}, headers.map((h) => el("th", { className: h === "Score" ? "num" : "" }, [h])))]),
  ]);
  const body = el("tbody");
  for (const position of column.entries) {
    const boardEntry = column.board.entries[position];
    const entry = DATA.entries[boardEntry.entry];
    const value = values[boardEntry.entry];
    let scoreCell;
    if (mismatched[boardEntry.entry]) {
      const m = mismatched[boardEntry.entry];
      scoreCell = el("td", { className: "num bad" }, [`ran ${m.found}, needs ${m.expected}`]);
    } else if (missing.has(boardEntry.entry) || value === null || value === undefined) {
      scoreCell = el("td", { className: "num bad" }, ["missing"]);
    } else {
      scoreCell = el("td", { className: "num" }, [value.toFixed(2)]);
    }
    body.appendChild(el("tr", {}, [
      el("td", {}, [entry.dataset]),
      el("td", {}, [TASK_LABELS[entry.task] || entry.task]),
      el("td", {}, [entry.metric]),
      el("td", {}, [entry.episode_config]),
      ...(hasGroups ? [el("td", {}, [getGroup(boardEntry)])] : []),
      scoreCell,
    ]));
  }
  table.appendChild(body);
  return table;
}

function renderColumnsInfo(columns) {
  const list = document.getElementById("columns-info");
  list.replaceChildren();
  for (const column of columns) {
    if (column.isScore && state.tab !== "applications") continue;
    const datasets = getDatasets(column);
    list.appendChild(el("dt", {}, [column.label + (column.ranked ? "" : " (not ranked)")]));
    list.appendChild(el("dd", {}, [`${datasets.length} datasets · metric: ${column.metrics.join(", ")} · ${datasets.join(", ")}`]));
  }
}

function fillCategories() {
  const select = document.getElementById("category");
  const categories = [...new Set(Object.values(DATA.models).map((m) => m.category).filter(Boolean))];
  select.replaceChildren(el("option", { value: "" }, ["All categories"]),
    ...categories.map((c) => el("option", { value: c }, [c])));
  select.value = categories.includes(state.category) ? state.category : "";
  state.category = select.value;
}

function showError(message) {
  document.getElementById("data-summary").textContent = "No data";
  document.getElementById("version-note").replaceChildren(el("span", { className: "error" }, [message]));
  document.getElementById("table-head").replaceChildren();
  document.getElementById("table-body").replaceChildren();
}

// ---------------------------------------------------------------- helpers

function el(tag, props = {}, children = []) {
  const node = Object.assign(document.createElement(tag), props);
  for (const child of children) node.append(child);
  return node;
}

function formatDate(iso) {
  const date = new Date(iso);
  return isNaN(date) ? "?" : date.toLocaleDateString(undefined, { year: "numeric", month: "short", day: "numeric" });
}

function readHash() {
  const params = new URLSearchParams(location.hash.slice(1));
  if (VERSIONS.includes(params.get("version"))) state.version = params.get("version");
  if (TABS.includes(params.get("tab"))) state.tab = params.get("tab");
  for (const model of (params.get("expand") || "").split(",").filter(Boolean)) state.expanded.add(model);
}

function writeHash() {
  const params = new URLSearchParams({ version: state.version, tab: state.tab });
  if (state.expanded.size) params.set("expand", [...state.expanded].join(","));
  try {
    history.replaceState(null, "", `#${params}`);
  } catch (error) {
    // Some browsers refuse to change the URL of a local file. The page works without it.
  }
}

// ---------------------------------------------------------------- events

document.querySelectorAll("#versions button").forEach((button) => {
  button.addEventListener("click", () => selectVersion(button.dataset.version));
});
document.querySelectorAll("#tabs .tab").forEach((button) => {
  button.addEventListener("click", () => {
    state.tab = button.dataset.tab;
    state.sortKey = null;
    render();
  });
});
document.getElementById("search").addEventListener("input", (event) => {
  state.filter = event.target.value.toLowerCase();
  render();
});
document.getElementById("category").addEventListener("change", (event) => {
  state.category = event.target.value;
  render();
});

readHash();
selectVersion(state.version);
