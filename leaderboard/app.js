"use strict";

// Data files are written by scripts/build_leaderboard_data.py. They are loaded
// with <script> tags, not fetch(), so that the page also works from disk.
const DATA_GLOBAL = "STEB_LEADERBOARD_DATA";
const VERSIONS = ["v1.1", "v1", "paper"];
const DEFAULT_VERSION = "v1.1";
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

// The Shared task tab has one table per track, with the columns of another tab,
// or only those of the listed boards.
const TRACKS = [
  {
    id: "general",
    title: "General-purpose track",
    tab: "operational",
    note: "Entries are ranked by the operational score.",
  },
  {
    id: "applications",
    title: "Applications track",
    tab: "applications",
    boards: ["ai_text_detection", "authorship_verification", "authorship_verification_hard", "authorship_retrieval"],
    note: "Entries are ranked on each application separately. Click an application to rank by it.",
  },
  {
    id: "linguistic",
    title: "Linguistic track",
    tab: "attributes",
    note: "Entries are ranked by the definitional score.",
  },
];

const VERSION_NOTES = {
  "v1.1": (data) => `Shared-task version: ${countDatasets(data)} datasets, boards frozen ${data.frozen_date || "(unknown)"}. ` +
    "Clustering is scored by the mean V-measure over 50 k-means seeds. Everything else is as in v1.",
  v1: (data) => `Earlier version, kept as a frozen reference: ${countDatasets(data)} datasets, boards frozen ${data.frozen_date || "(unknown)"}. ` +
    "Clustering is scored with one k-means seed. " +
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
  sorts: {}, // table id (a tab or a track) -> { key, dir }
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
  return [{ ...scoreColumn(board, spec.scoreLabel), isMain: true }, ...columns];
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
    isMain: false, // the score that the whole table is about
  };
}

function defaultSortKey(tab) {
  return tab === "applications" ? `${DEFAULT_APPLICATION}:score` : `${MAIN_BOARDS[tab].board}:score`;
}

// A table's sort order, set to its default if it has none or its column is gone.
function getSort(tableId, tab, columns) {
  const sort = state.sorts[tableId];
  if (!sort || !columns.some((c) => c.key === sort.key)) state.sorts[tableId] = { key: defaultSortKey(tab), dir: -1 };
  return state.sorts[tableId];
}

// The column whose score gives the rank: the main score, or in Applications
// the sorted application. Unranked columns cannot be sorted by.
function getRankColumn(columns, sort) {
  return columns.find((c) => c.isMain) || columns.find((c) => c.key === sort.key);
}

// Ranks some models among each other. Tied scores share a rank, as in rank_scores
// of scripts/build_leaderboard_data.py.
function rankModels(models, column) {
  const scores = models.map((m) => getValue(column, m)).filter((v) => v !== null);
  return Object.fromEntries(models.map((model) => {
    const value = getValue(column, model);
    return [model, value === null ? null : 1 + scores.filter((s) => s > value).length];
  }));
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
  if (isShared) {
    renderShared();
    return;
  }

  const columns = getColumns(state.tab);
  const sort = getSort(state.tab, state.tab, columns);
  const allModels = Object.keys(DATA.models);
  const models = allModels.filter((model) =>
    model.toLowerCase().includes(state.filter) && (!state.category || DATA.models[model].category === state.category));

  document.getElementById("tab-note").textContent = TAB_NOTES[state.tab];
  renderHead(document.getElementById("table-head"), columns, sort, false);
  renderBody(document.getElementById("table-body"), columns, sort, models, allModels, false);
  renderColumnsInfo(columns);
}

// One table per track. Entries are ranked among each other, without the baselines.
function renderShared() {
  const entries = Object.keys(DATA.models).filter((model) => DATA.models[model].tracks);
  document.getElementById("shared-empty").hidden = entries.length > 0;
  const container = document.getElementById("shared-tracks");
  container.replaceChildren();

  for (const track of TRACKS) {
    const models = entries.filter((model) => DATA.models[model].tracks.includes(track.id));
    container.appendChild(el("h2", {}, [track.title]));
    if (!models.length) {
      container.appendChild(el("p", { className: "note" }, [`${track.note} No entries yet.`]));
      continue;
    }
    const columns = getColumns(track.tab).filter((c) => !track.boards || track.boards.includes(c.board.id));
    const sort = getSort(track.id, track.tab, columns);
    const head = el("tr");
    const body = el("tbody");
    renderHead(head, columns, sort, true);
    renderBody(body, columns, sort, models, models, true);
    container.append(
      el("p", { className: "note" }, [`${track.note} Ranks are among the entries of this track.`]),
      el("div", { className: "table-scroll" }, [el("table", {}, [el("thead", {}, [head]), body])]),
    );
  }
}

function renderHead(head, columns, sort, showTeam) {
  const rankBoard = getRankColumn(columns, sort).board;
  head.replaceChildren(
    el("th", { className: "left static", title: `Rank on ${rankBoard.title}` }, ["Rank"]),
    el("th", { className: "left static" }, ["Model"]),
    ...(showTeam ? [el("th", { className: "left static" }, ["Team"])] : []),
  );
  for (const column of columns) {
    const datasets = getDatasets(column);
    const th = el("th", {
      className: column.isMain ? "score-col" : "",
      title: `${datasets.length} datasets · metric: ${column.metrics.join(", ")}` + (column.ranked ? "" : " · not ranked"),
    }, [column.label + (column.ranked ? "" : " (not ranked)")]);
    th.appendChild(el("span", { className: "count" }, [`${datasets.length} datasets`]));
    if (!column.ranked) {
      th.classList.add("unranked");
    } else {
      if (column.key === sort.key) {
        th.classList.add("sorted");
        th.appendChild(el("span", { className: "arrow" }, [sort.dir === -1 ? "▼" : "▲"]));
      }
      th.addEventListener("click", () => {
        sort.dir = sort.key === column.key ? -sort.dir : -1;
        sort.key = column.key;
        render();
      });
    }
    head.appendChild(th);
  }
}

// Ranks, best and second best are taken over rankedModels, so filtering does not move them.
function renderBody(body, columns, sort, models, rankedModels, showTeam) {
  const sortColumn = columns.find((c) => c.key === sort.key);
  const sorted = [...models].sort((a, b) =>
    compareValues(getValue(sortColumn, a), getValue(sortColumn, b), sort.dir) || a.localeCompare(b));
  const highlights = Object.fromEntries(columns.map((c) => [c.key, getBestSecond(c, rankedModels)]));
  const ranks = rankModels(rankedModels, getRankColumn(columns, sort));

  body.replaceChildren();
  for (const model of sorted) {
    const expanded = state.expanded.has(model);
    const row = el("tr", { className: "model-row" });
    row.appendChild(el("td", { className: "left rank" }, [ranks[model] === null ? "—" : String(ranks[model])]));
    row.appendChild(renderModelCell(model, expanded, !showTeam));
    if (showTeam) row.appendChild(el("td", { className: "left" }, [DATA.models[model].team]));
    for (const column of columns) row.appendChild(renderValueCell(column, model, highlights[column.key]));
    body.appendChild(row);
    if (expanded) body.appendChild(renderDetail(model, columns, row.children.length));
  }
}

function compareValues(a, b, dir) {
  if (a === null && b === null) return 0;
  if (a === null) return 1;
  if (b === null) return -1;
  return (a - b) * dir;
}

function getBestSecond(column, models) {
  if (!column.ranked) return {};
  const values = [...new Set(models.map((m) => getValue(column, m)).filter((v) => v !== null))]
    .sort((a, b) => b - a);
  return { best: values[0], second: values[1] };
}

function renderModelCell(model, expanded, showCategory) {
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
  if (showCategory && info.category) cell.appendChild(el("span", { className: "category" }, [info.category]));
  return cell;
}

function renderValueCell(column, model, highlight) {
  const value = getValue(column, model);
  if (value === null) {
    const result = DATA.resultsByBoard[column.board.id][model];
    const lacking = result ? countLacking(column, result) : column.entries.length;
    return el("td", { className: "null", title: `${lacking} of ${column.entries.length} entries missing` }, ["—"]);
  }
  const cell = el("td", { className: column.isMain ? "score-col" : "" }, [value.toFixed(2)]);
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
    if (column.isMain) continue;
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
    if (column.isMain) continue;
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
    state.sorts = {};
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
