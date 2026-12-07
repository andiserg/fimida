import { invoke } from "@tauri-apps/api/core";
import { listen } from "@tauri-apps/api/event";
import { getCurrentWebviewWindow } from "@tauri-apps/api/webviewWindow";
import { open as openDialog, message } from "@tauri-apps/plugin-dialog";
import { lang, setLang, t, translateDom } from "./i18n.js";

// window.alert() is a no-op in the macOS webview, so errors go through the native dialog.
function showError(e) {
  message(String(e), { title: t("error.title"), kind: "error" }).catch(() => console.error(e));
}

// The backend groups at the slider's minimum; the results screen then splits those
// components at any higher threshold locally, so moving the slider needs no re-scan.
const SCAN_FLOOR = 0.6;
const DEFAULT_PCT = 67.5;
const HOVER_DELAY_MS = 300;
const COLLAPSE_LIMIT = 6; // a larger group shows its first photos and "Show all N"
const LEGEND_KEY = "fimida.legendHidden";

let selectedPaths = [];
let searchResults = null; // { groups: components at SCAN_FLOOR, total_images }
let groups = []; // components split at thresholdPct, reference photo first
let selectedFiles = new Set();
let thresholdPct = DEFAULT_PCT;
const expandedGroups = new Set(); // reference paths of groups shown in full

const $ = (id) => document.getElementById(id);
const dropZone = $("drop-zone");
const btnBrowse = $("btn-browse");
const btnSearch = $("btn-search");
const btnClear = $("btn-clear");
const btnBack = $("btn-back");
const selectedPathsDiv = $("selected-paths");
const pathsList = $("paths-list");
const confirmSection = $("confirm-section");
const imageCountText = $("image-count-text");
const inputSection = $("input-section");
const progressSection = $("progress-section");
const resultsSection = $("results-section");
const progressFill = $("progress-fill");
const progressText = $("progress-text");
const progressPct = $("progress-pct");
const resultsTitle = $("results-title");
const groupsContainer = $("groups-container");
const btnThresholdTrigger = $("btn-threshold-trigger");
const thresholdPopover = $("threshold-popover");
const btnAutoSelect = $("btn-auto-select");
const btnAutoSelectLabel = $("btn-auto-select-label");
const btnClearKbd = $("btn-clear-kbd");
const btnLegend = $("btn-legend");
const legend = $("results-legend");
const actionBar = $("action-bar");
const modal = $("image-modal");

// ── Language ──

document.querySelectorAll(".threshold-slot").forEach((slot) => {
  slot.appendChild($("threshold-template").content.cloneNode(true));
});

function applyLanguage(next) {
  setLang(next);
  translateDom();
  document.querySelectorAll(".lang-btn").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.lang === lang);
    btn.setAttribute("aria-pressed", String(btn.dataset.lang === lang));
  });
  updateThresholdLabels();
  if (selectedPaths.length) {
    renderPaths();
    countImages();
  }
  if (searchResults) {
    updateResultsTitle();
    renderGroups();
  }
}

document.querySelectorAll(".lang-btn").forEach((btn) => {
  btn.addEventListener("click", () => applyLanguage(btn.dataset.lang));
});

// ── Threshold: the same control on the scan screen and in the results popover ──

let renderTimer = null;

document.querySelectorAll(".threshold-input").forEach((input) => {
  input.addEventListener("input", () => setThreshold(parseFloat(input.value)));
});
document.querySelectorAll(".preset-btn").forEach((btn) => {
  btn.addEventListener("click", () => setThreshold(parseFloat(btn.dataset.value)));
});

function updateThresholdLabels() {
  document.querySelectorAll(".threshold-value").forEach((el) => (el.textContent = `${thresholdPct}%`));
  $("threshold-trigger-label").textContent = t("threshold.trigger", { pct: thresholdPct });
}

function setThreshold(pct) {
  thresholdPct = pct;
  document.querySelectorAll(".threshold-input").forEach((input) => {
    if (parseFloat(input.value) !== pct) input.value = pct;
  });
  document.querySelectorAll(".preset-btn").forEach((btn) => {
    btn.classList.toggle("active", parseFloat(btn.dataset.value) === pct);
  });
  updateThresholdLabels();
  if (!searchResults) return;
  // Counts follow the slider at once; the thumbnails re-render once it settles.
  regroup();
  updateResultsTitle();
  clearTimeout(renderTimer);
  renderTimer = setTimeout(renderGroups, 120);
}

function setPopoverOpen(open) {
  thresholdPopover.hidden = !open;
  btnThresholdTrigger.setAttribute("aria-expanded", String(open));
}

btnThresholdTrigger.addEventListener("click", (e) => {
  e.stopPropagation();
  setPopoverOpen(thresholdPopover.hidden);
});
document.addEventListener("click", (e) => {
  if (!thresholdPopover.hidden && !$("threshold-popover-wrap").contains(e.target)) setPopoverOpen(false);
});

// ── Legend: shown until dismissed, reopened from "?" ──

function setLegendOpen(open) {
  legend.hidden = !open;
  btnLegend.setAttribute("aria-expanded", String(open));
  localStorage.setItem(LEGEND_KEY, open ? "" : "1");
}
btnLegend.addEventListener("click", () => setLegendOpen(legend.hidden));
$("btn-legend-close").addEventListener("click", () => setLegendOpen(false));
setLegendOpen(!localStorage.getItem(LEGEND_KEY));

// ── Folder selection ──

btnBrowse.addEventListener("click", async (e) => {
  e.stopPropagation();
  try {
    const result = await openDialog({ directory: true, multiple: true });
    if (result) addPaths(Array.isArray(result) ? result : [result]);
  } catch (err) {
    showError(err);
  }
});

dropZone.addEventListener("click", (e) => {
  if (!e.target.closest("button")) btnBrowse.click();
});
dropZone.addEventListener("keydown", (e) => {
  if (e.target === dropZone && (e.key === "Enter" || e.key === " ")) {
    e.preventDefault();
    btnBrowse.click();
  }
});

async function setupDragDrop() {
  try {
    await getCurrentWebviewWindow().onDragDropEvent((event) => {
      if (event.payload.type === "over") {
        dropZone.classList.add("drag-over");
      } else if (event.payload.type === "drop") {
        dropZone.classList.remove("drag-over");
        addPaths(event.payload.paths);
      } else {
        dropZone.classList.remove("drag-over");
      }
    });
  } catch (err) {
    console.error("Drag-drop setup error:", err);
  }
}
setupDragDrop();

function addPaths(paths) {
  for (const p of paths) {
    if (!selectedPaths.includes(p)) selectedPaths.push(p);
  }
  renderPaths();
  countImages();
}

const FOLDER_ICON =
  '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M22 19a2 2 0 0 1-2 2H4a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h5l2 3h9a2 2 0 0 1 2 2z"></path></svg>';

function renderPaths() {
  const empty = selectedPaths.length === 0;
  selectedPathsDiv.hidden = empty;
  if (empty) confirmSection.hidden = true;
  pathsList.innerHTML = "";

  for (const p of selectedPaths) {
    const li = document.createElement("li");
    const icon = document.createElement("span");
    icon.className = "path-folder-icon";
    icon.setAttribute("aria-hidden", "true");
    icon.innerHTML = FOLDER_ICON;
    const text = document.createElement("span");
    text.className = "path-text";
    text.title = p;
    text.textContent = p;
    const removeBtn = document.createElement("button");
    removeBtn.type = "button";
    removeBtn.className = "remove-path";
    removeBtn.textContent = "×";
    removeBtn.setAttribute("aria-label", t("paths.remove", { path: p }));
    removeBtn.onclick = () => {
      selectedPaths = selectedPaths.filter((x) => x !== p);
      renderPaths();
      if (selectedPaths.length > 0) countImages();
    };
    li.append(icon, text, removeBtn);
    pathsList.appendChild(li);
  }
}

async function countImages() {
  try {
    const count = await invoke("count_images", { paths: selectedPaths });
    imageCountText.textContent = t("count.found", { n: count }) + (count < 2 ? t("count.needTwo") : "");
    confirmSection.hidden = false;
    btnSearch.disabled = count < 2;
  } catch (e) {
    imageCountText.textContent = t("count.error");
    btnSearch.disabled = true;
  }
}

btnClear.addEventListener("click", () => {
  selectedPaths = [];
  renderPaths();
});

// ── Screens ──

function showScreen(screen) {
  document.body.classList.toggle("is-results", screen === "results");
  inputSection.hidden = screen !== "input";
  progressSection.hidden = screen !== "progress";
  resultsSection.hidden = screen !== "results";
  if (screen !== "results") {
    setPopoverOpen(false);
    hideActionBar();
  }
}

btnSearch.addEventListener("click", async () => {
  setProgress(0, 0);
  showScreen("progress");
  try {
    searchResults = await invoke("find_duplicates", { paths: selectedPaths, threshold: SCAN_FLOOR });
    searchResults.groups.forEach(indexSimilarities);
    selectedFiles.clear();
    expandedGroups.clear();
    regroup();
    showResults();
  } catch (e) {
    searchResults = null;
    showError(e);
    showScreen("input");
  }
});

function setProgress(current, total) {
  const pct = total > 0 ? Math.round((current / total) * 100) : 0;
  progressFill.style.width = pct + "%";
  progressPct.textContent = total > 0 ? `${pct}%` : "";
  progressFill.parentElement.setAttribute("aria-valuenow", String(pct));
}

listen("progress", (event) => {
  const { stage, current, total, message } = event.payload;
  const key = `progress.${stage}`;
  const text = t(key, { current, total });
  progressText.textContent = text === key ? message : text;
  setProgress(current, total);
});

btnBack.addEventListener("click", () => {
  searchResults = null;
  selectedFiles.clear();
  showScreen("input");
});

// ── Results ──

function showResults() {
  showScreen("results");
  updateResultsTitle();
  renderGroups();
}

// group.similarities is a matrix in the backend's image order; key it by path so
// it survives images leaving the group after Trash/Move.
function indexSimilarities(group) {
  group.sim = new Map();
  group.images.forEach((a, i) => {
    group.images.forEach((b, j) => group.sim.set(`${a.path}\n${b.path}`, group.similarities[i][j]));
  });
  // Merges name images by index; switch to paths for the same reason.
  group.merges = group.merges.map((m) => ({ a: group.images[m.a].path, b: group.images[m.b].path, score: m.score }));
}

const pairScore = (group, a, b) => group.sim.get(`${a.path}\n${b.path}`);

// Highest resolution first, then the larger file: that photo is the group's reference.
const byQuality = (a, b) => b.width * b.height - a.width * a.height || b.size_bytes - a.size_bytes;

// Split each SCAN_FLOOR component into the groups at the current threshold: apply the
// backend's average-linkage merges whose score reaches it. Average linkage joins two
// clusters only when their photos are similar on average, so one strong link no longer
// chains unrelated series together.
function regroup() {
  const threshold = thresholdPct / 100;
  groups = [];
  for (const comp of searchResults.groups) {
    // Merges may name photos already moved to Trash: they stay in the union-find so the
    // remaining photos keep the grouping of the scan, only the display drops them.
    const parent = new Map();
    const find = (p) => {
      if (!parent.has(p)) parent.set(p, p);
      if (parent.get(p) !== p) parent.set(p, find(parent.get(p)));
      return parent.get(p);
    };
    for (const m of comp.merges) {
      if (m.score >= threshold) parent.set(find(m.a), find(m.b));
    }
    const byRoot = new Map();
    comp.images.forEach((img) => {
      const root = find(img.path);
      if (!byRoot.has(root)) byRoot.set(root, []);
      byRoot.get(root).push(img);
    });
    for (const members of byRoot.values()) {
      if (members.length >= 2) groups.push({ images: members.sort(byQuality), sim: comp.sim });
    }
  }
  groups.sort((a, b) => b.images.length - a.images.length);

  // Trash/Move act on selectedFiles, so a photo the threshold hid must not stay selected.
  const visible = new Set(groups.flatMap((g) => g.images.map((img) => img.path)));
  for (const path of [...selectedFiles]) {
    if (!visible.has(path)) selectedFiles.delete(path);
  }
}

function updateResultsTitle() {
  const duplicates = groups.reduce((sum, g) => sum + g.images.length - 1, 0);
  const images = t("n.images", { n: searchResults.total_images });
  resultsTitle.textContent = groups.length
    ? t("results.title", {
        duplicates: t("n.duplicates", { n: duplicates }),
        groups: t("n.groups", { n: groups.length }),
        images,
      })
    : t("results.titleNone", { images, pct: thresholdPct });
}

function renderGroups() {
  clearTimeout(renderTimer);
  groupsContainer.innerHTML = "";
  if (groups.length === 0) {
    const empty = document.createElement("div");
    empty.className = "no-results-card";
    empty.innerHTML = '<div class="no-results-icon" aria-hidden="true">∅</div><p class="no-results"></p>';
    empty.querySelector(".no-results").textContent = t("results.none");
    const reset = document.createElement("button");
    reset.type = "button";
    reset.className = "btn btn-secondary";
    reset.textContent = t("empty.reset");
    reset.addEventListener("click", () => setThreshold(DEFAULT_PCT));
    empty.appendChild(reset);
    groupsContainer.appendChild(empty);
  }
  groups.forEach((group, gi) => groupsContainer.appendChild(renderGroup(group, gi)));
  updateSelectionUi();
}

// Selection changed: bulk button, action bar.
function updateSelectionUi() {
  btnAutoSelect.disabled = groups.length === 0;
  const hasSelection = selectedFiles.size > 0;
  btnAutoSelect.classList.toggle("is-active", hasSelection);
  btnAutoSelectLabel.textContent = t(hasSelection ? "results.clearSelection" : "results.autoSelect");
  btnClearKbd.hidden = !hasSelection;
  updateActionBar();
}

function clearSelection() {
  selectedFiles.clear();
  renderGroups();
}

// Selects every photo except each group's reference; once anything is selected it clears.
btnAutoSelect.addEventListener("click", () => {
  if (selectedFiles.size > 0) {
    clearSelection();
    return;
  }
  groups.forEach((group) => {
    group.images.forEach((img, i) => {
      if (i > 0) selectedFiles.add(img.path);
    });
  });
  renderGroups();
});

function renderGroup(group, gi) {
  const reference = group.images[0];
  const isLarge = group.images.length > COLLAPSE_LIMIT;
  const isExpanded = expandedGroups.has(reference.path);
  const shown = isLarge && !isExpanded ? group.images.slice(0, COLLAPSE_LIMIT) : group.images;

  const card = document.createElement("div");
  card.className = "group-card";

  const header = document.createElement("div");
  header.className = "group-header";
  const title = document.createElement("span");
  title.className = "group-title";
  title.textContent = t("group.title", { index: gi + 1, images: t("n.images", { n: group.images.length }) });

  const headerRight = document.createElement("div");
  headerRight.className = "group-header-right";
  const warning = document.createElement("span");
  warning.className = "group-warning";
  warning.textContent = t("group.everyCopy");
  const keepLabel = document.createElement("label");
  keepLabel.className = "select-all-label";
  const keepCb = document.createElement("input");
  keepCb.type = "checkbox";
  keepCb.className = "select-all-checkbox";
  keepLabel.append(keepCb, document.createTextNode(t("group.keepReference")));
  headerRight.append(warning, keepLabel);
  header.append(title, headerRight);
  card.appendChild(header);

  const imagesDiv = document.createElement("div");
  imagesDiv.className = "group-images";
  const imgCards = [];
  const badges = [];

  function syncGroupState() {
    const sel = group.images.map((img) => selectedFiles.has(img.path));
    const duplicatesOnly = !sel[0] && sel.slice(1).every(Boolean);
    keepCb.checked = duplicatesOnly;
    keepCb.indeterminate = !duplicatesOnly && sel.some(Boolean);
    const everyCopy = sel.every(Boolean);
    warning.hidden = !everyCopy;
    card.classList.toggle("all-selected", everyCopy);
    imgCards.forEach((el, i) => {
      el.classList.toggle("selected", sel[i]);
      el.setAttribute("aria-checked", String(sel[i]));
    });
  }

  keepCb.addEventListener("change", () => {
    group.images.forEach((img) => {
      if (keepCb.checked && img !== reference) selectedFiles.add(img.path);
      else selectedFiles.delete(img.path);
    });
    syncGroupState();
    updateSelectionUi();
  });

  let hoverTimer = null;
  const showReference = () => showSimilarityTo(group, reference, badges, false);
  const compareWith = (img) => showSimilarityTo(group, img, badges, img !== reference);

  shown.forEach((img) => {
    const imgCard = document.createElement("div");
    imgCard.className = "image-card";
    if (img === reference) imgCard.classList.add("is-reference");
    imgCard.tabIndex = 0;
    imgCard.setAttribute("role", "checkbox");
    imgCard.setAttribute("aria-label", img.filename);
    imgCard.innerHTML = `
      <div class="thumb-frame">
        <div class="sim-badge"></div>
        <div class="check-overlay" aria-hidden="true"></div>
        <img src="data:image/jpeg;base64,${img.thumbnail}" alt="" />
      </div>
      <div class="image-info">
        <span class="filename"></span>
        <span class="meta">${img.width}×${img.height} · ${formatSize(img.size_bytes)}</span>
      </div>
    `;
    const name = imgCard.querySelector(".filename");
    name.textContent = img.filename;
    name.title = img.path;
    badges.push({ img, el: imgCard.querySelector(".sim-badge"), card: imgCard });
    imgCards.push(imgCard);

    const toggle = () => {
      if (selectedFiles.has(img.path)) selectedFiles.delete(img.path);
      else selectedFiles.add(img.path);
      syncGroupState();
      updateSelectionUi();
    };

    imgCard.addEventListener("click", toggle);
    imgCard.addEventListener("dblclick", (e) => {
      e.preventDefault();
      openImageModal(img);
    });
    imgCard.addEventListener("keydown", (e) => {
      if (e.key === " ") {
        e.preventDefault();
        toggle();
      } else if (e.key === "Enter") {
        e.preventDefault();
        openImageModal(img);
      }
    });
    // A short delay, so sweeping the pointer across the group does not flicker the badges.
    imgCard.addEventListener("mouseenter", () => {
      clearTimeout(hoverTimer);
      hoverTimer = setTimeout(() => compareWith(img), HOVER_DELAY_MS);
    });
    imgCard.addEventListener("mouseleave", () => clearTimeout(hoverTimer));
    imgCard.addEventListener("focus", () => compareWith(img));

    imagesDiv.appendChild(imgCard);
  });

  imagesDiv.addEventListener("mouseleave", () => {
    clearTimeout(hoverTimer);
    if (!imagesDiv.contains(document.activeElement)) showReference();
  });
  imagesDiv.addEventListener("focusout", (e) => {
    if (!imagesDiv.contains(e.relatedTarget)) showReference();
  });

  showReference();
  syncGroupState();
  card.appendChild(imagesDiv);

  if (isLarge) {
    const bar = document.createElement("div");
    bar.className = "group-expand-bar";
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "group-expand-btn";
    btn.textContent = isExpanded ? t("group.showFewer") : t("group.showAll", { n: group.images.length });
    btn.addEventListener("click", () => {
      if (isExpanded) expandedGroups.delete(reference.path);
      else expandedGroups.add(reference.path);
      card.replaceWith(renderGroup(group, gi));
    });
    const note = document.createElement("span");
    note.className = "group-expand-note";
    note.textContent = isExpanded
      ? t("n.images", { n: group.images.length })
      : t("group.collapsedHint", { shown: shown.length, total: group.images.length });
    bar.append(btn, note);
    card.appendChild(bar);
  }

  return card;
}

// Badges show how similar each photo is to `base`; `hovered` marks a temporary base.
function showSimilarityTo(group, base, badges, hovered) {
  const threshold = thresholdPct / 100;
  badges.forEach(({ img, el, card }) => {
    el.classList.remove("ref", "hovered", "weak");
    el.removeAttribute("title");
    card.classList.toggle("comparing", hovered && img === base);
    if (img === base) {
      el.textContent = hovered ? "◉" : "★";
      el.classList.add(hovered ? "hovered" : "ref");
      el.title = t(hovered ? "badge.comparing" : "badge.reference");
      return;
    }
    const score = pairScore(group, base, img);
    const pct = Math.round(score * 100);
    if (score < threshold) {
      el.textContent = `~${pct}%`;
      el.classList.add("weak");
      el.title = t("badge.weak");
    } else {
      el.textContent = `${pct}%`;
    }
  });
}

// ── Action bar (fixed at the bottom) ──

let pendingAction = null;

function updateActionBar() {
  if (selectedFiles.size === 0 || resultsSection.hidden) {
    hideActionBar();
    return;
  }
  actionBar.hidden = false;
  $("action-bar-count").textContent = t("action.selected", { files: t("n.files", { n: selectedFiles.size }) });
  hideActionConfirm();
}

function hideActionBar() {
  actionBar.hidden = true;
  hideActionConfirm();
}

function showActionConfirm(loseWarning, text, confirmLabel, action) {
  $("ab-buttons").hidden = true;
  $("ab-confirm").hidden = false;
  $("ab-lose-warning").hidden = !loseWarning;
  $("ab-lose-warning").textContent = loseWarning;
  $("ab-confirm-text").textContent = text;
  $("ab-confirm-yes").textContent = confirmLabel;
  pendingAction = action;
}

function hideActionConfirm() {
  $("ab-buttons").hidden = false;
  $("ab-confirm").hidden = true;
  pendingAction = null;
}

$("ab-delete").addEventListener("click", () => {
  const files = t("n.files", { n: selectedFiles.size });
  const losing = groups.filter((g) => g.images.every((img) => selectedFiles.has(img.path))).length;
  showActionConfirm(
    losing ? t("action.loseEveryCopy", { n: losing }) : "",
    t("action.confirmTrash", { files }),
    t("action.confirmTrashButton", { files }),
    doDelete,
  );
});
$("ab-move").addEventListener("click", () => doMove());
$("ab-confirm-no").addEventListener("click", hideActionConfirm);
$("ab-confirm-yes").addEventListener("click", async () => {
  // hideActionConfirm() clears pendingAction, so take the action first.
  const action = pendingAction;
  hideActionConfirm();
  if (action) await action();
});

// ── File operations ──

let fileOpBusy = false;

// Blocks repeated Trash/Move clicks and Back while a file operation is running.
function setFileOpBusy(busy) {
  fileOpBusy = busy;
  actionBar.querySelectorAll("button").forEach((b) => (b.disabled = busy));
  btnBack.disabled = busy;
}

function removeFilesFromResults(removedPaths) {
  if (!searchResults) return;
  const removedSet = new Set(removedPaths);
  removedSet.forEach((p) => selectedFiles.delete(p));
  searchResults.groups.forEach((group) => {
    group.images = group.images.filter((img) => !removedSet.has(img.path));
  });
  searchResults.groups = searchResults.groups.filter((g) => g.images.length >= 2);
  regroup();
  showResults();
}

// The backend keeps going past a failing file and returns { done, errors },
// so only the files that are really gone leave the results.
async function runFileOp(command, args) {
  if (fileOpBusy) return;
  setFileOpBusy(true);
  try {
    const res = await invoke(command, { paths: Array.from(selectedFiles), ...args });
    if (res.done.length) removeFilesFromResults(res.done);
    if (res.errors.length) {
      const more = res.errors.length > 5 ? `\n${t("action.moreErrors", { n: res.errors.length - 5 })}` : "";
      showError(res.errors.slice(0, 5).join("\n") + more);
    }
  } catch (e) {
    showError(e);
  } finally {
    setFileOpBusy(false);
  }
}

async function doDelete() {
  await runFileOp("delete_files", {});
}

async function doMove() {
  if (fileOpBusy) return;
  let dest;
  try {
    dest = await openDialog({ directory: true, multiple: false });
  } catch (e) {
    showError(e);
    return;
  }
  if (!dest) return;
  await runFileOp("move_files", { destination: dest });
}

// ── Image modal ──

function closeModal() {
  modal.hidden = true;
}

modal.addEventListener("click", (e) => {
  if (e.target === modal || e.target.closest(".modal-close")) closeModal();
});

function openImageModal(img) {
  const modalImg = $("modal-image");
  const spinner = $("modal-spinner");
  modalImg.hidden = true;
  spinner.hidden = false;
  spinner.textContent = t("modal.loading");
  const info = $("modal-info");
  info.innerHTML = `<strong></strong> — ${img.width}×${img.height} · ${formatSize(img.size_bytes)}<span class="modal-path"></span>`;
  info.querySelector("strong").textContent = img.filename;
  info.querySelector(".modal-path").textContent = img.path;
  modal.hidden = false;

  const show = (base64) => {
    modalImg.src = `data:image/jpeg;base64,${base64}`;
    modalImg.hidden = false;
    spinner.hidden = true;
  };
  invoke("read_full_image", { path: img.path }).then(show).catch(() => show(img.thumbnail));
}

function formatSize(bytes) {
  if (bytes < 1024) return bytes + " B";
  if (bytes < 1024 * 1024) return (bytes / 1024).toFixed(1) + " KB";
  return (bytes / (1024 * 1024)).toFixed(1) + " MB";
}

// Esc closes the innermost open thing: preview, popover, confirm step, then the selection.
document.addEventListener("keydown", (e) => {
  if (e.key !== "Escape") return;
  if (!modal.hidden) closeModal();
  else if (!thresholdPopover.hidden) setPopoverOpen(false);
  else if (!$("ab-confirm").hidden) hideActionConfirm();
  else if (searchResults && !resultsSection.hidden && selectedFiles.size > 0) clearSelection();
});

applyLanguage(lang);
