// UI strings in Ukrainian and English. A value is a string with {name} placeholders,
// or, for counted nouns, an object of Intl.PluralRules forms keyed by category.

const STRINGS = {
  en: {
    "app.subtitle": "Image Duplicate Finder",
    "drop.hint": "Drag folders here or",
    "drop.browse": "Browse Folders",
    "paths.selected": "Selected:",
    "paths.clear": "Clear all",
    "paths.remove": "Remove folder {path}",
    "count.found": { one: "{n} image found", other: "{n} images found" },
    "count.needTwo": " (need at least 2)",
    "count.error": "Error scanning folders",
    "search.start": "Find Duplicates",
    "progress.init": "Loading model…",
    "progress.scan": "Scanning folders…",
    "progress.embedding": "Extracting features: {current}/{total}",
    "progress.comparing": "Comparing images…",
    "progress.thumbnails": "Generating previews: {current}/{total}",
    "results.back": "← Back",
    "results.autoSelect": "Auto-select duplicates (keep ★)",
    "results.title": "{duplicates} in {groups} — {images} scanned",
    "results.titleNone": "{images} scanned — no duplicates at {pct}%",
    "results.none": "No duplicate images at this similarity. Try a lower threshold.",
    "n.duplicates": { one: "{n} duplicate", other: "{n} duplicates" },
    "n.groups": { one: "{n} group", other: "{n} groups" },
    "n.images": { one: "{n} image", other: "{n} images" },
    "n.files": { one: "{n} file", other: "{n} files" },
    "group.title": "Group {index} — {images}",
    "group.everyCopy": "⚠ Every copy is selected",
    "group.keepReference": "Select duplicates (keep ★)",
    "badge.reference": "Reference photo (highest resolution)",
    "badge.comparing": "Comparing with this photo",
    "badge.weak": "Below the threshold: in this group through another, more similar photo",
    "threshold.label": "Minimum similarity:",
    "threshold.more": "60% · more results",
    "threshold.fewer": "90% · near-identical only",
    "threshold.loose": "Loose",
    "threshold.balanced": "Balanced (default)",
    "threshold.strict": "Strict",
    "threshold.scale": "Different photos usually score about 20%, duplicates about 86%.",
    "action.selected": "{files} selected",
    "action.trash": "Move to Trash",
    "action.move": "Move to Folder",
    "action.keep": "Keep files",
    "action.confirmTrash": "Move {files} to Trash? To restore them, drag them out of the Trash — “Put Back” is not available.",
    "action.confirmTrashButton": "Move {files} to Trash",
    "action.loseEveryCopy": { one: "⚠ {n} group will lose every copy. ", other: "⚠ {n} groups will lose every copy. " },
    "action.moreErrors": "…and {n} more",
    "modal.loading": "Loading…",
    "drop.aria": "Browse or drop folders",
    "results.clearSelection": "Clear selection",
    "threshold.trigger": "Similarity ≥ {pct}%",
    "group.showAll": "Show all {n}",
    "group.showFewer": "Show fewer",
    "group.collapsedHint": "Showing {shown} of {total}",
    "legend.ref": "reference photo (highest resolution)",
    "legend.sim": "similarity to it",
    "legend.weak": "below threshold, via another photo",
    "legend.compare": "hover or focus to compare with it",
    "legend.keys": "move · select · preview",
    "legend.toggle": "Legend",
    "legend.close": "Hide legend",
    "empty.reset": "Reset to Balanced (67.5%)",
    "modal.close": "Close",
    "error.title": "Error",
  },
  uk: {
    "app.subtitle": "Пошук дублікатів зображень",
    "drop.hint": "Перетягніть папки сюди або",
    "drop.browse": "Вибрати папки",
    "paths.selected": "Вибрано:",
    "paths.clear": "Очистити все",
    "paths.remove": "Прибрати папку {path}",
    "count.found": {
      one: "Знайдено {n} зображення",
      few: "Знайдено {n} зображення",
      many: "Знайдено {n} зображень",
      other: "Знайдено {n} зображення",
    },
    "count.needTwo": " (потрібно щонайменше 2)",
    "count.error": "Помилка сканування папок",
    "search.start": "Знайти дублікати",
    "progress.init": "Завантаження моделі…",
    "progress.scan": "Сканування папок…",
    "progress.embedding": "Обчислення ознак: {current}/{total}",
    "progress.comparing": "Порівняння зображень…",
    "progress.thumbnails": "Створення прев'ю: {current}/{total}",
    "results.back": "← Назад",
    "results.autoSelect": "Виділити дублікати (залишити ★)",
    "results.title": "{duplicates} у {groups} — проскановано {images}",
    "results.titleNone": "Проскановано {images} — дублікатів зі схожістю від {pct}% немає",
    "results.none": "Дублікатів з такою схожістю немає. Спробуйте нижчий поріг.",
    "n.duplicates": { one: "{n} дублікат", few: "{n} дублікати", many: "{n} дублікатів", other: "{n} дубліката" },
    "n.groups": { one: "{n} групі", few: "{n} групах", many: "{n} групах", other: "{n} групах" },
    "n.images": { one: "{n} зображення", few: "{n} зображення", many: "{n} зображень", other: "{n} зображення" },
    "n.files": { one: "{n} файл", few: "{n} файли", many: "{n} файлів", other: "{n} файлу" },
    "group.title": "Група {index} — {images}",
    "group.everyCopy": "⚠ Виділено всі копії",
    "group.keepReference": "Виділити дублікати (залишити ★)",
    "badge.reference": "Еталон (найбільша роздільність)",
    "badge.comparing": "Порівняння з цим фото",
    "badge.weak": "Нижче порогу: у групі через інше, схожіше фото",
    "threshold.label": "Мінімальна схожість:",
    "threshold.more": "60% · більше знахідок",
    "threshold.fewer": "90% · лише майже ідентичні",
    "threshold.loose": "М'який",
    "threshold.balanced": "Збалансований (типово)",
    "threshold.strict": "Суворий",
    "threshold.scale": "Різні фото зазвичай мають ~20% схожості, дублікати — ~86%.",
    "action.selected": "Вибрано: {files}",
    "action.trash": "У кошик",
    "action.move": "Перемістити в папку",
    "action.keep": "Залишити",
    "action.confirmTrash": "Перемістити {files} у кошик? Щоб відновити, перетягніть їх з кошика — «Повернути» недоступне.",
    "action.confirmTrashButton": "У кошик: {files}",
    "action.loseEveryCopy": {
      one: "⚠ {n} група втратить усі копії. ",
      few: "⚠ {n} групи втратять усі копії. ",
      many: "⚠ {n} груп втратять усі копії. ",
      other: "⚠ {n} групи втратять усі копії. ",
    },
    "action.moreErrors": "…і ще {n}",
    "modal.loading": "Завантаження…",
    "drop.aria": "Вибрати або перетягнути папки",
    "results.clearSelection": "Скасувати вибір",
    "threshold.trigger": "Схожість ≥ {pct}%",
    "group.showAll": "Показати всі {n}",
    "group.showFewer": "Згорнути",
    "group.collapsedHint": "Показано {shown} з {total}",
    "legend.ref": "еталон (найбільша роздільність)",
    "legend.sim": "схожість з ним",
    "legend.weak": "нижче порогу, через інше фото",
    "legend.compare": "наведіть чи перейдіть Tab для порівняння",
    "legend.keys": "перехід · виділити · перегляд",
    "legend.toggle": "Позначення",
    "legend.close": "Сховати позначення",
    "empty.reset": "Скинути до збалансованого (67,5%)",
    "modal.close": "Закрити",
    "error.title": "Помилка",
  },
};

const STORAGE_KEY = "fimida.lang";

export let lang =
  localStorage.getItem(STORAGE_KEY) ?? (navigator.language?.toLowerCase().startsWith("uk") ? "uk" : "en");

export function setLang(next) {
  lang = next;
  localStorage.setItem(STORAGE_KEY, next);
  document.documentElement.lang = next;
}

const fill = (text, params) => text.replace(/\{(\w+)\}/g, (_, name) => params[name] ?? `{${name}}`);

/** Looks a key up in the current language; for plural forms pass the count as params.n. */
export function t(key, params = {}) {
  let value = STRINGS[lang][key] ?? STRINGS.en[key] ?? key;
  if (typeof value === "object") {
    value = value[new Intl.PluralRules(lang).select(params.n)] ?? value.other;
  }
  return fill(value, params);
}

/** Fills elements marked with data-i18n (text), -html (trusted markup from STRINGS), -aria and -title. */
export function translateDom(root = document) {
  root.querySelectorAll("[data-i18n]").forEach((el) => (el.textContent = t(el.dataset.i18n)));
  root.querySelectorAll("[data-i18n-html]").forEach((el) => (el.innerHTML = t(el.dataset.i18nHtml)));
  root.querySelectorAll("[data-i18n-aria]").forEach((el) => el.setAttribute("aria-label", t(el.dataset.i18nAria)));
  root.querySelectorAll("[data-i18n-title]").forEach((el) => (el.title = t(el.dataset.i18nTitle)));
}
