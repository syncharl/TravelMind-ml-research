const el = id => document.getElementById(id);
const titles = {
  E2: "Семантический поиск · E5", E2_QE: "E5 с расширением запроса",
  E2_MMR: "E5 с разнообразием · MMR", BM25: "По словам · BM25",
  RRF: "E5 и BM25 · RRF", E0: "По популярности"
};
const query = el("query"), method = el("method"), submit = el("submit");
const storageKey = "travelmind-moscow-saved-v1";
let saved = new Map(), current = [], active, sequence = 0, examples = [], ready = false;
try {
  const values = JSON.parse(localStorage.getItem(storageKey) || "[]");
  saved = new Map(values.filter(p => p && typeof p.id === "string" && typeof p.name === "string").map(p => [p.id, p]));
} catch { /* Saving is optional in private browsing. */ }

function node(tag, value, className) {
  const item = document.createElement(tag);
  if (value !== undefined) item.textContent = value;
  if (className) item.className = className;
  return item;
}

function external(label, url) {
  try {
    const target = new URL(url);
    if (!["https:", "http:"].includes(target.protocol)) return "";
    const a = node("a", label);
    a.href = target.href;
    a.target = "_blank";
    a.rel = "noopener noreferrer";
    return a;
  } catch { return ""; }
}

function excerpt(value) {
  if (!value || value.length <= 250) return value || "";
  const cut = value.slice(0, 248);
  return cut.slice(0, cut.lastIndexOf(" ") > 160 ? cut.lastIndexOf(" ") : 248) + "…";
}

function card(p, index) {
  const item = node("li", undefined, "card");
  const category = node("span", (index === null ? "" : (index + 1) + ". ") + p.category, "category");
  const present = saved.has(p.id);
  const mark = node("button", present ? "✓" : "+", "bookmark");
  mark.type = "button";
  mark.setAttribute("aria-pressed", String(present));
  mark.setAttribute("aria-label", (present ? "Убрать из списка — " : "В мой список — ") + p.name);
  mark.title = present ? "Убрать из списка" : "В мой список";
  mark.addEventListener("click", () => {
    if (saved.has(p.id)) saved.delete(p.id); else saved.set(p.id, p);
    try { localStorage.setItem(storageKey, JSON.stringify([...saved.values()])); } catch {}
    const wasSaved = location.hash === "#saved";
    renderLists();
    const list = wasSaved ? el("saved-items") : el("results");
    const button = list.children[Math.min(itemIndex, list.children.length - 1)]?.querySelector("button");
    (button || el("saved-tab")).focus({preventScroll: true});
  });
  const itemIndex = index === null ? [...saved.keys()].indexOf(p.id) : index;
  const links = node("div", undefined, "links");
  links.append(external("На карте ↗", p.map), external("Википедия ↗", p.source));
  item.append(category, mark, node("h3", p.name), node("p", excerpt(p.summary)));
  if (p.address) item.append(node("p", p.address, "address"));
  item.append(links);
  return item;
}

function renderLists() {
  el("results").replaceChildren(...current.map((p, i) => card(p, i)));
  el("saved-items").replaceChildren(...[...saved.values()].map(p => card(p, null)));
  el("saved-count").textContent = saved.size;
  el("saved-note").textContent = saved.size ? "Список хранится в этом браузере." : "Список пока пуст. Место можно добавить кнопкой «+» в подборке.";
}

function tabs() {
  const showSaved = location.hash === "#saved";
  el("saved").hidden = !showSaved;
  el("finder").hidden = showSaved;
  for (const [id, on] of [["browse", !showSaved], ["saved-tab", showSaved]]) {
    if (on) el(id).setAttribute("aria-current", "page"); else el(id).removeAttribute("aria-current");
  }
}

function message(text, isError = false) {
  el("status").textContent = text;
  el("status").dataset.error = String(isError);
}

function clearResults() {
  active?.abort();
  sequence++;
  current = [];
  el("count").textContent = "";
  el("terms").hidden = true;
  renderLists();
  submit.disabled = !ready;
  for (const [i, button] of [...el("examples").children].entries()) {
    button.setAttribute("aria-pressed", String(query.value.trim() === examples[i].query));
  }
}

async function lookup() {
  clearResults();
  const text = query.value.trim();
  if (!text) {
    message("Для подбора требуется запрос.");
    return;
  }
  const id = sequence;
  active = new AbortController();
  submit.disabled = true;
  const selected = method.value;
  const liveModel = !["E0", "BM25"].includes(selected) && !examples.some(e => e.query === text);
  message(liveModel ? "Поиск по смыслу. При первом обращении загружается модель E5 и готовится индекс…" : "Идёт подбор мест…");
  try {
    const response = await fetch("/api/search", {
      method: "POST", headers: {"Content-Type": "application/json"},
      body: JSON.stringify({query: text, method: selected}), signal: active.signal
    });
    const data = await response.json();
    if (!response.ok) throw new Error(typeof data.detail === "string" ? data.detail : "Ошибка обработки запроса.");
    if (id !== sequence) return;
    current = data.items;
    el("count").textContent = current.length ? "Мест в подборке: " + current.length : "";
    message(current.length ? titles[data.method] + (data.origin === "snapshot" ? " · сохранённая выдача примера" : " · по вашему запросу") : "Совпадений по словам нет. Для поиска по смыслу доступен E5.");
    el("terms").hidden = data.expansion.length === 0;
    el("terms").textContent = data.expansion.length ? "Добавлено к запросу: " + data.expansion.join(" · ") : "";
    renderLists();
  } catch (error) {
    if (id === sequence && error.name !== "AbortError") message(error.message === "Failed to fetch" ? "Нет соединения с локальным сервисом." : error.message, true);
  } finally { if (id === sequence) submit.disabled = false; }
}

query.addEventListener("input", () => { clearResults(); message("Подборка появится после поиска."); });
method.addEventListener("change", lookup);
el("form").addEventListener("submit", e => { e.preventDefault(); lookup(); });
window.addEventListener("hashchange", tabs);
tabs();
renderLists();

async function init() {
  try {
    const response = await fetch("/api/catalog");
    if (!response.ok) throw new Error();
    const data = await response.json();
    examples = data.examples;
    method.replaceChildren(...Object.entries(titles).filter(([id]) => data.methods.includes(id)).map(([id, name]) => {
      const o = node("option", name);
      o.value = id;
      return o;
    }));
    for (const example of examples) {
      const b = node("button", example.label, "example");
      b.type = "button";
      b.addEventListener("click", () => { query.value = example.query; lookup(); });
      el("examples").append(b);
    }
    method.disabled = false;
    ready = true;
    query.value = examples[0].query;
    await lookup();
  } catch { message("Каталог недоступен. Для повторной загрузки можно обновить страницу.", true); }
}
init();
