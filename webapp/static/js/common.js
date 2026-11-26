// Gọi API, định dạng số, thang màu và chú giải chung cho mọi bản đồ.
const API = {
  async get(url) { const r = await fetch(url, {credentials: "same-origin"}); if (r.status === 401) { showLogin(); throw new Error("signed out"); }
    if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail || r.statusText); return r.json(); },
  async post(url, body) { const r = await fetch(url, {method: "POST", credentials: "same-origin",
      headers: {"Content-Type": "application/json"}, body: JSON.stringify(body || {})});
    if (r.status === 401 && !url.endsWith("/login")) { showLogin(); throw new Error("signed out"); }
    if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail || r.statusText); return r.json(); },
  async del(url) { const r = await fetch(url, {method: "DELETE", credentials: "same-origin"});
    if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail || r.statusText); return r.json(); },
};
const $ = id => document.getElementById(id);
const LEVELS = [
  {name: "No flowers", range: "< 2%", color: "#8c8c8c"},
  {name: "Few flowers", range: "2–10%", color: "#fad278"},
  {name: "Many flowers", range: "10–30%", color: "#f5a03c"},
  {name: "Very many flowers", range: "≥ 30%", color: "#d73c28"},
];
function levelOf(c) { return c < 0.02 ? 0 : c < 0.10 ? 1 : c < 0.30 ? 2 : 3; }
const pct = (x, d = 1) => (x === null || x === undefined) ? "–" : (100 * x).toFixed(d) + "%";
const num = (x, d = 0) => (x === null || x === undefined || Number.isNaN(x)) ? "–" : Number(x).toLocaleString("en-US", {maximumFractionDigits: d, minimumFractionDigits: d});
const esc = s => String(s ?? "").replace(/[&<>"']/g, c => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"}[c]));
const SOURCES = {dataset: "dataset", images: "images", video: "video", realtime: "real time", stream: "stream"};
function fmtTime(t) {
  if (!t) return "–";
  const d = new Date(t * 1000), p = n => String(n).padStart(2, "0");
  return `${d.getFullYear()}-${p(d.getMonth() + 1)}-${p(d.getDate())} ${p(d.getHours())}:${p(d.getMinutes())}`;
}
const isFrames = f => f.source === "video" || f.source === "realtime";
// Ghi chú người dùng nhập khi tải lên; lần bay dựng sẵn và luồng thời gian thực có ghi chú nội bộ, không hiện.
const userNote = f => (f.source === "images" || f.source === "video") ? (f.label || "") : "";
function flightWhen(f) { return f.flight_date || fmtTime(f.finished || f.created); }
// Tên người tải đặt (lần bay tải lên từ 22/11); lần bay cũ không có tên thì dùng ghi chú cũ nếu có.
const flightName = f => f.name || userNote(f) || "";
function flightLabel(f) {
  const nm = flightName(f);
  const unit = f.source === "stream" ? "keyframes" : isFrames(f) ? "frames" : "images";
  const desc = `Field ${f.field === "new" ? "(new)" : f.field} · ${flightWhen(f)} · ${f.n_images} ${unit} (${SOURCES[f.source] || f.source})`;
  return nm ? `${nm} · ${desc}` : desc;
}
function statusBadge(st) {
  const cls = st === "done" ? "ok" : st === "failed" ? "bad" : "run";
  return `<span class="badge ${cls}">${esc(st)}</span>`;
}

// Chú giải theo các lớp đang bật: st = {crowns, rel, foot}.
function legendGroups(st) {
  const g = [];
  const sw = (cls, style = "") => `<span class="sw ${cls}" style="${style}"></span>`;
  if (st.crowns) g.push(["Flower coverage of each crown", LEVELS.map(l => [sw("", `background:${l.color}`), `${l.name} (${l.range})`])]);
  if (st.foot) g.push(["Images", [[sw("outline"), "Outline of one original image"]]]);
  if (st.rel) g.push(["Reliability", [[sw("not-imaged"), "Not imaged"], [sw("dot", "background:#e07b39"), "Tree seen in 1 image"],
    [sw("dot", "background:#e9c46a"), "Seen in 2 images"], [sw("dot", "background:#2a9d8f"), "Seen in 3 or more images"]]]);
  return g;
}
function legendHTML(st, inline = false) {
  return legendGroups(st).map(([title, items]) => (inline ? "" : `<div class="lg-title">${title}</div>`) +
    items.map(([s, t]) => `<div class="lg-item">${s}<span>${t}</span></div>`).join("")).join("");
}

const LIMITS_HTML = `<ol class="lim-list">
<li>The plan is relative: it has no geographic coordinates, no known north direction and no calibrated scale, so the map shows no distances or areas. The same crown seen in two overlapping images does not land exactly on the same spot, so the map is accurate for groups of trees, not for a single tree.</li>
<li>Not every field connects fully. Images that could not be joined form separate pieces, shown apart; the areas between them are left empty, not filled.</li>
<li>The number of trees and the coverage of each tree are estimates: where images are placed with a larger error one tree can be counted twice or two neighbours merged, and a crown missed by the model in every image is absent.</li>
<li>The flower coverage has not been compared with flower masks drawn by a person.</li></ol>`;

let ME = null;
function showLogin() { $("app").classList.add("hidden"); $("login").classList.remove("hidden"); }
function modal(title, html, wide = false) { $("modal").querySelector(".modal-box").classList.toggle("md", !wide); $("modal-title").textContent = title; $("modal-body").innerHTML = html; $("modal").classList.remove("hidden"); $("modal-body").scrollTop = 0; }
function closeModal() { $("modal").classList.add("hidden"); }
document.addEventListener("click", e => { if (e.target.id === "modal" || e.target.id === "modal-close") closeModal(); });
document.addEventListener("keydown", e => { if (e.key === "Escape" && !$("modal").classList.contains("hidden")) closeModal(); });

// Hộp xác nhận cho thao tác không hoàn tác được: nêu đích danh, nút ghi đúng hành động, mặc định đặt vào Cancel.
function confirmDialog({title, body, ok, danger = false, cancel = true}) {
  return new Promise(resolve => {
    const box = $("confirm"), bOk = $("confirm-ok"), bCancel = $("confirm-cancel");
    $("confirm-title").textContent = title; $("confirm-body").innerHTML = body;
    bOk.textContent = ok; bOk.className = "btn " + (danger ? "danger-solid" : "primary");
    bCancel.classList.toggle("hidden", !cancel);
    const done = v => { box.classList.add("hidden"); document.removeEventListener("keydown", onKey, true); resolve(v); };
    const onKey = e => { if (e.key === "Escape") { e.stopPropagation(); done(false); } };
    bOk.onclick = () => done(true); bCancel.onclick = () => done(false);
    box.onclick = e => { if (e.target === box) done(false); };
    document.addEventListener("keydown", onKey, true);
    box.classList.remove("hidden");
    (cancel ? bCancel : bOk).focus();
  });
}
async function deleteFlight(f, onDone) {
  if (!f) return;
  const yes = await confirmDialog({title: "Delete this flight?", danger: true, ok: "Delete flight",
    body: `<p><b>${esc(flightLabel(f))}</b></p><p>Its images and results are removed. This cannot be undone.</p>`});
  if (!yes) return;
  try { await API.del(`/api/flights/${f.id}`); onDone(); }
  catch (e) { await confirmDialog({title: "The flight was not deleted", body: `<p>${esc(e.message)}</p>`, ok: "Close", cancel: false}); }
}

// Giới hạn tải lên, đọc từ máy chủ một lần.
let LIMITS = null;
async function loadLimits() { if (!LIMITS) LIMITS = await API.get("/api/limits"); return LIMITS; }
const videoLimits = L => `MP4/MOV ≤ ${num(L.video_gb, 0)} GB, ≤ ${L.video_w}×${L.video_h}, ≤ ${L.video_min} min`;

