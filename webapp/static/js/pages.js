// Bốn trang: Bản đồ ruộng, Tải lên và xử lý, So sánh, Hệ thống (chỉ quản trị).
const STEP_NAMES = {check: "Check files", frames: "Extract video frames", segment: "Segment crowns and flowers",
  features: "Find image features", match: "Match overlapping images", place: "Place images on the plan",
  merge: "Merge trees", layers: "Build map layers"};
const PAGE_TITLES = {map: "Field map", upload: "Stream and upload", compare: "Comparison", system: "System"};
let POLL_FID = null;
let FLIGHTS = [], fmap = null, mapFlight = null, cmpA = null, cmpB = null, lvChart = null, pollT = null;

async function loadFlights() { FLIGHTS = await API.get("/api/flights"); return FLIGHTS; }
function fillSelect(sel, keep) {
  const done = FLIGHTS.filter(f => f.status === "done");
  const cur = keep || sel.value;
  sel.innerHTML = done.length ? done.map(f => `<option value="${f.id}">${esc(flightLabel(f))}</option>`).join("") : "<option value=''>No processed flight yet</option>";
  if (cur && done.some(f => f.id === cur)) sel.value = cur;
}

// ---------------- Field map
const LAYER_IDS = {crowns: "lay-crowns", rel: "lay-rel", foot: "lay-foot"};
async function showMap(fid) {
  await loadFlights();
  const sel = $("map-flight");
  const def = (FLIGHTS.find(f => f.status === "done" && f.field === "4" && f.source === "dataset") ||
    FLIGHTS.find(f => f.status === "done") || {}).id;
  const isDone = id => FLIGHTS.some(f => f.id === id && f.status === "done");
  fillSelect(sel, [fid, sel.value].find(isDone) || def);
  if (!fmap) {
    fmap = new FieldMap("map", {onTree: openTree});
    $("map-limits").onclick = () => modal("Limitations of this map", LIMITS_HTML);
    $("map-summary").onclick = () => setDrawer($("map-side").classList.contains("hidden"));
    $("map-side-close").onclick = () => setDrawer(false);
    sel.onchange = () => openMap(sel.value);
    $("map-del").onclick = () => deleteFlight(mapFlight, () => { history.replaceState(null, "", "#map"); showMap(); });
    for (const [k, id] of Object.entries(LAYER_IDS)) $(id).onchange = e => fmap.set(k, e.target.checked);
    for (const [k, id] of Object.entries(LAYER_IDS)) fmap.state[k] = $(id).checked;
    fmap.render();
  }
  fmap.invalidate();
  if (!sel.value) await openMap(null);
  else if (sel.value !== fmap.fid) await openMap(sel.value);
}
// Bảng tóm tắt của lần bay là ngăn kéo đè lên mép phải bản đồ, ẩn sẵn; nút Summary mở và đóng.
function setDrawer(open) {
  $("map-side").classList.toggle("hidden", !open);
  $("map-summary").setAttribute("aria-expanded", open ? "true" : "false");
  $("map-summary").classList.toggle("active", open);
}
function updateDownloads() {
  const fid = fmap && fmap.fid;
  for (const fmt of ["png", "csv", "geojson"]) {
    const a = $("dl-" + fmt);
    if (fid) a.href = `/api/flights/${fid}/export.${fmt}`; else a.removeAttribute("href");
  }
}
async function openMap(fid) {
  const side = $("map-side-body");
  $("map-del").disabled = !fid;
  if (!fid) {
    fmap.clear(); mapFlight = null; if (lvChart) { lvChart.destroy(); lvChart = null; }
    side.innerHTML = `<div class="panel-sec"><p class="muted">No processed flight yet. Stream or upload one on the <a href="#upload">Stream and upload</a> page.</p></div>`;
    updateDownloads(); return;
  }
  const [f] = await Promise.all([API.get(`/api/flights/${fid}`), fmap.load(fid)]);
  mapFlight = f;
  side.innerHTML = summaryHTML(f);
  bindTabs(side);
  side.scrollTop = 0;
  if (lvChart) lvChart.destroy();
  lvChart = levelChart(side.querySelector(".lvchart"), f.summary);
  updateDownloads();
}

// ---------------- Stream and upload: tải lên (Upload, 8 bước)
let DROP_HINT = "";
const dropHint = L => `Images (JPEG, PNG; ≤ ${L.image_mb} MB each), a ZIP of images (≤ ${L.zip_files} files), or one video (${videoLimits(L)}).`;
// ---------- khung "Processing": mỗi bước một dòng có hình thu nhỏ của bước đó; bấm một dòng để xem hình lớn.
// Mặc định khung lớn theo bước đang chạy; đã bấm bước khác thì giữ bước đó tới khi bấm lại bước đang chạy.
const PROC = {fid: null, p: null, lv: {}, pin: null, shown: ""};
const SW = (c, t, dot) => `<span class="sw${dot ? " dot" : ""}" style="background:${c}"></span> ${t}`;
const PROC_LEGEND = {
  segment: () => LEVELS.map(l => SW(l.color, l.name.toLowerCase())).join(" "),
  layers: () => LEVELS.map(l => SW(l.color, l.name.toLowerCase())).join(" "),
  merge: () => [SW("#e07b39", "seen in 1 image", 1), SW("#e9c46a", "2 images", 1), SW("#2a9d8f", "3 or more", 1)].join(" "),
  place: () => `<span class="sw ring" style="border-color:#2f6b3f"></span> largest piece <span class="sw ring" style="border-color:#e07b39"></span> other pieces`,
  match: () => [SW("#78dc5a", "matching point, kept by RANSAC", 1), SW("#e63c3c", "candidate rejected by RANSAC", 1)].join(" "),
};
function procBuild() {
  $("up-steps").innerHTML = Object.keys(STEP_NAMES).map(k => `<li class="waiting" data-step="${k}"><button type="button" disabled>
    <span class="st"></span><span class="thumb"><img alt="" class="hidden"></span><span class="name">${STEP_NAMES[k]}</span>
    <span class="nt"></span><span class="pbar"><span></span></span></button></li>`).join("");
  $("up-steps").querySelectorAll("li").forEach(li => li.querySelector("button").onclick = () => {
    PROC.pin = li.dataset.step === procCurrent() ? null : li.dataset.step;
    procRender();
  });
}
function procCurrent() {
  const p = PROC.p || {};
  return Object.keys(STEP_NAMES).find(k => p[k] && p[k].state === "running") ||
    (Object.keys(STEP_NAMES).every(k => !p[k] || ["done", "skipped"].includes(p[k].state)) && p.layers ? "layers" : null);
}
function procSelected() {
  const lv = PROC.lv || {}, has = k => (lv[k]?.v || 0) > 0;
  if (PROC.pin && has(PROC.pin)) return PROC.pin;
  const cur = procCurrent();
  if (cur && has(cur)) return cur;
  return [...Object.keys(STEP_NAMES)].reverse().find(has) || cur;
}
function procKpi([label, val, dec]) {
  const v = Array.isArray(val) ? `${num(val[0])} <span class="u">/ ${num(val[1])}</span>` :
    typeof val === "number" ? num(val, dec ?? 0) : (val === null || val === undefined ? "–" : esc(val));
  return `<div class="kpi"><b>${v}</b><span>${esc(label)}</span></div>`;
}
function procRender() {
  const p = PROC.p || {}, lv = PROC.lv || {}, fid = PROC.fid, sel = procSelected();
  $("up-steps").querySelectorAll("li").forEach(li => {
    const k = li.dataset.step, s = p[k] || {state: "waiting", frac: 0, note: ""}, v = lv[k]?.v || 0;
    li.className = `${s.state}${k === sel ? " sel" : ""}`;
    const btn = li.querySelector("button");
    btn.disabled = !v;
    btn.setAttribute("aria-pressed", k === sel ? "true" : "false");
    const note = s.state === "skipped" ? "not needed" : (s.note || (s.state === "waiting" ? "" : s.state === "running" ? `${num(100 * (s.frac || 0), 0)}%` : ""));
    li.querySelector(".nt").textContent = note;
    li.querySelector(".pbar span").style.width = `${100 * (s.frac || 0)}%`;
    const img = li.querySelector(".thumb img");
    if (v && fid && img.dataset.v !== String(v) && (k === sel || s.state !== "running" || !img.dataset.v || Date.now() - (+img.dataset.t || 0) > 3000)) {
      img.dataset.v = v; img.dataset.t = Date.now();
      img.src = `/api/flights/${fid}/live/${k}.jpg?v=${v}`; img.classList.remove("hidden");
    }
  });
  const stage = $("proc-stage"), big = $("proc-img"), cur = lv[sel] || {}, v = cur.v || 0;
  if (!v) { stage.classList.add("empty"); big.classList.add("hidden"); PROC.shown = ""; }
  else if (PROC.shown !== `${sel}:${v}`) {
    PROC.shown = `${sel}:${v}`;
    const want = PROC.shown, im = new Image();
    im.onload = () => { if (PROC.shown === want) { big.src = im.src; big.classList.remove("hidden"); stage.classList.remove("empty"); } };
    im.src = `/api/flights/${fid}/live/${sel}.jpg?v=${v}`;
  }
  $("proc-step").textContent = sel ? STEP_NAMES[sel] : "";
  $("proc-kpis").innerHTML = (cur.kpis || []).map(procKpi).join("");
  const leg = PROC_LEGEND[sel] ? PROC_LEGEND[sel]() : "";
  $("proc-cap").innerHTML = [cur.cap ? esc(cur.cap) : "", leg].filter(Boolean).join(" · ");
}
async function renderFlightTable() {
  await loadFlights();
  const t = $("flights-tbl");
  $("flights-count").textContent = FLIGHTS.length ? `${FLIGHTS.length} flight${FLIGHTS.length === 1 ? "" : "s"}` : "";
  if (!FLIGHTS.length) { t.innerHTML = "<tbody><tr><td class='muted'>No flight yet.</td></tr></tbody>"; if (!LIVE.fid) setStreamPanel(true); return; }
  t.innerHTML = `<thead><tr><th>Name</th><th>Field</th><th>Flight day</th><th class="n">Images</th><th>Source</th><th>Status</th><th>Model</th>
    <th class="n">Trees</th><th>Processed</th><th></th></tr></thead><tbody>` +
    FLIGHTS.map(f => `<tr><td class="name">${flightName(f) ? esc(flightName(f)) : "<span class='muted'>–</span>"}</td><td>${esc(f.field)}</td>
    <td class="d">${esc(f.flight_date || "–")}</td><td class="n">${f.n_images}</td><td>${esc(SOURCES[f.source] || f.source)}</td>
    <td>${statusBadge(f.status)}${f.error ? `<div class="sub-err">${esc(f.error)}</div>` : ""}</td>
    <td>${esc(f.model || "–")}</td><td class="n">${f.summary ? num(f.summary.n_trees) : "–"}</td><td class="d">${fmtTime(f.finished)}</td>
    <td class="act">${f.status === "done" ? `<a class="btn sm" href="#map/${f.id}">Open</a>` : ""}${["done", "failed"].includes(f.status) ?
      `<button class="btn sm danger" data-del="${f.id}">Delete</button>` : ""}</td></tr>`).join("") + "</tbody>";
  t.querySelectorAll("[data-del]").forEach(b => b.onclick = () => deleteFlight(FLIGHTS.find(f => f.id === b.dataset.del), renderFlightTable));
  const active = FLIGHTS.find(f => (f.status === "running" || f.status === "queued") && f.source !== "stream");
  if (active && POLL_FID !== active.id) pollFlight(active.id);
}
function pollFlight(fid) {
  clearInterval(pollT);
  POLL_FID = fid;
  if (PROC.fid !== fid) { Object.assign(PROC, {fid, p: null, lv: {}, pin: null, shown: ""}); procBuild(); }
  $("proc").classList.remove("hidden");
  const tick = async () => {
    const [f, lv] = await Promise.all([API.get(`/api/flights/${fid}`), API.get(`/api/flights/${fid}/live`).catch(() => ({}))]);
    $("proc-title").textContent = "· " + flightLabel(f);
    $("up-state").className = `badge ${f.status === "done" ? "ok" : f.status === "failed" ? "bad" : "run"}`;
    $("up-state").textContent = f.status;
    PROC.p = f.progress_steps || {}; PROC.lv = lv || {};
    procRender();
    const done = $("up-done");
    if (f.status === "done") {
      clearInterval(pollT); POLL_FID = null;
      done.innerHTML = `<span>Done in ${num(f.summary?.timings?.total_s, 0)} s.</span><a class="btn primary sm" href="#map/${fid}">Open the field map</a>`;
      renderFlightTable();
    } else if (f.status === "failed") { clearInterval(pollT); POLL_FID = null; done.innerHTML = `<span class="err">Failed: ${esc(f.error)}</span>`; renderFlightTable(); }
    else done.textContent = "";
  };
  tick(); pollT = setInterval(tick, 1000);
}
function initUpload() {
  const form = $("up-form"), files = $("up-files"), drop = $("up-drop"), vf = $("up-video");
  const sync = () => {
    const list = [...files.files];
    const vids = list.filter(f => /\.(mp4|mov)$/i.test(f.name)).length, zips = list.filter(f => /\.zip$/i.test(f.name)).length;
    const imgs = list.length - vids - zips, mb = list.reduce((a, f) => a + f.size, 0) / 1e6;
    vf.disabled = !vids;
    drop.classList.toggle("has", list.length > 0);
    $("up-drop-title").textContent = list.length ? `${list.length} file${list.length === 1 ? "" : "s"} selected` : "Choose files or drop them here";
    $("up-drop-sub").textContent = list.length ? [imgs && `${imgs} image${imgs === 1 ? "" : "s"}`, zips && `${zips} ZIP`, vids && `${vids} video`]
      .filter(Boolean).join(", ") + ` · ${num(mb, 1)} MB` : DROP_HINT;
  };
  files.onchange = sync;
  ["dragenter", "dragover"].forEach(ev => drop.addEventListener(ev, () => drop.classList.add("over")));
  ["dragleave", "drop"].forEach(ev => drop.addEventListener(ev, () => drop.classList.remove("over")));
  form.onsubmit = e => {
    e.preventDefault();
    const fd = new FormData(form), bar = $("up-bar"), msg = $("up-msg"), btn = $("up-submit");
    bar.classList.remove("hidden"); bar.firstElementChild.style.width = "0"; msg.textContent = "Uploading…"; btn.disabled = true;
    const x = new XMLHttpRequest();
    x.open("POST", "/api/flights");
    x.upload.onprogress = ev => { if (ev.lengthComputable) bar.firstElementChild.style.width = (100 * ev.loaded / ev.total) + "%"; };
    x.onload = () => {
      btn.disabled = false;
      let r = {};
      try { r = JSON.parse(x.responseText || "{}"); } catch (err) { r = {detail: x.statusText}; }
      if (x.status !== 200) { msg.innerHTML = `<span class="err">${esc(r.detail || x.statusText)}</span> <button type="button" class="btn sm" id="up-retry">Try again</button>`; $("up-retry").onclick = () => form.requestSubmit(); return; }
      msg.textContent = `Accepted ${r.accepted} file(s)` + (r.rejected.length ? `; rejected: ${r.rejected.join("; ")}` : ".");
      files.value = ""; form.elements.name.value = ""; sync();
      setUploadPanel(false); bar.classList.add("hidden");
      renderFlightTable(); pollFlight(r.id);
    };
    x.onerror = () => { btn.disabled = false; msg.innerHTML = `<span class="err">Upload failed.</span> <button type="button" class="btn sm" id="up-retry">Try again</button>`; $("up-retry").onclick = () => form.requestSubmit(); };
    x.send(fd);
  };
  $("proc-close").onclick = () => { $("proc").classList.add("hidden"); if (!POLL_FID) clearInterval(pollT); };
  const panel = $("up-panel"), toggle = $("up-new");
  toggle.onclick = () => setUploadPanel(panel.classList.contains("hidden"));
  loadLimits().then(L => {
    DROP_HINT = dropHint(L);
    sync();
  });
  procBuild(); sync();
}
function setUploadPanel(open) {
  if (open) setStreamPanel(false);
  $("up-panel").classList.toggle("hidden", !open);
  $("up-new").setAttribute("aria-expanded", open ? "true" : "false");
  $("up-new").lastChild.textContent = open ? "Close" : "Upload flight";
}

// ---------------- Stream and upload: luồng (Stream). Chưa có luồng thật: ảnh/video tải lên, hoặc bộ ảnh của bộ dữ liệu,
// được phát lại như đang bay. Khung Live: bản đồ tạm (ảnh nhỏ của các khung khoá đặt theo vị trí tạm, chấm cây theo mức hoa),
// khung khoá mới nhất có tán, bốn ô số. Hết luồng thì phần đã bay thành một lần bay như Upload.
const LIVE = {fid: null, since: 0, version: -1, kfs: [], M: {}, trees: [], W: 0, H: 0, img: {}, running: false, t: null, raf: 0, shown: ""};
const LIVE_PHASE = {waiting: ["Starting", "run"], stream: ["Receiving", "run"], finishing: ["Building final map", "run"],
  done: ["Done", "ok"], failed: ["Failed", "bad"]};
function setStreamPanel(open) {
  if (open) setUploadPanel(false);
  $("st-panel").classList.toggle("hidden", !open);
  $("st-new").setAttribute("aria-expanded", open ? "true" : "false");
  $("st-new").lastChild.textContent = open ? "Close" : "Start stream";
  $("st-new").classList.toggle("primary", !open);
}
function initStream() {
  const form = $("st-form"), files = $("st-files"), drop = $("st-drop");
  const fromFiles = () => form.elements.src.value === "files";
  const sync = () => {
    const list = [...files.files];
    const vids = list.filter(f => /\.(mp4|mov)$/i.test(f.name)).length, zips = list.filter(f => /\.zip$/i.test(f.name)).length;
    const imgs = list.length - vids - zips, mb = list.reduce((a, f) => a + f.size, 0) / 1e6;
    drop.classList.toggle("has", list.length > 0);
    $("st-drop-title").textContent = list.length ? `${list.length} file${list.length === 1 ? "" : "s"} selected` : "Choose files or drop them here";
    $("st-drop-sub").textContent = list.length ? [imgs && `${imgs} image${imgs === 1 ? "" : "s"}`, zips && `${zips} ZIP`, vids && `${vids} video`]
      .filter(Boolean).join(", ") + ` · ${num(mb, 1)} MB` : DROP_HINT;
    drop.classList.toggle("hidden", !fromFiles());
    $("st-ds").classList.toggle("hidden", fromFiles());
  };
  files.onchange = sync;
  form.querySelectorAll("input[name=src]").forEach(r => r.onchange = sync);
  ["dragenter", "dragover"].forEach(ev => drop.addEventListener(ev, () => drop.classList.add("over")));
  ["dragleave", "drop"].forEach(ev => drop.addEventListener(ev, () => drop.classList.remove("over")));
  API.get("/api/stream/sources").then(list => {
    $("st-dataset").innerHTML = list.map(s => `<option value="${esc(s.id)}">${esc(s.label)}</option>`).join("");
  }).catch(() => {});
  form.onsubmit = e => {
    e.preventDefault();
    const fd = new FormData(form), bar = $("st-bar"), msg = $("st-msg"), btn = $("st-submit");
    if (fromFiles()) {
      fd.delete("dataset");
      if (!files.files.length) { msg.innerHTML = `<span class="err">Choose images, a ZIP or a video.</span>`; return; }
    } else fd.delete("files");
    fd.delete("src");
    bar.classList.remove("hidden"); bar.firstElementChild.style.width = "0";
    msg.textContent = fromFiles() ? "Uploading…" : "Starting…"; btn.disabled = true;
    const x = new XMLHttpRequest();
    x.open("POST", "/api/stream/start");
    x.upload.onprogress = ev => { if (ev.lengthComputable) bar.firstElementChild.style.width = (100 * ev.loaded / ev.total) + "%"; };
    const fail = text => {
      btn.disabled = false; bar.classList.add("hidden");
      msg.innerHTML = `<span class="err">${esc(text)}</span> <button type="button" class="btn sm" id="st-retry">Try again</button>`;
      $("st-retry").onclick = () => form.requestSubmit();
    };
    x.onload = () => {
      let r = {};
      try { r = JSON.parse(x.responseText || "{}"); } catch (err) { r = {detail: x.statusText}; }
      if (x.status !== 200) { fail(r.detail || x.statusText); return; }
      btn.disabled = false; bar.classList.add("hidden");
      msg.textContent = r.rejected && r.rejected.length ? `Rejected: ${r.rejected.join("; ")}` : "";
      files.value = ""; form.elements.name.value = ""; sync();
      setStreamPanel(false);
      liveStart(r.id);
      renderFlightTable();
    };
    x.onerror = () => fail("Upload failed.");
    x.send(fd);
  };
  $("st-new").onclick = () => setStreamPanel($("st-panel").classList.contains("hidden"));
  $("live-stop").onclick = async () => {
    $("live-stop").disabled = true; $("live-stop").lastChild.textContent = "Stopping…";
    try { await API.post("/api/stream/stop"); }
    catch (e) { $("live-stop").disabled = false; $("live-stop").lastChild.textContent = "Stop stream"; }
  };
  $("live-close").onclick = () => { $("live").classList.add("hidden"); if (!LIVE.running) clearInterval(LIVE.t); };
  $("live-legend").innerHTML = `<div class="lg-body"><div class="lg-title">Trees</div>` +
    LEVELS.map(l => `<div class="lg-item"><span class="sw dot" style="background:${l.color}"></span><span>${l.name}</span></div>`).join("") +
    `<div class="lg-item"><span class="sw ring" style="border-color:#2f6b3f"></span><span>Latest keyframe</span></div></div>`;
  new ResizeObserver(() => liveDraw()).observe($("live-map-wrap"));
  loadLimits().then(L => { DROP_HINT = dropHint(L); sync(); });
  sync();
}
function liveStart(fid) {
  if (LIVE.fid !== fid) Object.assign(LIVE, {fid, since: 0, version: -1, kfs: [], M: {}, trees: [], img: {}, shown: ""});
  setStreamPanel(false);
  $("live").classList.remove("hidden");
  $("live-done").textContent = "";
  if (!LIVE.shown) { $("live-stage").classList.add("empty"); $("live-img").classList.add("hidden"); }
  clearInterval(LIVE.t);
  liveTick(); LIVE.t = setInterval(liveTick, 1000);
}
async function liveCheck() {
  if (LIVE.running) { clearInterval(LIVE.t); LIVE.t = setInterval(liveTick, 1000); return; }
  const st = await API.get("/api/stream/state").catch(() => null);
  if (st && !st.idle && (st.running || st.fid === LIVE.fid)) liveStart(st.fid);
}
async function liveTick() {
  if (location.hash.split("/")[0] !== "#upload") { clearInterval(LIVE.t); return; }
  const st = await API.get(`/api/stream/state?since=${LIVE.since}&version=${LIVE.version}`).catch(() => null);
  if (!st || st.idle) return;
  if (st.fid !== LIVE.fid) { liveStart(st.fid); return; }
  LIVE.running = st.running;
  LIVE.kfs.push(...st.keyframes); LIVE.since = st.n_keyframes;
  if (st.M) Object.assign(LIVE, {M: st.M, trees: st.trees || [], version: st.version});
  if (st.W) Object.assign(LIVE, {W: st.W, H: st.H});
  $("live-title").textContent = st.name ? "· " + st.name : "";
  const [txt, cls] = LIVE_PHASE[st.phase] || [st.phase, "run"];
  $("live-state").className = `badge ${cls}`; $("live-state").textContent = txt;
  const m = Math.floor(st.elapsed_s / 60), sec = Math.floor(st.elapsed_s % 60);
  $("live-clock").textContent = st.running ? `${m}:${String(sec).padStart(2, "0")}` : "";
  const stop = $("live-stop");
  stop.classList.toggle("hidden", !(st.running && ["waiting", "stream"].includes(st.phase)));
  $("live-close").classList.toggle("hidden", st.running);
  if (!st.running) { stop.disabled = false; stop.lastChild.textContent = "Stop stream"; }
  const n = st.n_keyframes, cnt = st.source === "images" && st.count ? ` <span class="u">/ ${num(st.count)}</span>` : "";
  $("live-kpis").innerHTML = [
    [`${num(n)}${cnt}`, "Keyframes"],
    [st.latency_s == null ? "–" : `${num(st.latency_s, 1)} <span class="u">s</span>`, "Latency of the last keyframe"],
    [num(st.queue), "Keyframes waiting"],
    [n ? `${num(st.pieces)} <span class="u">· largest ${num(st.largest)}</span>` : "–", "Pieces"],
  ].map(([v, l]) => `<div class="kpi"><b>${v}</b><span>${l}</span></div>`).join("");
  if (n && LIVE.shown !== String(n)) {
    LIVE.shown = String(n);
    const im = new Image(), want = LIVE.shown;
    im.onload = () => {
      if (LIVE.shown !== want) return;
      $("live-img").src = im.src; $("live-img").classList.remove("hidden"); $("live-stage").classList.remove("empty");
    };
    im.src = `/api/stream/frame.jpg?n=${n}&f=${LIVE.fid}`;
  }
  liveDraw();
  if (!st.running) {
    clearInterval(LIVE.t);
    $("live-done").innerHTML = st.phase === "done" ? `<span>Map ready.</span><a class="btn primary sm" href="#map/${st.final}">Open map</a>`
      : st.error ? `<span class="err">Failed: ${esc(st.error)}</span>` : "";
    renderFlightTable();
  }
}
function liveThumb(k) {
  let im = LIVE.img[k];
  if (!im) {
    im = LIVE.img[k] = new Image();
    im.onload = () => { cancelAnimationFrame(LIVE.raf); LIVE.raf = requestAnimationFrame(liveDraw); };
    im.src = `/api/stream/thumb/${k}.jpg?f=${LIVE.fid}`;
  }
  return im.complete && im.naturalWidth ? im : null;
}
// Bản đồ tạm vẽ trên canvas: mỗi khung khoá là ảnh nhỏ của nó, biến đổi theo vị trí tạm (mét) rồi co vừa khung.
function liveDraw() {
  const wrap = $("live-map-wrap"), cv = $("live-map");
  if ($("live").classList.contains("hidden")) return;
  const dpr = window.devicePixelRatio || 1, w = wrap.clientWidth, h = wrap.clientHeight;
  if (cv.width !== Math.round(w * dpr) || cv.height !== Math.round(h * dpr)) { cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr); }
  const ctx = cv.getContext("2d");
  ctx.setTransform(1, 0, 0, 1, 0, 0); ctx.clearRect(0, 0, cv.width, cv.height);
  const {W, H, M} = LIVE, kfs = LIVE.kfs.filter(k => M[k.name]);
  if (!kfs.length || !W) return;
  const ap = (m, x, y) => [m[0][0] * x + m[0][1] * y + m[0][2], m[1][0] * x + m[1][1] * y + m[1][2]];
  let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
  for (const k of kfs) for (const [x, y] of [[0, 0], [W, 0], [W, H], [0, H]]) {
    const [u, v] = ap(M[k.name], x, y);
    x0 = Math.min(x0, u); y0 = Math.min(y0, v); x1 = Math.max(x1, u); y1 = Math.max(y1, v);
  }
  const pad = 14, s = Math.min((w - 2 * pad) / Math.max(x1 - x0, 1e-6), (h - 2 * pad) / Math.max(y1 - y0, 1e-6));
  const ox = (w - s * (x1 - x0)) / 2, oy = (h - s * (y1 - y0)) / 2;
  const P = (u, v) => [ox + s * (u - x0), oy + s * (v - y0)];
  for (const k of kfs) {
    const m = M[k.name], im = liveThumb(k.k);
    if (!im) continue;
    const sx = W / im.naturalWidth, sy = H / im.naturalHeight;
    ctx.setTransform(dpr * s * m[0][0] * sx, dpr * s * m[1][0] * sx, dpr * s * m[0][1] * sy, dpr * s * m[1][1] * sy,
      dpr * (ox + s * (m[0][2] - x0)), dpr * (oy + s * (m[1][2] - y0)));
    ctx.drawImage(im, 0, 0);
  }
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  const mm = M[kfs[kfs.length - 1].name];
  ctx.beginPath();
  [[0, 0], [W, 0], [W, H], [0, H]].forEach(([x, y], i) => { const [u, v] = P(...ap(mm, x, y)); if (i) ctx.lineTo(u, v); else ctx.moveTo(u, v); });
  ctx.closePath(); ctx.lineWidth = 2.5; ctx.strokeStyle = "#2f6b3f"; ctx.stroke();
  const r = Math.max(2.5, Math.min(6, s * 0.35));
  ctx.lineWidth = 1; ctx.strokeStyle = "#ffffff";
  for (const [u, v, l] of LIVE.trees) {
    const [cx, cy] = P(u, v);
    ctx.beginPath(); ctx.arc(cx, cy, r, 0, 2 * Math.PI); ctx.fillStyle = LEVELS[l].color; ctx.fill(); ctx.stroke();
  }
}

// ---------------- Comparison
const CMP = {a: null, b: null};
async function showCompare() {
  await loadFlights();
  const a = $("cmp-a"), b = $("cmp-b");
  const done = FLIGHTS.filter(f => f.status === "done");
  fillSelect(a); fillSelect(b);
  if (!cmpA) {
    cmpA = new FieldMap("cmp-map-a", {onTree: openTree, legend: false}); cmpB = new FieldMap("cmp-map-b", {onTree: openTree, legend: false});
    $("cmp-legend").innerHTML = legendHTML({crowns: true}, true);
    // Mặc định: hai lần bay ruộng 1, ngày sớm hơn bên trái.
    const f1 = done.filter(f => f.field === "1" && f.source === "dataset").sort((x, y) => (x.flight_date || "").localeCompare(y.flight_date || ""));
    if (f1.length >= 2) { a.value = f1[0].id; b.value = f1[1].id; } else if (done.length >= 2) { a.value = done[1].id; b.value = done[0].id; }
    a.onchange = () => openCmp("a", a.value); b.onchange = () => openCmp("b", b.value);
    await Promise.all([openCmp("a", a.value, false), openCmp("b", b.value, false)]);
    renderCmp();
  }
  cmpA.invalidate(); cmpB.invalidate();
}
async function openCmp(side, fid, redraw = true) {
  if (!fid) return;
  const m = side === "a" ? cmpA : cmpB;
  const [f] = await Promise.all([API.get(`/api/flights/${fid}`), m.load(fid)]);
  CMP[side] = f;
  $(`cmp-title-${side}`).textContent = flightLabel(f);
  if (redraw) renderCmp();
}
function compareTable(fa, fb) {
  if (!fa?.summary || !fb?.summary) return "<tbody><tr><td class='muted'>Pick two processed flights.</td></tr></tbody>";
  const A = fa.summary, B = fb.summary, qa = A.quality, qb = B.quality;
  const sgn = (v, d) => (v === null || v === undefined || Number.isNaN(v)) ? "–" : (v > 0 ? "+" : v < 0 ? "−" : "±") + num(Math.abs(v), d);
  const rows = [
    ["Estimated number of trees", num(A.n_trees), num(B.n_trees), sgn(B.n_trees - A.n_trees, 0)],
    ["Mean flower coverage of the trees", pct(A.coverage_mean), pct(B.coverage_mean), sgn(100 * (B.coverage_mean - A.coverage_mean), 1) + " pts"],
    ["Median flower coverage", pct(A.coverage_median), pct(B.coverage_median), sgn(100 * (B.coverage_median - A.coverage_median), 1) + " pts"],
    ["Uniformity (coefficient of variation between trees)", num(A.cv, 2), num(B.cv, 2), sgn(B.cv - A.cv, 2)],
    ...LEVELS.map((l, i) => [`<span class="sw" style="background:${l.color}"></span> Trees: ${l.name.toLowerCase()} (${l.range})`,
      num(A.level_pct[i], 1) + "%", num(B.level_pct[i], 1) + "%", sgn(B.level_pct[i] - A.level_pct[i], 1) + " pts"]),
    ["Images in the largest piece", `${qa.largest_piece} / ${qa.images}`, `${qb.largest_piece} / ${qb.images}`, ""],
    ["Pieces", qa.pieces, qb.pieces, ""],
    ["Area imaged, share of the outline", num(qa.pct_imaged_of_hull, 1) + "%", num(qb.pct_imaged_of_hull, 1) + "%", ""],
  ];
  return `<thead><tr><th></th><th class="n"><i class="tag">A</i></th><th class="n"><i class="tag">B</i></th><th class="n">B − A</th></tr></thead><tbody>` +
    rows.map(([k, x, y, d]) => `<tr><td>${k}</td><td class="n">${x}</td><td class="n">${y}</td><td class="n delta">${d}</td></tr>`).join("") + "</tbody>";
}
function renderCmp() {
  $("cmp-table").innerHTML = compareTable(CMP.a, CMP.b);
}

// ---------------- System
let resChart = null, sysT = null;
const LAT_NAMES = {read_ms: "Read image", preprocess_ms: "Pre-processing", model_ms: "Crown model", nms_ms: "Duplicate removal (NMS)",
  mask_post_ms: "Mask post-processing", flower_ms: "Flower coverage", sift_ms: "SIFT features", match_ms: "Matching one pair"};
const KIND_LABEL = {final: "Final model (student 0.25 + KD + AG1)", yolo26n: "YOLO26n-seg", base: "Base model (YOLO26s-seg)"};
const KIND_SHORT = {final: "Final model", yolo26n: "YOLO26n-seg", base: "Base model"};
// Chỉ ghi lại phần tử khi nội dung đổi: bảng không nháy, ô chọn đang mở không bị dựng lại mỗi 2 giây.
function setHTML(id, html) { const el = $(id); if (el._h === html) return false; el.innerHTML = html; el._h = html; return true; }
function latTable(st) {
  const ks = Object.keys(LAT_NAMES).filter(k => st[k]);
  if (!ks.length) return "<p class='muted'>No measurement yet.</p>";
  return `<table class="tbl"><thead><tr><th>Step</th><th class="n">Median (ms)</th><th class="n" title="95th percentile">p95 (ms)</th><th class="n">Runs</th></tr></thead><tbody>` +
    ks.map(k => `<tr><td>${LAT_NAMES[k]}</td><td class="n">${num(st[k].p50, 1)}</td><td class="n">${num(st[k].p95, 1)}</td><td class="n">${st[k].n}</td></tr>`).join("") + "</tbody></table>";
}
async function showSystem() {
  const tick = async () => {
    if (location.hash.split("/")[0] !== "#system") { clearInterval(sysT); return; }
    const s = await API.get("/api/system");
    const R = s.resources, last = R[R.length - 1] || {};
    const kpi = (v, l, sub) => `<div class="kpi"><b>${v}</b><span>${l}</span>${sub ? `<small title="${esc(sub)}">${esc(sub)}</small>` : ""}</div>`;
    const deg = t => t != null ? `${num(t, 0)} °C` : "– °C";
    setHTML("sys-kpis", kpi(esc(KIND_SHORT[s.model_kind] || s.model_kind), "Model for new flights", s.loaded.map(m => `${m.file} · ${m.provider}`).join("; ") || "not loaded") +
      kpi(`${num(last.cpu, 0)}%<span class="sep">·</span>${deg(last.cpu_temp_c)}`, "CPU use · temperature now",
        last.cpu_temp_c == null ? "temperature not readable on this computer" : "") +
      kpi(`${num(last.ram_used_gb, 1)} <span class="u">/ ${num(last.ram_total_gb, 0)} GB</span>`, "Memory in use") +
      kpi(last.gpu_name ? `${num(last.gpu_util, 0)}%<span class="sep">·</span>${deg(last.gpu_temp_c)}` : "–", "GPU use · temperature now",
        !last.gpu_name ? "no GPU found" : last.gpu_shared_ram ? `${last.gpu_name}, shares the system memory`
          : `${last.gpu_name}, ${num(last.gpu_mem_mb / 1024, 1)} / ${num(last.gpu_mem_total_mb / 1024, 1)} GB`));
    if (setHTML("sys-model", `<div class="row"><select id="sys-kind">${Object.entries(KIND_LABEL).map(([k, v]) => `<option value="${k}" ${k === s.model_kind ? "selected" : ""}>${v}</option>`).join("")}</select>
      <button id="sys-kind-set" class="btn">Use for new flights</button></div>
      <p class="note">Loaded: ${s.loaded.map(m => `${esc(m.file)} on ${esc(m.provider)} (score threshold ${m.conf})`).join("; ") || "none"}</p>`))
      $("sys-kind-set").onclick = async () => { await API.post("/api/system/model", {kind: $("sys-kind").value}); tick(); };
    setHTML("sys-bench", (s.bench_info ? `<p class="note">Last run: ${esc(s.bench_info.model)} on ${esc(s.bench_info.provider)}, ${s.bench_info.runs} runs after 20 warm-up runs.</p>` : "") + latTable(s.latency_bench));
    setHTML("sys-lat", latTable(s.latency_batch));
    setHTML("sys-flights", s.flights.length ? `<table class="tbl dense"><thead><tr><th>Field</th><th>Day</th><th class="n">Images</th><th class="n">Segment + flowers (s)</th><th class="n">SIFT (s)</th><th class="n">Matching (s)</th><th class="n">Placement (s)</th><th class="n">Merge (s)</th><th class="n">Layers (s)</th><th class="n">Total (s)</th><th class="n">Images/s</th></tr></thead><tbody>` +
      s.flights.map(f => `<tr><td>${esc(f.field)}</td><td class="d">${esc(f.date || "–")}</td><td class="n">${f.n_images}</td><td class="n">${num(f.segment_flower_s, 1)}</td><td class="n">${num(f.sift_s, 1)}</td><td class="n">${num(f.match_s, 1)}</td><td class="n">${num(f.place_s, 1)}</td><td class="n">${num(f.merge_s, 1)}</td><td class="n">${num(f.layers_s, 1)}</td><td class="n"><b>${num(f.total_s, 1)}</b></td><td class="n">${f.segment_flower_s ? num(f.n_images / f.segment_flower_s, 2) : "–"}</td></tr>`).join("") + "</tbody></table>" : "<p class='muted'>No flight yet.</p>");
    $("cat-count").textContent = s.catalogue.length;
    setHTML("sys-cat", `<p class="note" style="margin:0 0 10px">An exported model is used only if its mAP@0.5:0.95 on its test field is not more than ${s.margin_map} below the PyTorch model.</p><table class="tbl dense"><thead><tr><th>Model</th><th class="n">Fold</th><th class="n">Parameters</th><th class="n">GFLOPs</th><th class="n">mAP@0.5:0.95 PyTorch / ONNX</th><th class="n">mAP@75 PyTorch / ONNX</th><th class="n">Score threshold</th><th>Trained</th><th>Commit</th><th>SHA-256</th><th>Usable</th></tr></thead><tbody>` +
      s.catalogue.map(m => `<tr><td class="d">${esc(m.label)}</td><td class="n">${m.fold}</td><td class="n">${num(m.params / 1e6, 2)} M</td><td class="n">${num(m.gflops, 2)}</td><td class="n">${num(m.map_pt, 2)} / ${num(m.map_onnx, 2)}</td><td class="n">${num(m.map75_pt, 2)} / ${num(m.map75_onnx, 2)}</td><td class="n">${num(m.score_threshold, 3)}</td><td class="d">${esc((m.train_date || "").slice(0, 10))}</td><td><code>${esc((m.train_commit || "").slice(0, 7))}</code></td><td><code>${esc((m.onnx_sha256 || "").slice(0, 12))}</code></td><td>${m.usable ? '<span class="badge ok">yes</span>' : '<span class="badge bad">no</span>'}</td></tr>`).join("") + "</tbody></table>");
    const t0 = R.length ? R[R.length - 1].t : 0, lab = R.map(r => Math.round(r.t - t0));
    const mk = (id, sets, max) => new Chart($(id), {type: "line", data: {labels: lab, datasets: sets.map(d => ({...d, pointRadius: 0, borderWidth: 1.8, tension: 0.2}))},
      options: {animation: false, maintainAspectRatio: false, interaction: {mode: "index", intersect: false},
        plugins: {legend: {position: "top", align: "end", labels: {boxWidth: 10, boxHeight: 10}}},
        scales: {x: {title: {display: true, text: "seconds"}, ticks: {maxTicksLimit: 8}, grid: {display: false}}, y: {beginAtZero: true, max, grid: {color: "#edf1ec"}}}}});
    const use = [{label: "CPU", data: R.map(r => r.cpu), borderColor: "#2f6b3f"}, {label: "GPU", data: R.map(r => r.gpu_util ?? null), borderColor: "#c2571a"}];
    const mem = [{label: "RAM", data: R.map(r => r.ram_used_gb), borderColor: "#1e64c8"}, {label: "GPU memory", data: R.map(r => r.gpu_mem_mb != null ? r.gpu_mem_mb / 1024 : null), borderColor: "#c2571a"}];
    if (!resChart) resChart = [mk("sys-res", use, 100), mk("sys-mem", mem, undefined)];
    else for (const [c, sets] of [[resChart[0], use], [resChart[1], mem]]) { c.data.labels = lab; c.data.datasets.forEach((d, i) => d.data = sets[i].data); c.update(); }
    const st = await API.get("/api/system/benchmark");
    $("b-state").textContent = st.running ? "running…" : "";
  };
  $("b-run").onclick = async () => {
    try { await API.post("/api/system/benchmark", {kind: $("b-kind").value, fold: +$("b-fold").value, runs: +$("b-runs").value}); $("b-state").textContent = "running…"; }
    catch (e) { $("b-state").textContent = e.message; }
  };
  clearInterval(sysT); tick(); sysT = setInterval(tick, 2000);
}

// ---------------- router
function route() {
  const [page, arg] = (location.hash.slice(1) || "map").split("/");
  if (!PAGE_TITLES[page]) { location.hash = "#map"; return; }
  if (page === "system" && ME.role !== "admin") { location.hash = "#map"; return; }
  document.querySelectorAll(".page").forEach(p => p.classList.toggle("hidden", p.id !== "page-" + page));
  document.querySelectorAll("#nav a").forEach(a => a.classList.toggle("active", a.dataset.page === page));
  document.title = `${PAGE_TITLES[page]} · CoffeeSeg`;
  window.scrollTo(0, 0);
  if (page === "map") showMap(arg);
  else if (page === "upload") { renderFlightTable(); liveCheck(); }
  else if (page === "compare") showCompare();
  else if (page === "system") showSystem();
}
function setNav(collapsed) {
  $("app").classList.toggle("nav-collapsed", collapsed);
  const b = $("nav-toggle"), label = collapsed ? "Expand the menu" : "Collapse the menu";
  b.setAttribute("aria-expanded", collapsed ? "false" : "true"); b.setAttribute("aria-label", label); b.title = label;
  try { localStorage.setItem("cofseg.nav", collapsed ? "collapsed" : "open"); } catch (e) { /* bỏ qua */ }
  setTimeout(() => [fmap, cmpA, cmpB].forEach(m => m && m.map.invalidateSize()), 220);
}
async function boot() {
  try { ME = await API.get("/api/me"); } catch (e) { showLogin(); return; }
  $("login").classList.add("hidden");
  $("app").classList.remove("hidden");
  $("who").textContent = ME.username;
  $("who-role").textContent = ME.role === "admin" ? "Administrator" : "Viewer";
  $("avatar").textContent = (ME.username || "?").slice(0, 1);
  document.querySelectorAll(".admin-only").forEach(a => a.classList.toggle("hidden", ME.role !== "admin"));
  if (!initUpload.done) {
    initUpload(); initStream(); initUpload.done = true;
    let collapsed = false;
    try { collapsed = localStorage.getItem("cofseg.nav") === "collapsed"; } catch (e) { /* bỏ qua */ }
    setNav(collapsed);
    $("nav-toggle").onclick = () => setNav(!$("app").classList.contains("nav-collapsed"));
  }
  route();
}
// Trang đăng nhập: chuyển qua lại giữa đăng nhập và tạo tài khoản.
function showAuthForm(register) {
  $("login-form").classList.toggle("hidden", register);
  $("register-form").classList.toggle("hidden", !register);
  $("login-err").textContent = ""; $("register-err").textContent = "";
  (register ? $("register-form") : $("login-form")).querySelector("input").focus();
}
$("to-register").onclick = e => { e.preventDefault(); showAuthForm(true); };
$("to-login").onclick = e => { e.preventDefault(); showAuthForm(false); };
$("register-form").onsubmit = async e => {
  e.preventDefault();
  const f = e.target, fd = new FormData(f), err = $("register-err");
  if (fd.get("password") !== fd.get("password2")) { err.textContent = "The two passwords differ."; return; }
  const btn = f.querySelector("button[type=submit]");
  btn.disabled = true;
  try {
    await API.post("/api/register", {username: fd.get("username"), password: fd.get("password")});
    err.textContent = ""; f.reset(); showAuthForm(false); boot();
  } catch (x) { err.textContent = x.message; }
  finally { btn.disabled = false; }
};
$("login-form").onsubmit = async e => {
  e.preventDefault();
  const fd = new FormData(e.target);
  try { await API.post("/api/login", {username: fd.get("username"), password: fd.get("password")}); $("login-err").textContent = ""; e.target.reset(); boot(); }
  catch (err) { $("login-err").textContent = err.message; }
};
$("logout").onclick = async () => { await API.post("/api/logout"); location.hash = ""; showLogin(); };
window.addEventListener("hashchange", () => ME && route());
boot();
