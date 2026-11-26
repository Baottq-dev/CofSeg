// Bản đồ một lần bay trên Leaflet ở hệ toạ độ phẳng (L.CRS.Simple): 1 đơn vị = 1 m của mặt bằng.
// Leaflet đặt lat hướng lên, mặt bằng đặt y hướng xuống như ảnh, nên điểm (x, y) vẽ ở [-y, x].
// Lớp chính là đa giác từng tán, tô theo mức độ phủ hoa của chính tán đó.
class FieldMap {
  constructor(el, opts = {}) {
    this.map = L.map(el, {crs: L.CRS.Simple, minZoom: -3, maxZoom: 7.5, zoomSnap: 0.25, preferCanvas: true, attributionControl: false});
    this.map.createPane("mosaicPane").style.zIndex = 150;   // ảnh ghép thu nhỏ nằm dưới các ô nhiều tầng (tilePane 200)
    this.groups = {crowns: L.layerGroup(), rel: L.layerGroup(), foot: L.layerGroup()};
    this.onTree = opts.onTree || null;
    this.fid = null;
    this.data = {};
    this.state = {crowns: true, rel: false, foot: false};
    if (opts.legend !== false) {
      this.legend = L.control({position: "bottomright"});
      // Chú giải thu gọn được; trạng thái mở/đóng nhớ trong trình duyệt của người xem.
      this.legend.onAdd = () => {
        const d = L.DomUtil.create("div", "map-legend");
        d.innerHTML = `<button type="button" class="lg-toggle" aria-label="Show or hide the legend">Legend<span class="chev"></span></button><div class="lg-body"></div>`;
        let closed = window.innerWidth < 980;
        try { const v = localStorage.getItem("cofseg.legend"); if (v) closed = v === "closed"; } catch (e) { /* không có bộ nhớ trình duyệt */ }
        d.classList.toggle("collapsed", closed);
        d.querySelector(".lg-toggle").onclick = () => {
          d.classList.toggle("collapsed");
          try { localStorage.setItem("cofseg.legend", d.classList.contains("collapsed") ? "closed" : "open"); } catch (e) { /* bỏ qua */ }
        };
        L.DomEvent.disableClickPropagation(d); L.DomEvent.disableScrollPropagation(d);
        return d;
      };
      this.legend.addTo(this.map);
    }
  }
  async load(fid) {
    this.fid = fid;
    this.map.eachLayer(l => this.map.removeLayer(l));
    Object.values(this.groups).forEach(g => g.clearLayers());
    const meta = await API.get(`/api/flights/${fid}/layer/meta`);
    const W = meta.mosaic_px[0] * meta.px_m, H = meta.mosaic_px[1] * meta.px_m;
    this.bounds = [[-H, 0], [0, W]];
    // Ảnh ghép thu nhỏ hiện ngay; khi có các ô nhiều tầng thì ô phủ lên trên, nét tới độ phân giải gần ảnh gốc.
    L.imageOverlay(`/api/flights/${fid}/mosaic.jpg?v=${meta.mosaic_v || 0}`, this.bounds, {pane: "mosaicPane"}).addTo(this.map);
    if (meta.tiles) {
      L.tileLayer(`/api/flights/${fid}/tiles/{z}/{x}/{y}.jpg?v=${meta.tiles.v}`, {tileSize: meta.tiles.tile, noWrap: true,
        bounds: this.bounds, minNativeZoom: meta.tiles.z_min, maxNativeZoom: meta.tiles.z_max, maxZoom: 8, keepBuffer: 2}).addTo(this.map);
      // maxZoom 8 vì lớp ô làm tròn mức phóng 7,5 thành 8; bản đồ vẫn chặn ở 7,5.
    }
    this.cover = L.imageOverlay(`/api/flights/${fid}/cover.png`, this.bounds, {opacity: 1});
    this.map.fitBounds(this.bounds, {padding: [16, 16]});
    const [trees, crowns, foot] = await Promise.all(["trees", "crowns", "footprints"].map(n => API.get(`/api/flights/${fid}/layer/${n}`)));
    this.data = {trees, crowns, foot};
    this.render();
  }
  clear() {
    this.fid = null; this.data = {}; this.cover = null;
    this.map.eachLayer(l => this.map.removeLayer(l));
    Object.values(this.groups).forEach(g => g.clearLayers());
  }
  set(k, v) { this.state[k] = v; this.render(); }
  render() {
    const s = this.state, d = this.data;
    if (this.legend) {
      const html = legendHTML(s), box = this.legend.getContainer();
      box.querySelector(".lg-body").innerHTML = html;
      box.classList.toggle("none", !html);
    }
    if (!this.fid || !d.trees) return;
    Object.values(this.groups).forEach(g => { g.clearLayers(); this.map.removeLayer(g); });
    if (this.cover) this.map.removeLayer(this.cover);
    // Viền ảnh gốc vẽ dưới các tán để không che chỗ bấm vào tán.
    if (s.foot) {
      for (const f of d.foot) {
        L.polygon(f.quad.map(p => [-p[1], p[0]]), {color: "#ffffff", weight: 1.5, opacity: 0.95, fill: false})
          .bindTooltip(esc(f.name), {sticky: true}).addTo(this.groups.foot);
      }
      this.groups.foot.addTo(this.map);
    }
    if (s.rel) this.cover.addTo(this.map);
    if (s.crowns) {
      for (const c of d.crowns) {
        const p = L.polygon(c.poly.map(q => [-q[1], q[0]]), {color: "#ffffff", weight: 1, opacity: 0.9,
          fillColor: LEVELS[c.level].color, fillOpacity: 0.55})
          .bindTooltip(`Tree ${c.id}: flower coverage ${pct(c.coverage)} (${LEVELS[c.level].name.toLowerCase()}), seen in ${c.n_images} image${c.n_images === 1 ? "" : "s"}`, {sticky: true});
        if (this.onTree) p.on("click", () => this.onTree(this.fid, c.id));
        p.addTo(this.groups.crowns);
      }
      this.groups.crowns.addTo(this.map);
    }
    if (s.rel) {
      const relCol = n => n <= 1 ? "#e07b39" : n === 2 ? "#e9c46a" : "#2a9d8f";
      for (const t of d.trees) {
        L.circleMarker([-t.y, t.x], {radius: 3.5, color: "#ffffff", weight: 0.8, fillColor: relCol(t.n_images), fillOpacity: 1})
          .bindTooltip(`Seen in ${t.n_images} image${t.n_images === 1 ? "" : "s"}`).addTo(this.groups.rel);
      }
      this.groups.rel.addTo(this.map);
    }
  }
  invalidate() { setTimeout(() => this.map.invalidateSize(), 50); }
}

async function openTree(fid, tid) {
  const r = await API.get(`/api/flights/${fid}/trees/${tid}`);
  const t = r.tree;
  modal(`Tree ${t.id}`, `<p>Flower coverage ${pct(t.coverage)} (${LEVELS[t.level].name.toLowerCase()}), mean of ${t.n_images} observation${t.n_images === 1 ? "" : "s"}.</p>
  <div class="obs-grid">${r.observations.map(o => `<figure><img loading="lazy" src="/api/flights/${fid}/obs/${o.obs_id}.jpg" alt="original image with the crown outlined">
  <figcaption>${esc(o.image)}: coverage in this image ${pct(o.coverage)}${o.cut ? ", crown cut by the image border" : ""}</figcaption></figure>`).join("")}</div>`, true);
}

// ---------- tóm tắt một lần bay (bảng bên của trang Bản đồ)
function flightHead(f) {
  const s = f.summary || {}, nm = flightName(f);
  const pills = [`${f.n_images} ${isFrames(f) ? "frames" : "images"}`, SOURCES[f.source] || f.source, f.model,
    (s.estimator || f.estimator) === "otsu" ? "Otsu per crown" : "fixed HSV thresholds"].filter(Boolean);
  const fieldTxt = `Field ${f.field === "new" ? "(new)" : f.field}`;
  return `<h2>${esc(nm || fieldTxt)} <span class="muted">· ${esc(nm ? `${fieldTxt} · ` : "")}${esc(flightWhen(f))}</span></h2>` +
    `<div class="meta">${pills.map(p => `<span class="pill">${esc(p)}</span>`).join("")}</div>`;
}
function qualityHTML(q) {
  return `<table class="kv">
  <tr><td>Images in the largest piece</td><td class="v">${q.largest_piece} / ${q.images}</td></tr>
  <tr><td>Pieces (images not joined form their own piece)</td><td class="v">${q.pieces}</td></tr>
  <tr><td>Area imaged, share of the outline</td><td class="v">${num(q.pct_imaged_of_hull, 1)}%</td></tr></table>`;
}
let PANEL_TAB = "sum";
function summaryHTML(f) {
  const s = f.summary;
  if (!s) return `<div class="panel-head">${flightHead(f)}</div><div class="panel-sec"><p class="muted">No result yet.</p></div>`;
  const tab = (k, label) => `<button type="button" role="tab" data-tab="${k}" class="${PANEL_TAB === k ? "active" : ""}">${label}</button>`;
  const pane = (k, html) => `<div class="pane${PANEL_TAB === k ? "" : " hidden"}" data-pane="${k}">${html}</div>`;
  return `<div class="panel-head">${flightHead(f)}</div>
  <div class="tabs" role="tablist">${tab("sum", "Summary")}${tab("quality", "Stitching quality")}</div>
  ${pane("sum", `<div class="panel-sec"><div class="kpis">
    <div class="kpi"><b>${num(s.n_trees)}</b><span>Estimated number of trees</span></div>
    <div class="kpi"><b>${pct(s.coverage_mean)}</b><span>Mean flower coverage of the trees</span></div>
    <div class="kpi"><b>${pct(s.coverage_median)}</b><span>Median flower coverage</span></div>
    <div class="kpi"><b>${num(s.cv, 2)}</b><span>Uniformity (CV between trees)</span></div></div></div>
  <div class="panel-sec"><h3>Share of trees at each flowering level</h3><div class="chart-box sm"><canvas class="lvchart"></canvas></div></div>`)}
  ${pane("quality", `<div class="panel-sec">${qualityHTML(s.quality)}</div>`)}`;
}
function bindTabs(root) {
  root.querySelectorAll(".tabs button").forEach(b => b.onclick = () => {
    PANEL_TAB = b.dataset.tab;
    root.querySelectorAll(".tabs button").forEach(x => x.classList.toggle("active", x === b));
    root.querySelectorAll(".pane").forEach(x => x.classList.toggle("hidden", x.dataset.pane !== PANEL_TAB));
  });
}
function levelChart(canvas, s) {
  if (!canvas || !s) return null;
  return new Chart(canvas, {type: "bar", data: {labels: LEVELS.map(l => l.name), datasets: [{data: s.level_pct,
    backgroundColor: LEVELS.map(l => l.color), borderRadius: 4, barThickness: 14}]},
    options: {indexAxis: "y", animation: false, maintainAspectRatio: false,
      plugins: {legend: {display: false}, tooltip: {callbacks: {label: c => c.raw.toFixed(1) + "% of trees"}}},
      scales: {x: {beginAtZero: true, max: 100, ticks: {callback: v => v + "%"}, grid: {color: "#edf1ec"}}, y: {grid: {display: false}}}}});
}
