"use strict";
const $ = (s, r = document) => r.querySelector(s);
const main = $("#main");
const TECH = [
  ["tong-quan", "1. Tổng quan"], ["eda", "2. Khám phá dữ liệu"], ["baseline", "3. Baseline & quét K"],
  ["pca", "4. PCA"], ["pca-kmeans", "5. PCA + K-Means"], ["tran-chieu", "6. Trần chiều & eigenvector"]];
let D = null;
const css = v => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
const f = (x, d = 4) => Number(x).toLocaleString("vi-VN", { maximumFractionDigits: d });

function plot(el, data, layout = {}) {
  if (!window.Plotly) { el.innerHTML = '<p class="warn">Thiếu plotly.min.js - xem README_APP.md.</p>'; return; }
  const lay = Object.assign({ margin: { t: 36, r: 20, b: 48, l: 56 }, paper_bgcolor: "rgba(0,0,0,0)", plot_bgcolor: "rgba(0,0,0,0)",
    font: { color: css("--tx") }, legend: { orientation: "h", y: -0.25 } }, layout);
  Plotly.newPlot(el, data, lay, { responsive: true, displaylogo: false });
}
const card = (html, cls = "") => `<section class="card ${cls}">${html}</section>`;
const head = (t, s) => `<h2>${t}</h2><p class="sub">${s}</p>`;
const fig = (src, alt) => `<img class="fig" src="/static/img/${src}" alt="${alt}">`;
const mean = a => a.reduce((x, y) => x + y, 0) / a.length;
const std = a => { const m = mean(a); return Math.sqrt(a.reduce((s, v) => s + (v - m) ** 2, 0) / (a.length - 1)); };

const views = Object.assign({},EXTRA,{
  "tong-quan"() {
    const kpi = (b, s) => card(`<div class="kpi"><b>${b}</b><span>${s}</span></div>`);
    main.innerHTML = head("Nhìn ảnh đoán trời", "Giảm chiều PCA và phân cụm K-Means trên 1.500 ảnh thời tiết 64×64") +
      `<div class="grid">${kpi("1.500", "ảnh, 5 lớp")}${kpi("12.288", "chiều/ảnh (64×64×3)")}${kpi("≈ 50", "chiều PCA giữ ~90% phương sai")}${kpi("≈ 0,20", "ARI K-Means (thô và PCA)")}</div>` +
      card(`<b>Kết luận chính</b><p>PCA giảm 12.288 → 50 chiều, đưa thời gian K-Means từ ~6,6 s xuống ~0,04 s, nhưng ARI/NMI gần như không đổi. Lớp <i>cloudy</i>, <i>foggy</i>, <i>rainy</i> chồng lấn mạnh; <i>sunrise</i> tách rõ nhất.</p><p class="note">Số liệu tổng hợp từ các thí nghiệm PCA, K-Means và mô hình đối chứng trên 1.500 ảnh; xem chi tiết ở các mục bên trái.</p>`);
  },
  eda() {
    const names = ["1_phan_bo_lop", "2_cuong_do_sang", "3_histogram_rgb", "4_anh_mau_5_lop", "5_tuong_quan_kenh_mau", "6_boxplot_do_sang"];
    const t = ["Phân bố 5 lớp", "Cường độ sáng", "Histogram RGB", "Ảnh mẫu 5 lớp", "Tương quan kênh màu R–B", "Boxplot độ lệch chuẩn độ sáng"];
    main.innerHTML = head("Khám phá dữ liệu (EDA)", "6 biểu đồ mô tả bộ dữ liệu; lớp foggy và cloudy chồng lấp gần đường R≈B") +
      `<div class="grid">${names.map((n, i) => card(`<b>${t[i]}</b>${fig(n + ".png", t[i])}`)).join("")}</div>`;
  },
  baseline() {
    main.innerHTML = head("Mô hình đối chứng và quét K", "ARI/NMI trung bình ± độ lệch chuẩn qua 3 seed; quét K trên không gian ảnh thô") +
      card('<div id="p1" class="plot"></div><p class="note">Logistic Regression có giám sát, đánh giá trên tập kiểm tra (~300 ảnh) nên chỉ là mốc tham chiếu.</p>') +
      card('<div id="p2" class="plot"></div><p class="note">Silhouette cao nhất ở K=2 nên K=5 được chọn theo số lớp thực, không theo Silhouette.</p>');
    const order = ["Random", "KMeans_Raw", "KMeans_Manual", "Logistic_Reg"];
    const g = (m, k) => D.baseline.filter(r => r.Model === m).map(r => r[k]);
    plot($("#p1"), ["ARI", "NMI"].map(k => ({ type: "bar", name: k, x: order, y: order.map(m => mean(g(m, k))),
      error_y: { type: "data", array: order.map(m => std(g(m, k))), visible: true } })), { barmode: "group", title: "ARI và NMI theo mô hình" });
    const K = D.quet_k.map(r => r.K);
    plot($("#p2"), [{ x: K, y: D.quet_k.map(r => r.Inertia), name: "Inertia", mode: "lines+markers" },
      { x: K, y: D.quet_k.map(r => r.Silhouette), name: "Silhouette", yaxis: "y2", mode: "lines+markers" }],
      { title: "Quét K (ảnh thô)", xaxis: { title: "K" }, yaxis: { title: "Inertia" }, yaxis2: { title: "Silhouette", overlaying: "y", side: "right" } });
  },
  pca() {
    main.innerHTML = head("PCA qua ma trận Gram", "Phương sai tích lũy, phổ giá trị kỳ dị và ảnh dựng ngược") +
      card('<div id="p1" class="plot"></div><div id="cap" class="note"></div>') + card('<div id="p2" class="plot"></div>') +
      card(`<b>Ảnh gốc và ảnh dựng ngược (k = 10, 50, 200)</b>${fig("dung_nguoc_anh.png", "Ảnh gốc và ảnh dựng ngược từ 10, 50, 200 thành phần")}`);
    const c = D.pca.cum, x = c.map((_, i) => i + 1);
    plot($("#p1"), [{ x, y: c.map(v => v * 100), mode: "lines", name: "Tích lũy (%)" }],
      { title: "Phương sai tích lũy", xaxis: { title: "Số thành phần" }, yaxis: { title: "%" },
        shapes: [{ type: "line", x0: 0, x1: 200, y0: 90, y1: 90, line: { dash: "dot" } }] });
    $("#cap").textContent = `PC1: ${f(D.pca.pc_var[0] * 100, 1)}% · 50 TP: ${f(c[49] * 100, 1)}% · 200 TP: ${f(c[199] * 100, 1)}%`;
    plot($("#p2"), [{ x: D.pca.sv.map((_, i) => i + 1), y: D.pca.sv, mode: "lines+markers", name: "σ" }],
      { title: "100 giá trị kỳ dị đầu tiên", xaxis: { title: "Chỉ số" }, yaxis: { title: "σ", type: "log" } });
  },
  "pca-kmeans"() {
    main.innerHTML = head("PCA + K-Means theo số chiều k", "K=5, n_init=10, trung bình 3 seed") +
      card('<div id="p1" class="plot"></div>') + card('<div id="p2" class="plot"></div>') +
      card('<div style="overflow-x:auto"><table><thead><tr><th>k</th><th>ARI</th><th>NMI</th><th>Silhouette</th><th>Thời gian (s)</th></tr></thead><tbody>' +
        D.quet_k_pca.map(r => `<tr><td>${r.K_PCA}</td><td>${f(r.ARI)}</td><td>${f(r.NMI)}</td><td>${f(r.Silhouette)}</td><td>${f(r.Time_s)}</td></tr>`).join("") + "</tbody></table></div>");
    const k = D.quet_k_pca.map(r => r.K_PCA);
    plot($("#p1"), [{ x: k, y: D.quet_k_pca.map(r => r.ARI), name: "ARI", mode: "lines+markers" },
      { x: k, y: D.quet_k_pca.map(r => r.NMI), name: "NMI", mode: "lines+markers" },
      { x: k, y: D.quet_k_pca.map(r => r.Silhouette), name: "Silhouette", mode: "lines+markers" }],
      { title: "Chất lượng phân cụm theo k", xaxis: { title: "k (log)", type: "log" }, yaxis: { range: [0, 0.4] } });
    plot($("#p2"), [{ type: "bar", x: k.map(String), y: D.quet_k_pca.map(r => r.Time_s), name: "Thời gian" }],
      { title: "Thời gian gom cụm (s)", xaxis: { title: "k", type: "category" } });
  },
  "tran-chieu"() {
    main.innerHTML = head("Trần số chiều, eigenvector và ma trận nhầm lẫn", "Màn đặc thù: hạng ma trận so với trần min(n−1, p)") +
      card('<b>Đồng hồ trần số chiều</b><div class="tabs" role="group" aria-label="Tỷ lệ dữ liệu" id="tabs"></div><div id="gauge" class="plot"></div><p id="gcap" class="note"></p>') +
      card('<b>12 thành phần chính (eigenvector)</b><p class="note">Chọn một thành phần để xem 9 ảnh có tọa độ chiếu lớn nhất.</p><div class="pcs" id="pcs"></div><div id="pcview"></div>') +
      card('<b>Ma trận nhầm lẫn</b><div class="tabs" role="group" aria-label="Mô hình" id="ctabs"></div><div id="cm" class="plot" style="height:420px"></div><p id="cmcap" class="note"></p>');
    const tabs = $("#tabs");
    D.hang.forEach((r, i) => { const b = document.createElement("button"); b.textContent = r.Ty_le; b.onclick = () => gauge(i); tabs.append(b); });
    function gauge(i) {
      [...tabs.children].forEach((b, j) => b.setAttribute("aria-pressed", i === j));
      const r = D.hang[i], cap = r.Tran_ly_thuyet, real = r.Hang_thuc_te;
      plot($("#gauge"), [{ type: "indicator", mode: "gauge+number+delta", value: real, delta: { reference: cap },
        title: { text: `n = ${f(r["So_mau(n)"], 0)} ảnh` }, gauge: { axis: { range: [0, cap] },
        threshold: { value: cap, line: { width: 4 } }, bar: { color: css("--ac") } } }], { margin: { t: 60, b: 10, l: 30, r: 30 } });
      $("#gcap").textContent = `Hạng thực tế ${f(real, 0)} / trần lý thuyết ${f(cap, 0)} (thấp hơn ${cap - real}); p = ${f(D.p, 0)} chiều. Hạng thấp hơn trần chưa đủ để kết luận có ảnh trùng lặp.`;
    }
    gauge(D.hang.length - 1);
    const pcs = $("#pcs");
    for (let i = 1; i <= 12; i++) {
      const b = document.createElement("button");
      b.setAttribute("aria-label", `Thành phần ${i}, ${f(D.pca.pc_var[i - 1] * 100, 1)}% phương sai`);
      b.innerHTML = `<img src="/static/img/pc${String(i).padStart(2, "0")}.png" alt=""><small>PC${i} · ${f(D.pca.pc_var[i - 1] * 100, 1)}%</small>`;
      b.onclick = () => { [...pcs.children].forEach(x => x.setAttribute("aria-pressed", x === b));
        $("#pcview").innerHTML = fig(`luoi_pc${i}.png`, `9 ảnh có tọa độ chiếu lớn nhất trên PC${i}`); };
      pcs.append(b);
    }
    pcs.children[0].click();
    const C = D.confusion, ct = $("#ctabs");
    [["lr", "Logistic Regression"], ["km", "PCA k=50 + K-Means"]].forEach(([key, lab]) => {
      const b = document.createElement("button"); b.textContent = lab; b.onclick = () => cm(key); ct.append(b); });
    function cm(key) {
      [...ct.children].forEach((b, j) => b.setAttribute("aria-pressed", (j === 0) === (key === "lr")));
      const m = C[key], z = m.z, xl = key === "lr" ? C.classes.map(c => "dự đoán: " + c) : z[0].map((_, j) => "Cụm " + j);
      plot($("#cm"), [{ type: "heatmap", z, x: xl, y: C.classes, colorscale: "Blues", text: z.map(r => r.map(String)), texttemplate: "%{text}",
        hovertemplate: "Thực tế %{y}<br>%{x}: %{z} ảnh<extra></extra>" }],
        { title: m.title, yaxis: { autorange: "reversed", title: "Nhãn thực tế" }, margin: { t: 50, l: 80, b: 70, r: 20 } });
      $("#cmcap").textContent = key === "lr" ? "Đúng 212/300 (70,7%). Cloudy khó nhất: 23/50 (46%)."
        : "Không dùng nhãn khi huấn luyện nên cột là số cụm, không phải lớp dự đoán. Sunrise dồn vào cụm 0 (206/350); cloudy bị chia ra 4 cụm.";
    }
    cm("lr");
  },
});

function route(first) {
  const all = ["gioi-thieu", "phan-tich", ...TECH.map(t => t[0])];
  const id = all.includes(location.hash.slice(1)) ? location.hash.slice(1) : "gioi-thieu";
  document.querySelectorAll("nav a").forEach(a => a.dataset.id === id ? a.setAttribute("aria-current", "page") : a.removeAttribute("aria-current"));
  if (TECH.some(t => t[0] === id)) $("nav details").open = true;
  views[id](); if (first !== true) { main.focus(); window.scrollTo(0, 0); }
}
const link = ([id, t]) => `<a href="#${id}" data-id="${id}">${t}</a>`;
$("nav").innerHTML = [["gioi-thieu", "Trang chủ"], ["phan-tich", "Phân tích ảnh"]].map(link).join("") +
  `<details><summary>Chi tiết kỹ thuật (6 màn)</summary>${TECH.map(link).join("")}</details>`;
fetch("/api/data").then(r => r.json()).then(d => { D = d; route(true); addEventListener("hashchange", () => route()); })
  .catch(() => { main.innerHTML = '<p class="warn">Không tải được dữ liệu. Hãy chạy: python main.py</p>'; });
