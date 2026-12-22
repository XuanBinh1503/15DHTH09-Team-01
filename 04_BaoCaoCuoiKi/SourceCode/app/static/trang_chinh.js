"use strict";
const WX = {
  cloudy: ["☁️", "Trời nhiều mây", "Mây xám/trắng phủ rộng, ánh sáng dịu và khá đồng đều."],
  foggy: ["🌫️", "Trời sương mù", "Cảnh nhòe, ít chi tiết, độ tương phản thấp."],
  rainy: ["🌧️", "Trời mưa", "Tông xám tối, ánh sáng yếu, có vệt hoặc giọt nước."],
  shine: ["☀️", "Trời nắng", "Sáng, tương phản gắt, bầu trời xanh hoặc chói."],
  sunrise: ["🌅", "Bình minh / hoàng hôn", "Tông cam–đỏ ấm quanh chân trời."]};
const CLS = Object.keys(WX);
const pct = x => (x * 100).toLocaleString("vi-VN", { maximumFractionDigits: 1 }) + "%";

const EXTRA = {
  "gioi-thieu"() {
    main.innerHTML = `<section class="hero"><h2>Nhìn ảnh, đoán trời</h2>
      <p>Tải một bức ảnh ngoài trời lên (hoặc chọn ảnh có sẵn), hệ thống sẽ cho biết đó là trời nắng, mưa, sương mù, nhiều mây hay bình minh, kèm tỷ lệ % của từng loại và lý do.</p>
      <a href="#phan-tich">Thử phân tích ảnh →</a></section>` +
      `<div class="grid">${CLS.map(c => card(`<div class="wx" aria-hidden="true">${WX[c][0]}</div><b>${WX[c][1]}</b><p class="note">${WX[c][2]}</p>`)).join("")}</div>` +
      card(`<b>Cách hoạt động</b><ol><li>Ảnh được thu nhỏ về 64×64 điểm ảnh.</li><li>Tính màu sắc, độ sáng, độ tương phản, mật độ chi tiết và nén bằng PCA xuống 50 chiều.</li><li>Bộ phân loại (hồi quy logistic) tính % cho 5 loại thời tiết; app cho thấy đặc điểm nào góp nhiều nhất và những ảnh giống nhất trong tập dữ liệu.</li></ol>
      <p class="note">Bộ phân loại huấn luyện trên 1.200 ảnh, đúng khoảng ${pct(D.acc)} trên 300 ảnh kiểm tra. Hệ thống dựa trên màu và hình dạng tổng thể, không thật sự "nhìn thấy" mây hay giọt mưa, nên mây/sương/mưa dễ bị nhầm với nhau.</p>`);
  },
  "phan-tich"() {
    main.innerHTML = `<h2>Phân tích ảnh</h2><p class="sub">Tải ảnh từ máy hoặc chọn một ảnh có sẵn (lấy từ tập kiểm tra, không dùng khi huấn luyện).</p>
      <div class="grid">${card(`<label class="drop" id="drop"><input type="file" id="file" accept="image/*"><b>Chọn ảnh từ máy</b><br><span class="note">hoặc kéo thả ảnh vào đây (JPG, PNG, WEBP)</span></label>`)}
      ${card(`<b>Ảnh có sẵn</b><div class="tabs" id="gt" role="group" aria-label="Loại ảnh có sẵn"></div><div class="thumbs" id="th"></div>`)}</div>
      <div id="out" aria-live="polite"></div>`;
    const out = $("#out");
    const run = (promise, src) => { out.innerHTML = card("Đang phân tích…"); promise.then(r => r.json()).then(r => r.error ? out.innerHTML = card(`<p class="warn">${r.error}</p>`) : show(r, src))
      .catch(() => out.innerHTML = card('<p class="warn">Lỗi kết nối tới server.</p>')); };
    const up = file => file && run(fetch("/api/analyze", { method: "POST", body: file }), URL.createObjectURL(file));
    $("#file").onchange = e => up(e.target.files[0]);
    const drop = $("#drop");
    drop.ondragover = e => { e.preventDefault(); drop.classList.add("on"); }; drop.ondragleave = () => drop.classList.remove("on");
    drop.ondrop = e => { e.preventDefault(); drop.classList.remove("on"); up(e.dataTransfer.files[0]); };
    fetch("/api/samples").then(r => r.json()).then(list => {
      const gt = $("#gt"), th = $("#th");
      const fill = c => { [...gt.children].forEach(b => b.setAttribute("aria-pressed", b.dataset.c === c));
        th.innerHTML = ""; list.filter(n => n.startsWith(c + "_")).forEach(n => { const b = document.createElement("button");
          b.setAttribute("aria-label", "Ảnh mẫu " + WX[c][1]); b.innerHTML = `<img src="/static/samples/${n}" alt="">`;
          b.onclick = () => run(fetch("/api/sample/" + n), "/static/samples/" + n); th.append(b); }); };
      CLS.forEach(c => { const b = document.createElement("button"); b.dataset.c = c; b.textContent = WX[c][0] + " " + WX[c][1].replace("Trời ", ""); b.onclick = () => fill(c); gt.append(b); });
      fill("shine");
    });
    function show(r, src) {
      const [ic, name] = WX[r.top], sorted = CLS.slice().sort((a, b) => r.probs[b] - r.probs[a]);
      const sure = r.probs[r.top] >= 0.5;
      const why = r.reasons.map(x => `<li><b>${x.name}</b> của ảnh là ${f(x.value, 2)}; trung bình nhóm "${WX[r.top][1]}" là ${f(x.top_mean, 2)}, nhóm "${WX[r.second][1]}" là ${f(x.sec_mean, 2)}.</li>`).join("");
      out.innerHTML = `<div class="res">${card(`<img class="pv" src="${src}" alt="Ảnh đang phân tích">`)}
        ${card(`<h3 style="margin:0"><span class="wx" aria-hidden="true">${ic}</span> ${name} · ${pct(r.probs[r.top])}</h3>
          <p class="${sure ? "note" : "warn"}">${sure ? "Kết quả khá rõ." : `Chưa chắc chắn: "${WX[r.second][1]}" cũng có khả năng (${pct(r.probs[r.second])}).`}</p>
          ${sorted.map(c => `<div class="bar ${c === r.top ? "top" : ""}"><span>${WX[c][0]} ${WX[c][1].replace("Trời ", "")}</span><i><b style="width:${r.probs[c] * 100}%"></b></i><span>${pct(r.probs[c])}</span></div>`).join("")}`)}</div>` +
        card(`<b>Vì sao là "${name}"?</b><p class="note">Ba đặc điểm của ảnh góp nhiều nhất để chọn "${WX[r.top][1]}" thay vì "${WX[r.second][1]}":</p><ul>${why}</ul>
          <p class="note">Ngoài ra, hình dạng tổng thể (PCA) ${r.pca_contrib >= 0 ? "cũng ủng hộ" : "lại nghiêng về phía"} kết quả này.</p>`) +
        card(`<b>Thông số của ảnh so với trung bình từng nhóm</b><div style="overflow-x:auto"><table><thead><tr><th>Đặc điểm</th><th>Ảnh này</th>${CLS.map(c => `<th>${WX[c][0]}</th>`).join("")}</tr></thead><tbody>
          ${r.stats.map(s => `<tr><td>${s.name}</td><td><b>${f(s.value, 2)}</b></td>${s.means.map(v => `<td>${f(v, 2)}</td>`).join("")}</tr>`).join("")}</tbody></table></div>`) +
        card(`<b>6 ảnh giống nhất trong tập dữ liệu</b><div class="nn">${r.neighbors.map(n => `<figure><span role="img" aria-label="Ảnh ${WX[n.cls][1]}" style="background-size:3840px 3648px;background-position:-${(n.idx % 40) * 96}px -${Math.floor(n.idx / 40) * 96}px"></span>${WX[n.cls][0]} ${WX[n.cls][1].replace("Trời ", "")}</figure>`).join("")}</div>`);
      out.scrollIntoView({ behavior: "smooth" });
    }
  },
};
