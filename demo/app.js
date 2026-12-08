(async function () {
  const res = await fetch("./data.json");
  const DATA = await res.json();

  const fmt = (n, d = 2) => Number(n).toFixed(d);
  const fmtInt = (n) => Number(n).toLocaleString("en-US");

  // Populate top KPIs
  document.getElementById("kpi-total").textContent = fmtInt(DATA.meta.total_n);
  document.getElementById("kpi-splits").textContent =
    `Primary ${fmtInt(DATA.meta.primary_n)} / Holdout ${fmtInt(DATA.meta.holdout_n)}`;
  document.getElementById("kpi-r2").textContent = fmt(DATA.ols.holdout_r2, 4);
  document.getElementById("kpi-r2-sub").textContent =
    `Primary ${fmt(DATA.ols.train_r2, 4)} | RMSE ${fmt(DATA.ols.rmse, 4)}`;

  const defaultRow = DATA.thresholds.find((r) => Math.abs(r.t - 0.35) < 1e-6);
  document.getElementById("kpi-dist").textContent = `${fmt(defaultRow.primary_pct, 2)}%`;
  document.getElementById("kpi-len-gap").textContent =
    `+${fmt(defaultRow.primary_len_dist - defaultRow.primary_len_norm, 1)} chars`;

  // Populate OLS table
  const olsBody = document.getElementById("ols-tbody");
  const rows = [
    ["Intercept", DATA.ols.params.const, DATA.ols.se[0], DATA.ols.t[0], "-"],
    ["Sentiment score", DATA.ols.params.sentiment_score, DATA.ols.se[1], DATA.ols.t[1], fmt(DATA.ols.vif[1], 2)],
    ["Review length", DATA.ols.params.review_length, DATA.ols.se[2], DATA.ols.t[2], fmt(DATA.ols.vif[2], 2)],
    ["Interaction (z)", DATA.ols.params.interaction_z, DATA.ols.se[3], DATA.ols.t[3], fmt(DATA.ols.vif[3], 2)],
  ];
  olsBody.innerHTML = rows
    .map(
      ([name, coef, se, t, vif]) =>
        `<tr><td>${name}</td><td>${fmt(coef, 4)}</td><td>${fmt(se, 4)}</td><td>${fmt(t, 2)}</td><td>${vif}</td></tr>`
    )
    .join("");

  // SVG helper
  const svgEl = (tag, attrs = {}) => {
    const el = document.createElementNS("http://www.w3.org/2000/svg", tag);
    for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, v);
    return el;
  };

  // --- 1. Threshold Explorer ---
  const threshSlider = document.getElementById("thresh-slider");
  const threshReadout = document.getElementById("thresh-readout");
  const threshTbody = document.getElementById("thresh-tbody");
  const threshSvg = document.getElementById("thresh-svg");
  const sampleList = document.getElementById("sample-list");
  const sampleCountNote = document.getElementById("sample-count-note");

  function renderThresholdChart(activeT) {
    threshSvg.innerHTML = "";
    const W = 440, H = 210, ml = 42, mr = 14, mt = 14, mb = 32;
    const pw = W - ml - mr, ph = H - mt - mb;
    const xScale = (t) => ml + ((t - 0.05) / 0.45) * pw;
    const yMax = 14;
    const yScale = (y) => mt + ph - (y / yMax) * ph;

    // Gridlines
    for (let y = 0; y <= yMax; y += 2) {
      const py = yScale(y);
      threshSvg.appendChild(svgEl("line", { x1: ml, x2: W - mr, y1: py, y2: py, stroke: "#ececef", "stroke-width": 1 }));
      const txt = svgEl("text", { x: ml - 6, y: py + 3, "text-anchor": "end", fill: "#71717a", "font-size": 10, "font-family": "monospace" });
      txt.textContent = `${y}%`;
      threshSvg.appendChild(txt);
    }
    for (const t of [0.05, 0.15, 0.25, 0.35, 0.45]) {
      const px = xScale(t);
      const txt = svgEl("text", { x: px, y: H - 10, "text-anchor": "middle", fill: "#71717a", "font-size": 10, "font-family": "monospace" });
      txt.textContent = t.toFixed(2);
      threshSvg.appendChild(txt);
    }

    const pathPrimary = DATA.thresholds.map((d, i) => `${i === 0 ? "M" : "L"}${xScale(d.t).toFixed(1)},${yScale(d.primary_pct).toFixed(1)}`).join(" ");
    const pathHoldout = DATA.thresholds.map((d, i) => `${i === 0 ? "M" : "L"}${xScale(d.t).toFixed(1)},${yScale(d.holdout_pct).toFixed(1)}`).join(" ");

    threshSvg.appendChild(svgEl("path", { d: pathPrimary, fill: "none", stroke: "#800000", "stroke-width": 2 }));
    threshSvg.appendChild(svgEl("path", { d: pathHoldout, fill: "none", stroke: "#2b5b84", "stroke-width": 1.8, "stroke-dasharray": "4,3" }));

    const cur = DATA.thresholds.find((r) => Math.abs(r.t - activeT) < 1e-6) || DATA.thresholds[0];
    const cx = xScale(cur.t);
    threshSvg.appendChild(svgEl("line", { x1: cx, x2: cx, y1: mt, y2: mt + ph, stroke: "#800000", "stroke-width": 1, "stroke-dasharray": "2,2", opacity: 0.7 }));
    threshSvg.appendChild(svgEl("circle", { cx, cy: yScale(cur.primary_pct), r: 4, fill: "#800000" }));
  }

  function updateThreshold() {
    const t = Number(threshSlider.value);
    threshReadout.textContent = `< ${t.toFixed(2)}`;
    const row = DATA.thresholds.find((r) => Math.abs(r.t - t) < 1e-6) || DATA.thresholds[0];
    threshTbody.innerHTML = `
      <tr>
        <td>Primary (n=${fmtInt(DATA.meta.five_star_primary_n)})</td>
        <td>${fmtInt(row.primary_n)}</td>
        <td><strong>${fmt(row.primary_pct, 2)}%</strong></td>
        <td>${fmt(row.primary_len_norm, 1)}</td>
        <td>${fmt(row.primary_len_dist, 1)}</td>
      </tr>
      <tr>
        <td>Holdout (n=${fmtInt(DATA.meta.five_star_holdout_n)})</td>
        <td>${fmtInt(row.holdout_n)}</td>
        <td><strong>${fmt(row.holdout_pct, 2)}%</strong></td>
        <td>${fmt(row.holdout_len_norm, 1)}</td>
        <td>${fmt(row.holdout_len_dist, 1)}</td>
      </tr>
    `;
    renderThresholdChart(t);

    const matching = DATA.samples.filter((s) => s.sentiment < t);
    sampleCountNote.textContent = `Showing ${matching.length} of ${DATA.samples.length} curated 5-star examples below ${t.toFixed(2)} (raw Chinese text + English translation).`;
    sampleList.innerHTML = matching.length
      ? matching
          .map(
            (s) => `
          <div class="sample-card">
            <div class="sample-meta">
              <span>${s.review_id} | ${s.split} | rating=${s.rating} | score=${fmt(s.sentiment, 3)} | ${s.length} chars</span>
              <span class="tag">${s.tag}</span>
            </div>
            <p class="sample-zh">${s.zh}</p>
            <p class="sample-en">${s.en}</p>
          </div>`
          )
          .join("")
      : `<p class="section-note">No curated examples fall below ${t.toFixed(2)}. Move the slider higher to inspect flagged cases.</p>`;
  }

  threshSlider.addEventListener("input", updateThreshold);
  updateThreshold();

  // --- 2. HC3 OLS Length Interaction Simulator ---
  const lenSlider = document.getElementById("len-slider");
  const lenReadout = document.getElementById("len-readout");
  const olsSvg = document.getElementById("ols-svg");
  const deltaSummary = document.getElementById("delta-summary");

  function predictRating(sent, lengthVal) {
    const p = DATA.ols.params;
    const zS = (sent - DATA.meta.sent_mean) / DATA.meta.sent_std;
    const zL = (lengthVal - DATA.meta.len_mean) / DATA.meta.len_std;
    return p.const + p.sentiment_score * sent + p.review_length * lengthVal + p.interaction_z * (zS * zL);
  }

  function renderOlsChart(lengthVal) {
    olsSvg.innerHTML = "";
    const W = 440, H = 220, ml = 42, mr = 14, mt = 14, mb = 32;
    const pw = W - ml - mr, ph = H - mt - mb;
    const xScale = (s) => ml + s * pw;
    const yMin = 2.6, yMax = 4.9;
    const yScale = (y) => mt + ph - ((y - yMin) / (yMax - yMin)) * ph;

    for (const y of [3.0, 3.5, 4.0, 4.5]) {
      const py = yScale(y);
      olsSvg.appendChild(svgEl("line", { x1: ml, x2: W - mr, y1: py, y2: py, stroke: "#ececef", "stroke-width": 1 }));
      const txt = svgEl("text", { x: ml - 6, y: py + 3, "text-anchor": "end", fill: "#71717a", "font-size": 10, "font-family": "monospace" });
      txt.textContent = y.toFixed(1);
      olsSvg.appendChild(txt);
    }
    for (const s of [0.0, 0.25, 0.5, 0.75, 1.0]) {
      const px = xScale(s);
      const txt = svgEl("text", { x: px, y: H - 10, "text-anchor": "middle", fill: "#71717a", "font-size": 10, "font-family": "monospace" });
      txt.textContent = s.toFixed(2);
      olsSvg.appendChild(txt);
    }

    const grid = Array.from({ length: 40 }, (_, i) => 0.04 + (i / 39) * 0.94);
    const baseLen = DATA.meta.len_p25;
    const pBase = grid.map((s, i) => `${i === 0 ? "M" : "L"}${xScale(s).toFixed(1)},${yScale(predictRating(s, baseLen)).toFixed(1)}`).join(" ");
    const pUser = grid.map((s, i) => `${i === 0 ? "M" : "L"}${xScale(s).toFixed(1)},${yScale(predictRating(s, lengthVal)).toFixed(1)}`).join(" ");

    olsSvg.appendChild(svgEl("path", { d: pBase, fill: "none", stroke: "#2b5b84", "stroke-width": 2 }));
    olsSvg.appendChild(svgEl("path", { d: pUser, fill: "none", stroke: "#800000", "stroke-width": 2.2, "stroke-dasharray": "5,3" }));
  }

  function updateLength() {
    const lenVal = Number(lenSlider.value);
    lenReadout.textContent = `${lenVal} chars`;
    renderOlsChart(lenVal);
    const baseLen = DATA.meta.len_p25;
    const dLow = predictRating(0.2, lenVal) - predictRating(0.2, baseLen);
    const dHigh = predictRating(0.9, lenVal) - predictRating(0.9, baseLen);
    deltaSummary.textContent =
      `vs. short baseline (P25 = ${baseLen.toFixed(0)} chars): ${dLow >= 0 ? "+" : ""}${fmt(dLow, 3)} stars at sentiment 0.20, ${dHigh >= 0 ? "+" : ""}${fmt(dHigh, 3)} stars at sentiment 0.90.`;
  }

  lenSlider.addEventListener("input", updateLength);
  updateLength();
})();
