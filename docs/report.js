(() => {
  "use strict";
  const byId = id => document.getElementById(id);
  const node = (kind, text = "") => {
    const element = document.createElement(kind);
    element.textContent = text;
    return element;
  };
  const fmt = n => n.toLocaleString("en-US", {maximumFractionDigits: 2});
  const percent = fraction => (fraction * 100).toFixed(1) + "%";
  const score = value => value.toFixed(3);
  const tags = {
    software: "Software", durability: "Durability", connectivity: "Connectivity",
    comfort: "Comfort", sound_mic: "Sound or mic", sensor_clicks: "Sensor or clicks",
    switches: "Switches", lighting: "Lighting", value: "Value", support: "Support",
    other: "Other", no_complaint: "No complaint"
  };
  const models = {qwen: "Qwen3 4B", gemini: "Gemini", student: "TF-IDF + logistic regression"};
  const stages = {
    metadata_rows: "Electronics metadata rows", products: "Matching products",
    review_rows: "Electronics reviews", joined: "Reviews of matching products",
    valid: "Valid review fields", long_enough: "Sufficient length",
    unique_text: "Unique reviews", english: "Filtered English reviews"
  };
  function addRow(table, label, ...values) {
    const tr = node("tr");
    const heading = node("th", label);
    heading.scope = "row";
    tr.append(heading, ...values.map(v => node("td", v)));
    byId(table).append(tr);
  }
  function options(id, values) {
    for (const [value, label] of values) byId(id).add(new Option(label, value));
  }
  function bar(chart, label, count, total) {
    const row = node("div");
    row.className = "bar";
    const rail = node("div");
    rail.className = "rail";
    const fill = node("i");
    fill.style.width = percent(count / total);
    rail.append(fill);
    row.title = fmt(count) + " of " + fmt(total) + " reviews";
    row.append(node("span", label), rail, node("b", percent(count / total)));
    byId(chart).append(row);
  }
  const data = window.GearSignal;
  if (!data) {
    byId("status").textContent = "Report data unavailable";
    return;
  }
  const {counts, groups, results, minimum, tagger} = data;
  const available = Object.keys(results);
  const missing = Object.keys(models).filter(k => !available.includes(k));
  byId("minimum").textContent = fmt(minimum);
  if (groups.length) {
    byId("status").textContent = "Full corpus tagged with " + models[tagger];
    byId("status").className = "complete";
  } else if (available.length) {
    byId("status").textContent = "Benchmark available · Trends pending";
  } else if (counts.english !== undefined) {
    byId("status").textContent = "Data filtered · Benchmark pending";
  } else if (counts.products !== undefined) {
    byId("status").textContent = "Catalog filtered · Review processing pending";
  }
  const total = groups[0]?.n ?? counts.english;
  if (total !== undefined) {
    byId("overview").firstElementChild.replaceChildren(node("dt", "Filtered reviews"), node("dd", fmt(total)));
  } else if (counts.products !== undefined) {
    byId("overview").firstElementChild.replaceChildren(node("dt", "Matched products"), node("dd", fmt(counts.products)));
  }
  if (available.length) byId("overview").lastElementChild.firstElementChild.textContent = "Held-out reviews";
  for (const [step, name] of Object.entries(stages)) {
    if (counts[step] !== undefined) {
      byId("funnel").hidden = false;
      addRow("stages", name, fmt(counts[step]));
    }
  }

  if (groups.length) {
    byId("filters").hidden = false;
    byId("trend-info").textContent = "Explore " + fmt(total) + " filtered reviews tagged by " +
      models[tagger] + ". Both charts use the selected brand and product.";
    const unique = key => [...new Set(groups.map(row => row[key]).filter(Boolean))].sort();
    const products = {keyboard: "Keyboards", mouse: "Mice", headset: "Headsets"};
    options("brand", [["", "All brands"], ...unique("brand").map(v => [v, v])]);
    options("product", [["", "All products"], ...unique("product_type").map(v => [v, products[v]])]);
    options("year", [["", "All years"], ...unique("year").reverse().map(v => [v, v])]);
    options("theme", [["", "Any complaint"], ...Object.entries(tags)]);
    function draw() {
      const brand = byId("brand").value || null;
      const product = byId("product").value || null;
      const year = Number(byId("year").value) || null;
      const theme = byId("theme").value;
      const slice = groups.filter(g => g.brand === brand && g.product_type === product);
      const selected = slice.find(g => g.year === year);
      byId("ranking").replaceChildren();
      byId("annual").replaceChildren();
      const suppressed = "No group meets the minimum of " + fmt(minimum) + " reviews.";
      if (selected) {
        const n = selected.n;
        byId("base").textContent = fmt(n) + " reviews · " +
          percent(1 - selected.counts.no_complaint / n) + " with at least one complaint.";
        const ranking = Object.entries(selected.counts)
          .filter(([key]) => key !== "no_complaint")
          .sort((a, b) => b[1] - a[1]);
        for (const [key, count] of ranking) bar("ranking", tags[key], count, n);
      } else {
        byId("base").textContent = suppressed;
      }
      for (const row of slice.filter(g => g.year).reverse()) {
        const hits = theme ? row.counts[theme] : row.n - row.counts.no_complaint;
        bar("annual", row.year + " · n=" + fmt(row.n), hits, row.n);
      }
      if (!byId("annual").childElementCount) byId("annual").append(node("p", suppressed));
    }
    for (const id of ["brand", "product", "theme", "year"]) byId(id).onchange = draw;
    draw();
  }
  if (!available.length) return;
  byId("benchmark").hidden = false;
  byId("bench-info").textContent = "Each reported classifier was scored on the same 200 held-out reviews.";
  if (missing.length) {
    byId("missing").textContent = "Awaiting complete predictions for " + missing.map(k => models[k]).join(" and ") + ".";
  }
  for (const key of available) {
    const result = results[key];
    const m = result.metrics;
    const cost = m.cost_per_10000_usd;
    addRow("comparison", models[key], score(result.micro_f1), score(result.macro_f1),
      fmt(m.reviews_per_minute), cost === null ? "Local" : "$" + cost.toFixed(3));
    const usage = node("p", (m.model || models[key]) + " · " + fmt(m.count) + " reviews timed");
    if (m.input_tokens !== undefined) {
      usage.append(" · " + fmt(m.input_tokens) + " input tokens · " + fmt(m.output_tokens) + " output tokens");
    }
    if (m.price_source) {
      const link = node("a", "API rates on " + m.price_date);
      link.href = m.price_source;
      usage.append(" · Estimate uses ", link);
    }
    byId("usage").append(usage);
  }
  options("model", available.map(k => [k, models[k]]));
  function showScores() {
    byId("scores").replaceChildren();
    const scores = results[byId("model").value].per_theme;
    for (const [tag, s] of Object.entries(scores)) {
      addRow("scores", tags[tag], score(s.precision), score(s.recall), score(s.f1),
        s.support, s.fp ?? "—", s.fn ?? "—");
    }
  }
  byId("model").onchange = showScores;
  showScores();
})();
