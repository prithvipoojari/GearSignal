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
  const signed = value => (value < 0 ? "−" : "+") + Math.abs(value).toFixed(4);
  const tags = {
    software: "Software", durability: "Durability", connectivity: "Connectivity",
    comfort: "Comfort", sound_mic: "Sound or mic", sensor_clicks: "Sensor or clicks",
    switches: "Switches", lighting: "Lighting", value: "Value", support: "Support",
    other: "Other", no_complaint: "No complaint"
  };
  const models = {qwen: "Qwen3 4B", gemini: "Gemini", student: "TF-IDF student"};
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
  function interval(label, result) {
    const [low, high] = result.micro_f1_95ci;
    const row = node("div");
    row.className = "interval";
    const track = node("div");
    track.className = "scale";
    track.setAttribute("aria-hidden", "true");
    const range = node("i");
    range.style.left = percent(low);
    range.style.width = percent(high - low);
    const point = node("b");
    point.style.left = percent(result.micro_f1);
    track.append(range, point);
    const values = score(result.micro_f1) + " (" + score(low) + "–" + score(high) + ")";
    row.append(node("span", label), track, node("span", values));
    byId("intervals").append(row);
  }
  function showAudit(audit, results) {
    const {count, practice_excluded, against_reference, against_human, labels_per_review} = audit;
    const gap = audit.differences.qwen_minus_student;
    const [low, high] = gap.micro_f1_95ci;
    const uncertain = low <= 0 && high >= 0;
    byId("audit-protocol").textContent = "One reviewer labeled " + fmt(count) +
      " test reviews in a fixed order without seeing the original references or model predictions. " +
      "The audit excluded " + fmt(practice_excluded) + " practice reviews. No audit labels went into training or tuning.";
    byId("full-n").textContent = "All " + fmt(results.qwen.count);
    for (const label of document.querySelectorAll(".subset-n")) label.textContent = "Same " + fmt(count);
    for (const key of ["qwen", "student"]) {
      addRow("audit-scores", models[key], score(results[key].micro_f1),
        score(against_reference[key].micro_f1), score(against_human[key].micro_f1));
      interval(models[key], against_human[key]);
    }
    interval("Original references", against_human.reference);
    byId("gap-estimate").textContent = signed(gap.micro_f1);
    byId("gap-bounds").textContent = "95% CI " + signed(low) + " to " + signed(high);
    byId("gap-meaning").textContent = uncertain
      ? "The interval includes zero. The audit cannot establish a clear lead for either model."
      : "The interval excludes zero. The difference favors " + (low > 0 ? "Qwen" : "the student") + " in this audit.";
    const matches = Math.round(against_human.reference.exact_match * count);
    const density = key => labels_per_review[key].toFixed(2);
    byId("agreement").textContent = "The reviewer and original references agreed on every label in " +
      fmt(matches) + " of " + fmt(count) + " reviews (" + percent(against_human.reference.exact_match) +
      "). The reviewer assigned " + density("human") + " labels per review on average, compared with " +
      density("reference") + " for the references, " + density("qwen") + " for Qwen and " +
      density("student") + " for the student.";
    byId("resampling").textContent = "The paired bootstrap drew " + fmt(audit.resamples) +
      " samples with replacement (seed " + audit.seed + "). Each draw used the same reviews for both models " +
      "and the original references. The intervals reflect variation across reviews in this subset. " +
      "With one reviewer, they cannot capture disagreement between people.";
    for (const id of ["audit", "audit-nav", "audit-link"]) byId(id).hidden = false;
    return uncertain;
  }
  function showActions(groups, tagger, results) {
    const headsets = groups.find(g => !g.brand && !g.year && g.product_type === "headset");
    const student = results.student?.per_theme.connectivity;
    const qwen = results.qwen?.per_theme.connectivity;
    if (!headsets || student?.fp == null || student.fn == null || qwen?.fp == null || qwen.fn == null) return;
    const label = models[tagger];
    byId("wear-test").textContent = label + " flagged durability in " + fmt(groups[0].counts.durability) +
      " of " + fmt(groups[0].n) + " reviews. Check those reports against returns, then cycle-test parts that " +
      "show repeated wear, such as headset hinges or mouse switches.";
    byId("connection-test").textContent = "Among " + fmt(headsets.n) + " headset reviews, " + label +
      " tagged connectivity in " + percent(headsets.counts.connectivity / headsets.n) + " and software in " +
      percent(headsets.counts.software / headsets.n) + ". Repeat pairing and wake tests with the companion app " +
      "on and off across firmware versions.";
    byId("triage-test").textContent = "On the reference test, the student missed " + student.fn +
      " connectivity tags and added " + student.fp + " extra. Qwen missed " + qwen.fn + " and added " +
      qwen.fp + ". Pilot the student for queue sorting. Have people check flagged cases and sample unflagged ones.";
    byId("actions").hidden = false;
  }
  const data = window.GearSignal;
  if (!data) {
    byId("status").textContent = "Report data unavailable";
    return;
  }
  const {counts, groups, results, minimum, tagger, audit} = data;
  const available = Object.keys(results);
  const missing = Object.keys(models).filter(k => !available.includes(k));
  const hasAudit = audit && results.qwen && results.student;
  const uncertain = hasAudit && showAudit(audit, results);
  byId("minimum").textContent = fmt(minimum);
  if (groups.length) {
    const all = groups[0];
    const [top, hits] = Object.entries(all.counts)
      .filter(([key]) => key !== "no_complaint").sort((a, b) => b[1] - a[1])[0];
    const speed = results.student?.metrics.reviews_per_minute / results.qwen?.metrics.reviews_per_minute;
    const summary = [models[tagger] + " flagged " + tags[top].toLowerCase() +
      " most often, in " + percent(hits / all.n) + " of reviews."];
    if (speed >= 2 && Number.isFinite(speed)) {
      summary.push("On the test batch, a CPU classifier trained on Qwen’s labels processed " +
        speed.toFixed(1) + "× as many reviews per minute as Qwen.");
    }
    if (uncertain) summary.push("A blind human audit found no clear winner on F1.");
    byId("finding").textContent = summary.join(" ");
    byId("status").textContent = counts.products ? fmt(counts.products) + " products · 5 brands · 3 device types"
      : "Full corpus tagged with " + models[tagger];
    byId("status").className = "complete";
    const stats = byId("overview").children;
    stats[1].replaceChildren(node("dt", "Any complaint"), node("dd", percent(1 - all.counts.no_complaint / all.n)));
    if (hasAudit) {
      stats[2].replaceChildren(node("dt", "Reference test"), node("dd", fmt(results.qwen.count)));
      stats[3].replaceChildren(node("dt", "Blind human audit"), node("dd", fmt(audit.count)));
    }
    showActions(groups, tagger, results);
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
  if (available.length && !(hasAudit && groups.length)) {
    byId("overview").lastElementChild.firstElementChild.textContent = "Held-out reviews";
  }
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
    byId("missing").textContent = "No measured results for " + missing.map(k => models[k]).join(" and ") + " in this report.";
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
