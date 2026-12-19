const $ = (id) => document.getElementById(id);
let selected,
  library = [],
  token;
function element(tag, parent, text, cls) {
  const n = document.createElement(tag);
  if (text !== undefined) n.textContent = text;
  if (cls) n.className = cls;
  parent.append(n);
  return n;
}
function terrain() {
  const c = $("terrain"),
    w = c.clientWidth,
    h = c.clientHeight;
  if (!w) return;
  c.width = w * 2;
  c.height = h * 2;
  const ctx = c.getContext("2d");
  ctx.scale(2, 2);
  const grad = ctx.createLinearGradient(0.35 * w, 0, w, 0);
  grad.addColorStop(0, "#34796200");
  grad.addColorStop(0.38, "#3479626e");
  grad.addColorStop(1, "#205943b0");
  ctx.fillStyle = "#e6c279";
  ctx.beginPath();
  ctx.arc(w * 0.807, h * 0.31, Math.min(h * 0.19, w * 0.074), 0, 7);
  ctx.fill();
  ctx.strokeStyle = grad;
  ctx.lineWidth = 0.94;
  for (let i = 0; i < 60; i++) {
    ctx.beginPath();
    for (let x = 0.34 * w; x <= w; x += 1) {
      const u = x / w,
        v = i / 59,
        k = u + v * 0.115;
      const peak = (center, width) => Math.exp(-(((k - center) / width) ** 2));
      const y =
        h *
        (0.79 +
          v * 0.32 -
          (1 - v * 0.62) *
            (0.38 * peak(0.665, 0.1) +
              0.5 * peak(0.971, 0.105) +
              0.15 * peak(0.84, 0.064) +
              0.023 * Math.sin(66 * k + v * 4) +
              0.011 * Math.cos(129 * k)));
      ctx.lineTo(x, y);
    }
    ctx.stroke();
  }
}
function show(id, title) {
  document
    .querySelectorAll("main>section")
    .forEach((n) => (n.hidden = n.id !== id));
  $("crumb").textContent = title;
  $("error").textContent = "";
  window.scrollTo(0, 0);
  if (id === "home") terrain();
}
async function api(url, data) {
  const headers = { "X-Studio": "1" };
  if (typeof data === "string") headers["Content-Type"] = "application/json";
  const res = await fetch(url, {
    headers,
    method: data !== undefined ? "POST" : "GET",
    body: data,
  });
  const out = await res.json();
  if (!res.ok)
    throw Error(
      typeof out.detail === "string"
        ? out.detail
        : "Check the supplied fields.",
    );
  return out;
}
function fail(e) {
  $("error").textContent = e.message || String(e);
}
window.onunhandledrejection = (e) => fail(e.reason);
function renderLibrary() {
  for (const id of ["history", "list"]) {
    const area = $(id);
    area.replaceChildren();
    for (const s of library
      .filter(
        (s) =>
          id === "history" ||
          s.question.toLowerCase().includes($("filter").value.toLowerCase()),
      )
      .slice(0, id === "history" ? 12 : 100)) {
      const b = element("button", area, s.question, id === "list" ? "box" : "");
      b.onclick = () => openRun(s.id);
      if (id === "list")
        element("div", b, s.count + " rounds · " + s.status, "label");
    }
    if (!area.children.length)
      element("p", area, library.length ? "No matches" : "No saved runs yet");
  }
}
async function recent() {
  library = await api("/runs");
  renderLibrary();
}
$("filter").oninput = renderLibrary;
$("library").onclick = () => {
  show("shelf", "Research library");
  recent();
};
$("new").onclick = () => {
  form.reset();
  $("file").onchange();
  plan();
  show("home", "New investigation");
  $("question").focus();
};
$("lab").onclick = () => show("stats", "Analysis lab");
$("help").onclick = () => document.querySelector("dialog").showModal();
$("close").onclick = () => document.querySelector("dialog").close();
$("options").onclick = () => ($("settings").hidden = !$("settings").hidden);
$("file").onchange = () =>
  ($("filename").textContent =
    $("file").files[0]?.name.slice(0, 22) || "PDF or review");
document.querySelectorAll(".cards button").forEach(
  (b) =>
    (b.onclick = () => {
      $("question").value = b.querySelector("span").nextSibling.textContent.replace(/\s+/g, " ").trim();
      $("question").focus();
    }),
);
const form = $("research");
function plan() {
  const r = form.elements.rounds.value,
    w = form.elements.width.value;
  $("plan").textContent =
    r +
    " rounds  ·  Up to " +
    r * w +
    " papers  ·  Methods, replication and novelty review";
}
form.oninput = plan;
form.onsubmit = (e) => {
  e.preventDefault();
  start();
};
$("more").onclick = () => {
  const q = prompt("Follow-up search terms", selected.next_query);
  if (q?.trim()) start(selected, q);
};
$("refresh").onclick = () => start(selected, "", true);
async function start(run, redirect, refresh) {
  if (token) {
    show("busy", "Research in progress");
    return;
  }
  const data = new FormData(form);
  const question = run?.question || $("question").value.trim();
  if (!question) return fail(Error("Enter a question."));
  data.set("question", question);
  if (run) {
    data.set("resume", run.id);
    data.set("redirect", redirect);
    data.set("refresh", refresh);
    data.set("rounds", "1");
  } else if ($("file").files.length) data.set("paper", $("file").files[0]);
  $("current").textContent = question;
  $("message").textContent = "Starting…";
  show("busy", "Research in progress");
  try {
    token = (await api("/jobs", data)).token;
    sessionStorage.job = token;
    await poll();
  } catch (e) {
    show("home", "New investigation");
    fail(e);
  }
}
async function poll() {
  while (token) {
    const job = await api("/jobs/" + token);
    $("message").textContent = job.message;
    if (job.finished) {
      token = null;
      sessionStorage.removeItem("job");
      if (job.error) throw Error(job.error);
      await recent();
      await openRun(job.run);
      return;
    }
    await new Promise((r) => setTimeout(r, 900));
  }
}
$("cancel").onclick = async () => {
  if (token) await api("/jobs/" + token + "/cancel", new FormData());
};
function network(area, s) {
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("viewBox", "0 0 760 440");
  area.append(svg);
  const edges = s.edges.filter((e) => !["READ","SCREENED"].includes(e[1])).slice(0,s.study?14:90);
  const nodes = [...new Set(edges.flatMap(([a, r, b]) => [a, b]))];
  if (!nodes.length) {
    svg.remove();
    element("p", area, "No links in this run.");
    return;
  }
  const detail = element(
    "div",
    area,
    "Select a node to inspect its connections.",
    "box",
  );
  function draw(tag, attrs) {
    const n = document.createElementNS(svg.namespaceURI, tag);
    for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v);
    svg.append(n);
    return n;
  }
  const pos = {};
  nodes.forEach((n, i) => {
    const t = (i * 2 * Math.PI) / nodes.length;
    pos[n] = [380 + 325 * Math.cos(t), 220 + 185 * Math.sin(t)];
  });
  for (const [a, r, b] of edges)
    draw("line", {
      x1: pos[a][0],
      y1: pos[a][1],
      x2: pos[b][0],
      y2: pos[b][1],
      stroke: r === "POSSIBLE_CONFLICT" ? "#c65436" : "#a1bcb0",
      "stroke-width": 2,
    });
  function label(n) {
    return (
      s.documents[n]?.title ||
      s.claims[n.split("/").pop()]?.claim ||
      n.replace("concept:", "")
    );
  }
  nodes.forEach((n, i) => {
    const [x, y] = pos[n],
      doc = s.documents[n],
      concept = n.startsWith("concept:");
    const node = draw("circle", {
      cx: x,
      cy: y,
      r: 16,
      fill: doc ? "#144338" : concept ? "#759f8e" : "#b37729",
      tabindex: 0,
      role: "button",
      "aria-label": label(n),
      cursor: "pointer",
    });
    node.onclick = () => {
      detail.textContent = label(n);
      for (const [a, r, b] of edges.filter((e) => e.includes(n)))
        element("p", detail, label(a) + " → " + r + " → " + label(b));
    };
    node.onkeydown = (e) => {
      if (e.key === "Enter") node.onclick();
    };
    draw("text", {
      x,
      y: y + 4,
      fill: "white",
      "text-anchor": "middle",
      "font-size": 11,
      "pointer-events": "none",
    }).textContent = doc
      ? "D" + (i + 1)
      : concept
        ? "T" + (i + 1)
        : n.split("/").pop();
  });
  element(
    "p",
    area,
    "D · Document    T · Topic    C · Claim    Red · Possible conflict. A subset is displayed. Export for all links.",
  );
}
async function openRun(id) {
  const data = await api("/runs/" + id),
    s = (selected = data.state);
  $("runid").textContent = "Run ID · " + s.id;
  show("results", "Investigation");
  $("title").textContent = s.question;
  $("more").hidden=$("refresh").hidden=Boolean(s.study);
  const failures=s.rounds.reduce((n,r)=>n+r.errors.length,0);
  $("status").textContent = s.status+(failures?" · "+failures+" issues in review log":"");
  $("save").href = "/runs/" + id + "/export";
  $("metrics").replaceChildren();
  for (const [label, count] of Object.entries({
    Rounds: s.rounds.length,
    Sources: Object.keys(s.documents).length,
    Findings: Object.keys(s.claims).length,
    Rejected: s.rounds.reduce((a, r) => a + r.rejected.length, 0),
  })) {
    const m = element("div", $("metrics"));
    element("strong", m, count);
    m.append(label);
  }
  const area = $("view"),
    tabs = $("tabs");
  tabs.replaceChildren();
  const box = () => element("div", area, undefined, "box");
  const views = {
    Findings() {
      if(s.study){
        const meta=box(),study=s.study;
        element("div",meta,"Strict study · "+study.model_screened+" screened · "+study.deep_review.length+" reviewed in depth · "+study.full_text+" full texts","label");
        element("h3",meta,"Screening distribution");
        for(const [code,label] of Object.entries(study.labels)){
          const count=study.categories[code]||0;
          const line=element("div",meta);
          element("span",line,code+" · "+label+" · "+count);
          const bar=element("progress",line);bar.max=study.model_screened;bar.value=count;
        }
        element("p",meta,"These are model predictions. The selected subset is ranked and may be unrepresentative.");
        if(s.summary)element("p",meta,s.summary+" ["+s.highlights.join(", ")+"]");
        element("p",meta,"Summary review · "+s.summary_review.reason);
      }
      if (!Object.keys(s.claims).length)
        element(
          "p",
          box(),
          "No findings passed review. See Review log for retrieval and model errors.",
        );
      for (const [key, item] of Object.entries(s.claims)) {
        const b = box(),
          d = s.documents[item.source];
        element("div", b, key + " · " + item.heading, "label");
        element("h3", b, item.claim);
        if(item.claim !== item.quote)element("blockquote", b, item.quote);
        const fold = element("details", b);
        element("summary", fold, d.title);
        element(
          "p",
          fold,
          d.sections[item.section][1].slice(
            Math.max(0, item.offset - 300),
            item.offset + item.quote.length + 300,
          ),
        );
        element("p", fold, "Reviewer · " + item.review);
      }
    },
    Sources() {
      const search=element("input",area);
      search.placeholder="Filter titles and DOIs";
      const results=element("div",area);
      let limit=20;
      function render(){
      results.replaceChildren();
      const docs=Object.values(s.documents).filter(d=>(d.title+" "+(d.doi||"")).toLowerCase().includes(search.value.toLowerCase()));
      element("p",results,docs.length+" sources");
      for (const d of docs.slice(0,limit)) {
        const b = element("div",results,undefined,"box");
        if(d.screening){
          element("p",b,"Class "+d.screening.label+" · "+d.screening.tokens+" input tokens · "+d.doi);
          const top=element("details",b);
          element("summary",top,"Retrieved excerpts");
          for(const row of d.retrieval)element("blockquote",top,row.text);
        }
        element("div",b,[
            d.source,
            d.year,
            d.flagged
              ? "Flagged"
              : d.full_text
                ? "Full text"
                : d.sections[0]?.[0],
          ]
            .filter(Boolean)
            .join(" · "),
          "label",
        );
        element("h3", b, d.title);
        element("p", b, d.abstract);
        if (/^https:\/\//i.test(d.url)) {
          const a = element("a", b, "Open source →");
          a.href = d.url;
          a.target = "_blank";
          a.rel = "noreferrer";
        }
        for (const [page, note] of Object.entries(d.visual_notes || {}))
          element(
            "p",
            b,
            page + " · Unverified visual interpretation · " + note,
          );
      }
      if(docs.length>limit)element("button",results,"Show more").onclick=()=>{limit+=20;render()};
      }
      search.oninput=()=>{limit=20;render()};
      render();
    },
    Graph() {
      network(area, s);
    },
    "Review log"() {
      for (const r of s.rounds) {
        const b = box();
        element("h3", b, r.query);
        element(
          "p",
          b,
          r.found +
            " candidates · " +
            (r.new_sources || []).length +
            " newly read · " +
            r.excluded.length +
            " flagged",
        );
        element("p", b, "Gap assessment · " + (r.gap || "Unavailable"));
        for (const [role, note] of Object.entries(r.reviews || {})) {
          element("strong", b, role + " · " + note.ids.join(", "));
          element("p", b, note.note);
          if (note.search)
            element("button", b, "Search: " + note.search).onclick = () =>
              start(s, note.search);
        }
        for (const msg of [...r.errors, ...r.rejected.map((x) => x.reason)])
          element("p", b, msg);
      }
    },
    Report() {
      element("pre", box(), data.report);
    },
  };
  for (const [name, render] of Object.entries(views)) {
    const b = element("button", tabs, name);
    b.onclick = () => {
      for (const t of tabs.children) t.className = "";
      b.className = "active";
      area.replaceChildren();
      render();
    };
  }
  tabs.firstChild.click();
}
$("calc").onsubmit = async (e) => {
  e.preventDefault();
  $("output").replaceChildren();
  $("error").textContent = "";
  const rows = $("rows")
    .value.trim()
    .split(/\r?\n/)
    .map((line) => {
      const fields = line.split(",").map((v) => v.trim());
      if (fields.length !== 3 || fields.some((v) => !v))
        throw Error("Expected study, effect, standard error.");
      return {
        study: fields[0],
        effect: Number(fields[1]),
        se: Number(fields[2]),
      };
    });
  const r = await api(
    "/replicate",
    JSON.stringify({
      rows,
      reported: Number($("reference").value),
      tolerance: Number($("tol").value),
    }),
  );
  const b = element("div", $("output"), undefined, "box");
  element(
    "h3",
    b,
    r.within_tolerance ? "Within tolerance" : "Outside tolerance",
  );
  element(
    "p",
    b,
    "Estimate " +
      r.estimate.toPrecision(5) +
      " · 95% CI " +
      r.ci95.map((v) => v.toPrecision(4)).join(" to ") +
      " · I² " +
      r.I_squared_percent.toFixed(1) +
      "%",
  );
  element("p", b, r.method + ". Small samples can yield unreliable intervals.");
  for (const row of r.leave_one_out)
    element(
      "p",
      b,
      "Omitting " + row.omitted + " → " + row.estimate.toPrecision(5),
    );
  const a = element("a", b, "Download calculation ↓");
  a.download = "analysis.json";
  a.href =
    "data:application/json;charset=utf-8," +
    encodeURIComponent(JSON.stringify(r, null, 2));
};
window.onresize = terrain;
terrain();
plan();
recent();
if (sessionStorage.job) {
  token = sessionStorage.job;
  show("busy", "Research in progress");
  poll().catch((e) => {
    sessionStorage.removeItem("job");
    token = null;
    show("home", "New investigation");
    fail(e);
  });
}
