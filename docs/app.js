// Drawing and controls only: every number comes from Python (py/bridge.py).
"use strict";

const PY_FILES = ["waterfill/__init__.py", "waterfill/projection.py", "waterfill/solvers.py",
                  "waterfill/portfolio.py", "bridge.py"];
const V = [[0, 0], [1, 0], [0.5, Math.sqrt(3) / 2]];
const VIEW = { x0: -0.35, x1: 1.35, y0: -0.45, y1: 1.15 };
const COL = { pg: "#1f77b4", fista: "#17becf", fw: "#ff7f0e", afw: "#d62728", md: "#9467bd" };
const NAMES = ["MSFT", "KO", "NVDA"];
let py = null;

// ---------- geometry -------------------------------------------------------
function to2d(x) {  // x with x1+x2+x3 = 1 (any sign) -> picture coordinates
  const s = (x[0] + x[1] + x[2] - 1) / 3;
  const z = x.map(v => v - s);
  return [z[0] * V[0][0] + z[1] * V[1][0] + z[2] * V[2][0],
          z[0] * V[0][1] + z[1] * V[1][1] + z[2] * V[2][1]];
}
function from2d(px, py_) {  // inverse on the plane
  const x3 = py_ / V[2][1];
  const x2 = px - 0.5 * x3;
  return [1 - x2 - x3, x2, x3];
}
function scr(svg, p) {
  const w = +svg.getAttribute("width"), h = +svg.getAttribute("height");
  return [(p[0] - VIEW.x0) / (VIEW.x1 - VIEW.x0) * w, h - (p[1] - VIEW.y0) / (VIEW.y1 - VIEW.y0) * h];
}
function unscr(svg, sx, sy) {
  const w = +svg.getAttribute("width"), h = +svg.getAttribute("height");
  return [VIEW.x0 + sx / w * (VIEW.x1 - VIEW.x0), VIEW.y0 + (h - sy) / h * (VIEW.y1 - VIEW.y0)];
}

// ---------- tiny SVG helper ------------------------------------------------
function el(svg, tag, attrs, text) {
  const e = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const k in attrs) e.setAttribute(k, attrs[k]);
  if (text !== undefined) e.textContent = text;
  svg.appendChild(e);
  return e;
}
function triangle(svg, fill) {
  const pts = V.map(v => scr(svg, v).join(",")).join(" ");
  el(svg, "polygon", { points: pts, fill: fill, stroke: "#333", "stroke-width": 1.4 });
  const off = [[-38, 16], [-10, 16], [8, -4]];
  V.forEach((v, i) => {
    const [x, y] = scr(svg, v);
    el(svg, "text", { x: x + off[i][0], y: y + off[i][1], class: "lbl" }, "100% " + NAMES[i]);
  });
}
function clear(svg) { while (svg.firstChild) svg.removeChild(svg.firstChild); }
function fmt(v, d = 4) { return Number(v).toFixed(d); }

// ---------- section 1: project a point ------------------------------------
let yA = [0.15, -0.35, 1.2];
function drawA() {
  const svg = document.getElementById("planeA"), bars = document.getElementById("barsA");
  const method = document.getElementById("methodA").value;
  const res = JSON.parse(py.globals.get("project_point")(py.toPy(yA), method));
  clear(svg);
  triangle(svg, "#f4f1ea");
  const a = scr(svg, to2d(yA)), b = scr(svg, to2d(res.x));
  el(svg, "line", { x1: a[0], y1: a[1], x2: b[0], y2: b[1], stroke: "#1f77b4", "stroke-dasharray": "4 3", "stroke-width": 1.5 });
  el(svg, "circle", { cx: a[0], cy: a[1], r: 5, fill: "white", stroke: "#1f77b4", "stroke-width": 2 });
  el(svg, "circle", { cx: b[0], cy: b[1], r: 5, fill: "#1f77b4" });
  el(svg, "text", { x: a[0] + 8, y: a[1] - 6, class: "lbl" }, "y");
  el(svg, "text", { x: b[0] + 8, y: b[1] + 14, class: "lbl" }, "projection");

  // water filling bars
  clear(bars);
  const W = 330, H = 330, lo = Math.min(...yA, res.kappa, 0) - 0.3, hi = Math.max(...yA, 1) + 0.2;
  const Y = v => H - 30 - (v - lo) / (hi - lo) * (H - 50);
  yA.forEach((v, i) => {
    const x = 40 + i * 95;
    el(bars, "rect", { x: x, y: Y(v), width: 60, height: Y(lo) - Y(v), fill: "#e6e6e6", stroke: "#666" });
    const w = Math.max(v - res.kappa, 0);
    if (w > 0) {
      el(bars, "rect", { x: x, y: Y(v), width: 60, height: Y(res.kappa) - Y(v), fill: "#6baed6", stroke: "#1f77b4" });
      el(bars, "text", { x: x + 30, y: (Y(v) + Y(res.kappa)) / 2 + 4, "text-anchor": "middle", class: "val" }, fmt(w, 2));
    }
    el(bars, "text", { x: x + 30, y: H - 10, "text-anchor": "middle", class: "lbl" }, "y" + (i + 1) + " = " + fmt(v, 2));
  });
  el(bars, "line", { x1: 20, x2: W - 10, y1: Y(res.kappa), y2: Y(res.kappa), stroke: "#1f77b4", "stroke-width": 2 });
  el(bars, "text", { x: W - 40, y: Y(res.kappa) - 6, class: "lbl", fill: "#1f77b4" }, "κ = " + fmt(res.kappa, 3));

  document.getElementById("outA").textContent =
    `y      = (${yA.map(v => fmt(v, 3)).join(", ")})\n` +
    `p      = (${res.x.map(v => fmt(v, 4)).join(", ")})\n` +
    `sum(p) = ${fmt(res.x.reduce((s, v) => s + v, 0), 10)}\n` +
    `kappa  = ${fmt(res.kappa, 6)}\n` +
    `${res.iterations} iteration(s), converged: ${res.converged}`;
}

// ---------- section 2: stress test ----------------------------------------
const METHODS = [["secant", "secant (original)"], ["bisection", "bisection"], ["illinois", "Illinois"],
                 ["newton", "Newton, one-sided slope"], ["sort", "sorting"], ["pivot", "random pivot"]];
function nB() { return Math.round(Math.pow(10, +document.getElementById("nB").value)); }
function runB() {
  const n = nB(), spread = document.getElementById("spreadB").value, seed = document.getElementById("seedB").value;
  const rows = METHODS.map(([m, label]) => {
    const r = JSON.parse(py.globals.get("stress")(m, n, spread, seed));
    const bad = r.err > 1e-6;
    return `<tr class="${bad ? "bad" : ""}"><td>${label}</td><td>${r.sum.toFixed(6)}</td>` +
      `<td>${r.err.toExponential(1)}</td><td>${r.iterations}</td><td>${r.converged ? "yes" : "no"}</td>` +
      `<td>${r.ms.toFixed(2)}</td></tr>`;
  });
  document.getElementById("tableB").innerHTML =
    "<tr><th>method</th><th>sum of x</th><th>max error vs sorting</th><th>iterations</th><th>reports convergence</th><th>time (ms)</th></tr>" +
    rows.join("");
}

// ---------- section 3: descent --------------------------------------------
let x0C = [0.1, 0.8, 0.1];
let gridPts = null;
const GW = 90, GH = 82;
function makeGrid() {
  const pts = [];
  for (let j = 0; j < GH; j++)
    for (let i = 0; i < GW; i++) {
      const px = VIEW.x0 + (i + 0.5) / GW * (VIEW.x1 - VIEW.x0);
      const pyv = VIEW.y1 - (j + 0.5) / GH * (VIEW.y1 - VIEW.y0);
      pts.push(from2d(px, pyv));
    }
  return pts;
}
function heat(v, vmin, vmax) {  // light grey-blue ramp, darker = lower objective
  const t = Math.pow(Math.min(1, Math.max(0, (v - vmin) / (vmax - vmin))), 0.8);
  const c0 = [120, 165, 215], c1 = [252, 252, 250];
  return c0.map((c, k) => Math.round(c + (c1[k] - c) * t));
}
function drawC() {
  const r0 = +document.getElementById("r0C").value;
  const eta = Math.pow(10, +document.getElementById("etaC").value);
  const step = +document.getElementById("stepC").value;
  const iters = +document.getElementById("iterC").value;
  document.getElementById("r0Val").textContent = (r0 * 100).toFixed(0) + "%";
  document.getElementById("etaVal").textContent = eta.toPrecision(2);
  document.getElementById("stepVal").textContent = step.toFixed(2);
  document.getElementById("iterVal").textContent = iters;
  const which = [...document.querySelectorAll(".checks input:checked")].map(e => e.value);
  if (!gridPts) gridPts = makeGrid();
  const res = JSON.parse(py.globals.get("descent")(r0, eta, step, py.toPy(x0C), iters, py.toPy(which), py.toPy(gridPts)));

  const cv = document.getElementById("heatC"), ctx = cv.getContext("2d");
  const img = ctx.createImageData(GW, GH);
  const g = res.grid, vmin = Math.min(...g), vmax = Math.max(...g);
  g.forEach((v, k) => { const c = heat(v, vmin, vmax); img.data.set([c[0], c[1], c[2], 255], 4 * k); });
  const tmp = document.createElement("canvas"); tmp.width = GW; tmp.height = GH;
  tmp.getContext("2d").putImageData(img, 0, 0);
  ctx.imageSmoothingEnabled = true;
  ctx.drawImage(tmp, 0, 0, cv.width, cv.height);

  const svg = document.getElementById("planeC");
  clear(svg);
  triangle(svg, "rgba(244,241,234,0.55)");
  for (const key of which) {
    const xs = res.runs[key].xs;
    const pts = xs.map(x => scr(svg, to2d(x)).join(",")).join(" ");
    el(svg, "polyline", { points: pts, fill: "none", stroke: COL[key], "stroke-width": 1.6, opacity: 0.95 });
    xs.forEach(x => { const p = scr(svg, to2d(x)); el(svg, "circle", { cx: p[0], cy: p[1], r: 2.2, fill: COL[key] }); });
  }
  const s = scr(svg, to2d(res.xstar));
  el(svg, "text", { x: s[0], y: s[1] + 6, "text-anchor": "middle", class: "star" }, "★");
  const a = scr(svg, to2d(x0C));
  el(svg, "circle", { cx: a[0], cy: a[1], r: 5, fill: "white", stroke: "#333", "stroke-width": 1.5 });

  const names = { pg: "projected gradient", fista: "FISTA", fw: "Frank-Wolfe", afw: "away-step FW", md: "mirror descent" };
  let txt = `optimum  x* = (${res.xstar.map(v => fmt(v, 3)).join(", ")})\n` +
    `step = ${res.tau.toPrecision(3)}   (limit 2/lambda = ${res.tau_limit.toPrecision(3)})\n\n` +
    `relative gap 1e-6 reached at iteration:\n`;
  for (const key of which) {
    const r = res.runs[key];
    txt += `  ${names[key].padEnd(20)} ${r.hit === null ? "not within " + iters : r.hit}\n`;
  }
  document.getElementById("outC").textContent = txt;
}

// ---------- boot -----------------------------------------------------------
async function boot() {
  const status = document.getElementById("status");
  try {
    py = await loadPyodide();
    await py.loadPackage("numpy");
    py.FS.mkdirTree("/home/pyodide/waterfill");
    for (const f of PY_FILES.concat(["../demo_problem.json"])) {
      const resp = await fetch("py/" + f);
      if (!resp.ok) throw new Error("could not fetch py/" + f + " (" + resp.status + ")");
      const txt = await resp.text();
      py.FS.writeFile("/home/pyodide/" + f.replace("../", ""), txt);
    }
    py.runPython("import importlib, sys; sys.path.insert(0, '/home/pyodide'); from bridge import *");
    status.textContent = "Python is ready.";
    status.classList.add("ok");
  } catch (e) {
    status.textContent = "Could not start Pyodide: " + e;
    return;
  }
  const svgA = document.getElementById("planeA");
  svgA.addEventListener("click", ev => {
    const r = svgA.getBoundingClientRect();
    const p = unscr(svgA, ev.clientX - r.left, ev.clientY - r.top);
    yA = from2d(p[0], p[1]);
    drawA();
  });
  document.getElementById("methodA").addEventListener("change", drawA);
  const nInput = document.getElementById("nB");
  const showN = () => { document.getElementById("nVal").textContent = nB().toLocaleString("en-US"); };
  nInput.addEventListener("input", showN); showN();
  document.getElementById("runB").addEventListener("click", runB);
  const svgC = document.getElementById("planeC");
  svgC.addEventListener("click", ev => {
    const r = svgC.getBoundingClientRect();
    const p = unscr(svgC, ev.clientX - r.left, ev.clientY - r.top);
    const x = from2d(p[0], p[1]);
    if (Math.min(...x) < 0) return;  // start inside the simplex
    x0C = x;
    drawC();
  });
  for (const id of ["r0C", "etaC", "stepC", "iterC"]) document.getElementById(id).addEventListener("change", drawC);
  document.querySelectorAll(".checks input").forEach(e => e.addEventListener("change", drawC));
  drawA(); runB(); drawC();
}
boot();
