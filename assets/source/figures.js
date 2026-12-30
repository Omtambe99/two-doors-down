// Draws every chart and diagram in this repository. Open figures.html in a browser to see them
// (figures.html#dark for the dark versions). The numbers are in data.js.
const D = window.DATA;
const el = (id) => document.getElementById(id);

// An enamel house-number plate. state: "solid" | "outline" | "gone" (only the screw holes are left)
function plate(num, { h = 52, state = "solid", w } = {}) {
  const digits = String(num ?? "").length;
  const W = w ?? Math.round(h * (digits > 2 ? 1.75 : 1.42)), r = h * 0.11, k = h * 0.085, s = h * 0.036, sx = h * 0.17;
  const holes = (c) => [[sx, sx], [W - sx, sx], [sx, h - sx], [W - sx, h - sx]].map(([x, y]) => `<circle cx="${x}" cy="${y}" r="${s}" fill="${c}"/>`).join("");
  if (state === "gone") return `<svg class="pl" width="${W}" height="${h}" viewBox="0 0 ${W} ${h}">${holes("var(--hole)")}</svg>`;
  const solid = state === "solid";
  return `<svg class="pl" width="${W}" height="${h}" viewBox="0 0 ${W} ${h}">
    <rect x="${solid ? 0 : 1}" y="${solid ? 0 : 1}" width="${solid ? W : W - 2}" height="${solid ? h : h - 2}" rx="${r}" fill="${solid ? "var(--enamel)" : "none"}" stroke="${solid ? "none" : "var(--mute)"}" stroke-width="2"/>
    ${solid ? `<rect x="${k}" y="${k}" width="${W - 2 * k}" height="${h - 2 * k}" rx="${r * 0.6}" fill="none" stroke="var(--enamel-ink)" stroke-width="${Math.max(1.4, h * 0.03)}"/>` : ""}
    <text x="${W / 2}" y="${h * 0.7}" text-anchor="middle" font-size="${h * 0.58}" font-weight="600" fill="${solid ? "var(--enamel-ink)" : "var(--ink2)"}">${num}</text></svg>`;
}

// The street sign that heads the README
function sign(W, H, title, line, { ts = 53, ls = 23 } = {}) {
  const r = 14, k = 9;
  return `<svg class="sign" width="${W}" height="${H}" viewBox="0 0 ${W} ${H}">
    <rect width="${W}" height="${H}" rx="${r}" fill="#1f4fa3"/>
    <rect x="${k}" y="${k}" width="${W - 2 * k}" height="${H - 2 * k}" rx="${r - 5}" fill="none" stroke="#fff" stroke-width="3"/>
    ${[[26, 26], [W - 26, 26], [26, H - 26], [W - 26, H - 26]].map(([x, y]) => `<circle cx="${x}" cy="${y}" r="4" fill="#fff"/>`).join("")}
    <text x="${W / 2}" y="${H / 2 + ts * 0.12}" text-anchor="middle" font-size="${ts}" font-weight="600" fill="#fff">${title}</text>
    <text x="${W / 2}" y="${H / 2 + ts * 0.12 + ls * 1.75}" text-anchor="middle" font-size="${ls}" fill="#dfe8f7">${line}</text></svg>`;
}

const RECORDS = [
  { hn: 16, nm: "Kaveri Traders", ad: "16 Mill Road, Pune", same: false, why: "two doors down" },
  { hn: 14, nm: "KAVERI TRADRES PVT LTD", ad: "14 MILL RD, PUNE", same: true, why: "a typo, capitals, short forms" },
  { hn: 14, nm: '<span class="indic">कावेरी ट्रेडर्स</span>', ad: "14 Mill Road, Pune", same: true, why: "written in Devanagari" },
  { hn: 19, nm: "Kaveri Traders Group", ad: "19 Mill Road, Pune", same: false, why: "extra word, five doors down" },
  { hn: null, nm: "kaveritraders.com", ad: "no address", same: true, why: "a web name and no address" },
];

function puzzle() {
  el("puzzle").innerHTML = `<h2>Which of these records are the same business?</h2>
    <div class="ask">${plate(14, { h: 54 })}<div><div class="nm">Kaveri Traders</div><div class="ad">14 Mill Road, Pune</div></div></div>
    <div class="rows">${RECORDS.map((r) => `<div class="row">${plate(r.hn, { h: 44, state: r.hn === null ? "gone" : r.same ? "solid" : "outline" })}
      <div><div class="nm">${r.nm}</div><div class="ad">${r.ad}</div></div>
      <div class="v"><b>${r.same ? "Same" : "Not the same"}</b><span>${r.why}</span></div></div>`).join("")}</div>
    <p class="foot">Made-up records. The kinds of damage are the ones we measured in the training data.</p>`;
}

const short = (s) => (s.length > 5 ? Number(s).toFixed(4) : s);

function journey() {
  const rowH = 37, x0 = 448, w = 119, xs = 430, top = 40, max = 16, H = top + D.journey.length * rowH + 4;
  const sx = (v) => x0 + (v / max) * w;
  let s = `<svg width="620" height="${H}" viewBox="0 0 620 ${H}">`;
  s += `<text x="0" y="18" font-size="17" fill="var(--ink2)">What changed</text><text x="${xs}" y="18" font-size="17" text-anchor="end" fill="var(--ink2)">Public score</text><text x="${x0}" y="18" font-size="17" fill="var(--ink2)">Points lost out of 100</text>`;
  s += `<line x1="${x0}" x2="${x0}" y1="${top - 6}" y2="${H - 2}" stroke="var(--mute)" stroke-width="1"/>`;
  D.journey.forEach((d, i) => {
    const y = top + i * rowH + rowH / 2, lost = (1 - Number(d.score)) * 100, b = 17, x1 = sx(lost), r = Math.min(4, (x1 - x0) / 2), fw = d.last || d.score === "0.842" ? 600 : 400;
    s += `<text x="0" y="${y + 6}" font-size="20" font-weight="${fw}" fill="var(--ink)">${d.label}</text>`;
    s += `<text x="${xs}" y="${y + 6}" font-size="20" font-weight="${fw}" text-anchor="end" fill="var(--ink)">${short(d.score)}</text>`;
    s += `<path d="M${x0} ${y - b / 2}H${x1 - r}a${r} ${r} 0 0 1 ${r} ${r}v${b - 2 * r}a${r} ${r} 0 0 1 ${-r} ${r}H${x0}z" fill="${d.fr ? "var(--blue)" : "var(--mute)"}"/>`;
    s += `<text x="${x1 + 7}" y="${y + 6}" font-size="17" fill="var(--ink)">${lost.toFixed(1)}</text>`;
  });
  el("journey").innerHTML = `<h2>What was still going wrong after each step</h2>
    <p class="sub">Shorter is better. <span style="display:inline-block;width:13px;height:13px;border-radius:3px;background:var(--blue);margin:0 5px 0 3px"></span>Blue bars are changes to France only.</p>${s}</svg>
    <p class="foot">Selected steps, from our own worklog. The first four scores were only written down to three decimals.</p>`;
}

function claims() {
  const W = 620, H = 380;
  const card = (x, num, nm, ad) => `<g transform="translate(${x},240)"><svg x="0" y="0" width="70" height="49">${plate(num, { h: 49 }).replace(/^<svg[^>]*>|<\/svg>$/g, "")}</svg>
    <text x="84" y="21" font-size="21" font-weight="600" fill="var(--ink)">${nm}</text><text x="84" y="45" font-size="18" fill="var(--ink2)">${ad}</text></g>`;
  const s = `<svg width="${W}" height="${H}" viewBox="0 0 ${W} ${H}">
    <rect x="135" y="2" width="350" height="74" rx="4" fill="none" stroke="var(--ink)" stroke-width="1.5"/>
    <text x="310" y="33" font-size="23" font-weight="600" text-anchor="middle" fill="var(--ink)">KAVERI TRADE HSE</text>
    <text x="310" y="60" font-size="18" text-anchor="middle" fill="var(--ink2)">MILL RD, PUNE (house number missing)</text>
    <path d="M230 78 L 120 230" stroke="var(--mute)" stroke-width="2" fill="none"/>
    <path d="M390 78 L 480 230" stroke="var(--blue)" stroke-width="5" fill="none"/>
    <g font-size="32" font-weight="600" fill="var(--ink)"><text x="26" y="146">0.62</text><text x="490" y="146">0.97</text></g>
    <g font-size="18" fill="var(--ink2)"><text x="26" y="171">good enough</text><text x="490" y="171">passes too</text></g>
    ${card(0, 14, "Kaveri Traders", "14 Mill Road, Pune")}${card(330, 16, "Kaveri Trade House", "16 Mill Road, Pune")}
    <line x1="0" x2="${W}" y1="314" y2="314" stroke="var(--line)"/>
    <g font-size="19" fill="var(--ink)"><text x="0" y="344">Best rival 0.97, so 0.35 behind.</text><text x="330" y="344">Best rival 0.62, so 0.35 ahead.</text></g>
    <g font-size="21" font-weight="600" fill="var(--ink)"><text x="0" y="372">Let it go</text><text x="330" y="372">Keep it</text></g></svg>`;
  el("claims").innerHTML = `<h2>One record, two businesses that want it</h2>
    <p class="sub">Judged alone, both pairs pass. The second model is also told how strongly anyone else claims the same record.</p>${s}
    <p class="foot">Made-up records and scores.</p>`;
}

const sg = (v, dp = 5) => (v < 0 ? "−" : "+") + Math.abs(v / 1e5).toFixed(dp);

function forecast() {
  const x0 = 352, w = 262, lo = -15, hi = 75, rowH = 52, top = 34, H = top + D.forecast.length * rowH + 34;
  const sx = (v) => x0 + ((v - lo) / (hi - lo)) * w;
  let s = `<svg width="620" height="${H}" viewBox="0 0 620 ${H}">`;
  s += [0, 30, 60].map((v) => `<line x1="${sx(v)}" x2="${sx(v)}" y1="${top - 6}" y2="${H - 28}" stroke="${v === 0 ? "var(--mute)" : "var(--line)"}" stroke-width="1"/><text x="${sx(v)}" y="${H - 8}" font-size="16" text-anchor="middle" fill="var(--ink2)">${v === 0 ? "0" : "+" + (v / 1e5).toFixed(4)}</text>`).join("");
  s += `<text x="0" y="16" font-size="17" fill="var(--ink2)">Change</text><text x="${sx(0)}" y="16" font-size="17" text-anchor="middle" fill="var(--ink2)">no change</text>`;
  D.forecast.forEach((d, i) => {
    const y = top + i * rowH + rowH / 2;
    s += `<text x="0" y="${y - 1}" font-size="19" font-weight="${d.miss ? 600 : 400}" fill="var(--ink)">${d.label}</text>`;
    s += `<text x="0" y="${y + 20}" font-size="16.5" fill="var(--ink2)">said ${sg(d.p)}, got ${d.approx ? "about " : ""}${sg(d.a, d.approx ? 5 : 6)}</text>`;
    if (d.lo !== undefined) s += `<rect x="${sx(d.lo)}" y="${y - 7}" width="${sx(d.hi) - sx(d.lo)}" height="14" rx="4" fill="var(--band)"/>`;
    s += `<line x1="${sx(d.p)}" x2="${sx(d.p)}" y1="${y - 13}" y2="${y + 13}" stroke="var(--blue)" stroke-width="3"/>`;
    s += `<circle cx="${sx(d.a)}" cy="${y}" r="7.5" fill="${d.miss ? "var(--miss)" : "var(--ink)"}" stroke="var(--bg)" stroke-width="2"/>`;
  });
  const key = `<svg width="620" height="24" viewBox="0 0 620 24" style="display:block;margin:0 0 14px"><g font-size="17" fill="var(--ink2)">
    <line x1="4" x2="4" y1="1" y2="23" stroke="var(--blue)" stroke-width="3"/><text x="15" y="18">our prediction</text>
    <rect x="146" y="5" width="34" height="14" rx="4" fill="var(--band)"/><text x="188" y="18">our range, if we gave one</text>
    <circle cx="408" cy="12" r="7.5" fill="var(--ink)"/><text x="422" y="18">the leaderboard</text></g></svg>`;
  el("forecast").innerHTML = `<h2>What we said would happen, and what did</h2><p class="sub" style="margin-bottom:14px">Sunday, the last day. We wrote each prediction down before uploading.</p>${key}${s}</svg>`;
}

// Country markers drawn as that country's own road sign
function roadSign(c, h = 34) {
  if (c === "US") return { w: h * 1.5, s: `<rect width="${h * 1.5}" height="${h}" rx="${h * .12}" fill="var(--green)"/><rect x="${h * .08}" y="${h * .08}" width="${h * 1.34}" height="${h * .84}" rx="${h * .07}" fill="none" stroke="#fff" stroke-width="${h * .045}"/><text x="${h * .75}" y="${h * .69}" font-size="${h * .54}" font-weight="600" text-anchor="middle" fill="#fff">US</text>` };
  if (c === "FR") return { w: h * 1.5, s: `<rect width="${h * 1.5}" height="${h}" rx="${h * .08}" fill="#1b7f4c"/><rect x="${h * .1}" y="${h * .1}" width="${h * 1.3}" height="${h * .8}" rx="${h * .04}" fill="var(--enamel)" stroke="#fff" stroke-width="${h * .04}"/><text x="${h * .75}" y="${h * .69}" font-size="${h * .5}" font-weight="600" text-anchor="middle" fill="#fff">FR</text>` };
  const w = h * 1.1, r = w / 2;
  return { w, s: `<path d="M0 ${h}V${r * .8}a${r} ${r * .8} 0 0 1 ${w} 0V${h}z" fill="#f4f6f8" stroke="var(--mute)" stroke-width="1"/><path d="M0 ${h * .5}V${r * .8}a${r} ${r * .8} 0 0 1 ${w} 0V${h * .5}z" fill="var(--yellow)"/><text x="${w / 2}" y="${h * .92}" font-size="${h * .42}" font-weight="600" text-anchor="middle" fill="#16202c">IN</text>` };
}
const signAt = (c, x, y, h) => `<g transform="translate(${x},${y})">${roadSign(c, h).s}</g>`;

function grid100(x0, y0, blank, p = 26, r = 10) {
  let s = "";
  for (let i = 0; i < 100; i++) {
    const cx = x0 + Math.floor(i / 10) * p + r, cy = y0 + (i % 10) * p + r;
    const c = i < 38 ? "--green" : i < 85 ? "--yellow" : "--blue";
    s += blank && i >= 85 ? `<circle cx="${cx}" cy="${cy}" r="${r - 1}" fill="none" stroke="var(--blue)" stroke-width="2"/>` : `<circle cx="${cx}" cy="${cy}" r="${r}" fill="var(${c})"/>`;
  }
  return s;
}

function blank() {
  const s = `<svg width="620" height="404" viewBox="0 0 620 404">
    ${signAt("US", 0, 0, 30)}<text x="55" y="22" font-size="18" fill="var(--ink)">38 US</text>${signAt("IN", 122, 0, 30)}<text x="164" y="22" font-size="18" fill="var(--ink)">47 India</text>${signAt("FR", 250, 0, 30)}<text x="305" y="22" font-size="18" fill="var(--ink)">15 France, no labels</text>
    ${grid100(0, 54, false)}${grid100(338, 54, true)}
    <text x="0" y="360" font-size="40" font-weight="600" fill="var(--ink)">0.975</text><text x="338" y="360" font-size="40" font-weight="600" fill="var(--ink)">0.842</text>
    <text x="0" y="390" font-size="19" fill="var(--ink2)">everything answered</text><text x="338" y="390" font-size="19" fill="var(--ink2)">the same file, France left empty</text></svg>`;
  el("blank").innerHTML = `<h2>What a blank France told us</h2><p class="sub">Out of every 100 businesses in the test set, 15 are French. Leaving those 15 empty cost us 13.3 points.</p>${s}`;
}

function frontier() {
  const W = 620, H = 400, L = 66, R = 8, T = 40, B = 58, xlo = 3.6, xhi = 6.45, yhi = 60;
  const sx = (v) => L + ((v - xlo) / (xhi - xlo)) * (W - L - R), sy = (v) => T + (v / yhi) * (H - T - B);
  let s = `<svg width="${W}" height="${H}" viewBox="0 0 ${W} ${H}">`;
  s += [0, 20, 40, 60].map((v) => `<line x1="${L}" x2="${W - R}" y1="${sy(v)}" y2="${sy(v)}" stroke="var(--line)"/><text x="${L - 12}" y="${sy(v) + 6}" font-size="16" text-anchor="end" fill="var(--ink2)">${v ? "−" + (v / 1e5).toFixed(4) : "0"}</text>`).join("");
  s += [4, 5, 6].map((v) => `<text x="${sx(v)}" y="${H - 34}" font-size="16" text-anchor="middle" fill="var(--ink2)">${v}</text>`).join("");
  s += `<text x="${(L + W - R) / 2}" y="${H - 8}" font-size="17" text-anchor="middle" fill="var(--ink2)">candidates left per test business</text>`;
  for (const [c, col] of [["US", "--green"], ["IN", "--yellow"]]) {
    const pts = D.frontier[c].map(([x, y]) => [sx(x), sy(Math.max(0, -y))]);
    s += `<path d="M${pts.map((q) => q.map((n) => n.toFixed(1)).join(" ")).join("L")}" fill="none" stroke="var(${col})" stroke-width="3" stroke-linejoin="round" stroke-linecap="round"/>`;
  }
  for (const [x, y] of [[4.363, 0.92], [5.078, 0.98]])
    s += `<circle cx="${sx(x)}" cy="${sy(y)}" r="8" fill="var(--ink)" stroke="var(--bg)" stroke-width="2"/><text x="${sx(x)}" y="${sy(0) - 16}" font-size="20" font-weight="600" text-anchor="middle" fill="var(--ink)">${x.toFixed(2)}</text>`;
  s += signAt("US", sx(3.7) + 12, sy(19) - 4, 28) + signAt("IN", sx(3.752) + 14, sy(56.9) - 22, 30) + "</svg>";
  el("frontier").innerHTML = `<h2>How far can a filter cut before it hurts?</h2><p class="sub">Validation score lost as the cheap filter gets stricter. The dots are where we stopped.</p>${s}`;
}

// The pipeline as a road. Its width is drawn to scale: 0.66 px per candidate still in play.
function road() {
  const X = 112, T = 146, W = 620, k = 0.66, wd = (n) => n * k;
  const stops = [
    { y: 112, n: "55", ny: 158, t: "Four searches", d: ["By name and address, by rare words, by address alone,", "and by house number and street."] },
    { y: 212, n: "6.3", ny: 256, t: "Pruner", d: ["LightGBM on search scores, ranks and a few exact checks."] },
    { y: 290, n: "4.9", ny: 334, t: "Cheap filter, US and India only", d: ["LightGBM on 86 features, still no neural network."] },
    { y: 368, t: "Two cross-encoders read the text", d: ["MiniLM and xlm-roberta-large, fine-tuned on our pairs.", "France uses only the larger one."] },
    { y: 468, t: "First LightGBM", d: ["One probability for each pair."] },
    { y: 546, t: "Who else claims this record?", d: ["The best rival’s probability, and the gap to it."] },
    { y: 624, t: "Second LightGBM", d: ["The same pair again, now knowing its rivals."] },
    { y: 702, n: "3.4", ny: 768, t: "Decide", d: ["One threshold for the best match, a stricter one for", "the rest, then each record goes to one business."] },
    { y: 824, t: "5,840,717 matches", d: [], end: true },
  ], H = 844;
  // one outline, so there are no seams between the pieces: [y, candidates in play]
  const edge = [[112, 54.8], [190, 54.8], [212, 6.34], [278, 6.34], [290, 4.91], [702, 4.91], [716, 3.37], [818, 3.37]];
  const side = (sgn) => edge.map(([y, n]) => `${(X + (sgn * wd(n)) / 2).toFixed(2)} ${y}`);
  let s = `<svg width="${W}" height="${H}" viewBox="0 0 ${W} ${H}">`;
  s += `<text x="${T}" y="22" font-size="21" font-weight="600" fill="var(--ink)">1,732,544 businesses, 9,969,589 records</text><text x="${T}" y="47" font-size="17.5" fill="var(--ink2)">Cleaned first. Indian scripts become Latin letters, using</text><text x="${T}" y="70" font-size="17.5" fill="var(--ink2)">a dictionary learned from the training pairs.</text>`;
  s += `<path d="M${side(-1).join("L")}L${side(1).reverse().join("L")}z" fill="var(--blue)"/>`;
  s += `<path d="M${X - 6} 212H54a20 20 0 0 0 -20 20V682a20 20 0 0 0 20 20H${X - 6}" fill="none" stroke="var(--mute)" stroke-width="2.5"/>`;
  s += `<path d="M10 112V704a20 20 0 0 0 20 20H${X}" fill="none" stroke="var(--mute)" stroke-width="2.5"/><circle cx="10" cy="112" r="6" fill="var(--mute)"/>`;
  stops.forEach((d) => {
    s += `<circle cx="${X}" cy="${d.y}" r="${d.end ? 10 : 8.5}" fill="${d.end ? "var(--ink)" : "var(--bg)"}" stroke="var(--ink)" stroke-width="3"/>`;
    if (d.n) s += `<text x="${X - 27}" y="${d.ny}" font-size="27" font-weight="600" text-anchor="end" fill="var(--ink)">${d.n}</text>`;
    s += `<text x="${T}" y="${d.y + 7}" font-size="21" font-weight="600" fill="var(--ink)">${d.t}</text>`;
    d.d.forEach((t, j) => (s += `<text x="${T}" y="${d.y + 32 + j * 23}" font-size="17.5" fill="var(--ink2)">${t}</text>`));
  });
  el("road").innerHTML = `<h2>The whole pipeline, as one road</h2><p class="sub">Its width is to scale: how many candidates are still in play for one business. The two grey side streets are rescue passes, for pairs the pruner dropped and pairs the searches never found.</p>${s}</svg>`;
}

el("sign").innerHTML = sign(800, 212, "Same name, two doors down", "Matching 1.7 million businesses to 10 million messy records");
puzzle(); journey(); blank(); claims(); forecast(); frontier(); road();
