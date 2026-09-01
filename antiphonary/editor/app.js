/* Antiphonary Scanner viewer.
 *
 * One page, three concerns:
 *   - the file list and folder configuration (talks to /api/*)
 *   - the source viewer with the recognition overlay toggle
 *   - the GABC editor with live exsurge rendering and export
 *
 * State is deliberately minimal: whatever the server's index.md says, plus
 * which file and PDF page is currently open.
 */

"use strict";

const $ = (id) => document.getElementById(id);

const state = {
  files: [],
  selected: null,      // file entry from /api/files
  pdfPage: null,       // relative path of the selected rendered PDF page
  overlayOn: true,
  identifyOn: true,
  skeleton: "",
  renderTimer: null,
  notes: [],           // last detection's notes, for click-to-identify
  figures: [],         // the neumes those notes group into
  accidentals: [],     // flat/natural/sharp signs on the staves
  neumes: null,        // the character database, fetched once
  pageLoaded: false,   // has Load been pressed for the current selection?
  chants: [],          // the chants the detector found on this page
  activeChant: null,   // which of them is in the editor
  lastSkeletonInEditor: "",  // what we last put in the editor, to know if
                             // the user has since changed it
};

/* ---------------------------------------------------------------- api -- */

async function api(route, options) {
  const response = await fetch(route, options);
  const payload = await response.json().catch(() => ({}));
  if (!response.ok) {
    throw new Error(payload.error || `${route} failed (${response.status})`);
  }
  return payload;
}

const post = (route, body) =>
  api(route, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });

/* ------------------------------------------------------------ folders -- */

async function loadConfig() {
  const config = await api("/api/config");
  $("source-dir").value = config.source_dir || "";
  $("export-dir").value = config.export_dir || "";
  if (config.source_dir) await refreshFiles();
}

async function applyFolders() {
  const status = $("folder-status");
  status.textContent = "…";
  try {
    await post("/api/config", {
      source_dir: $("source-dir").value.trim(),
      export_dir: $("export-dir").value.trim(),
    });
    status.textContent = "saved";
    await refreshFiles();
    await refreshPartials();
  } catch (err) {
    status.textContent = err.message;
  }
}

/* --------------------------------------------------------------- files -- */

async function refreshFiles() {
  const list = $("file-list");
  try {
    const payload = await api("/api/files");
    state.files = payload.files;
  } catch (err) {
    list.innerHTML = "";
    const li = document.createElement("li");
    li.textContent = err.message;
    list.appendChild(li);
    return;
  }

  list.innerHTML = "";
  for (const file of state.files) {
    const li = document.createElement("li");
    li.dataset.name = file.name;
    if (state.selected && state.selected.name === file.name) {
      li.classList.add("selected");
    }

    const name = document.createElement("span");
    name.textContent = file.name;
    li.appendChild(name);

    // The printed page, not the photo ordinal — page_007.png is p.9.
    if (file.printed_page) {
      const page = document.createElement("span");
      page.className = "page-number";
      page.textContent = `p.${file.printed_page}`;
      page.title = `${bookLabel(file.book)} page ${file.printed_page}`;
      li.appendChild(page);
    }

    const badge = document.createElement("span");
    badge.className = `status-badge ${file.status}`;
    badge.textContent = BADGE_TEXT[file.status] || file.status;
    badge.title = STATUS_SAID[file.status] || file.status;
    li.appendChild(badge);

    li.addEventListener("click", () => selectFile(file));
    list.appendChild(li);
  }
}

// Office-part codes as GregoBase writes them, spelled out for the bar.
const USAGE_NAMES = {
  an: "antiphon", hy: "hymn", rb: "short responsory", re: "responsory",
  ca: "canticle", or: "oration", gr: "gradual", va: "varia", in: "introit",
  co: "communion", of: "offertory", al: "alleluia", tr: "tract", ps: "psalm",
};

function bookLabel(slug) {
  return { ar1: "AR I", ar2: "AR II" }[slug] || slug;
}

// What GregoBase already holds for the page on screen. Knowing this before
// transcribing is the whole point: a page already covered needs no work, and a
// page GregoBase has nothing for is where the work actually is.
function renderGregobaseBar(file) {
  const bar = $("gregobase-bar");
  if (!file || file.kind === "pdf" || !file.printed_page) {
    bar.classList.add("hidden");
    bar.textContent = "";
    return;
  }

  bar.classList.remove("hidden");
  bar.innerHTML = "";

  const where = document.createElement("strong");
  where.textContent = `${bookLabel(file.book)} p.${file.printed_page}`;
  bar.appendChild(where);

  const entries = file.gregobase || [];
  if (!entries.length) {
    bar.classList.add("hole");
    const note = document.createElement("span");
    note.textContent = " — GregoBase lists nothing for this page.";
    bar.appendChild(note);
    return;
  }

  bar.classList.remove("hole");
  const lead = document.createElement("span");
  lead.textContent = ` — GregoBase has ${entries.length} chant${
    entries.length === 1 ? "" : "s"
  } here: `;
  bar.appendChild(lead);

  entries.forEach((entry, i) => {
    if (i) bar.appendChild(document.createTextNode(", "));
    const link = document.createElement("a");
    link.href = `https://gregobase.selapa.net/chant.php?id=${entry.chant_id}`;
    link.target = "_blank";
    link.rel = "noopener";
    link.textContent = entry.incipit || `#${entry.chant_id}`;
    bar.appendChild(link);
    const usage = USAGE_NAMES[entry.office_part] || entry.office_part;
    if (usage) {
      const tag = document.createElement("span");
      tag.className = "usage";
      tag.textContent = ` (${usage})`;
      bar.appendChild(tag);
    }
  });
}

async function selectFile(file) {
  state.selected = file;
  state.pdfPage = null;
  // Choosing a file no longer loads it - Load does that, after clearing.
  clearWorkspace();
  $("viewer-title").textContent = file.name;
  // A resolved printed page beats whatever was typed here last time: the
  // GregoBase index keys on it, so it needs to be right rather than free text.
  $("export-source").value =
    file.source ||
    (file.printed_page ? `${bookLabel(file.book)} p.${file.printed_page}` : "");
  renderGregobaseBar(file);
  $("detect-status").textContent = "";
  document
    .querySelectorAll("#file-list li")
    .forEach((li) => li.classList.toggle("selected", li.dataset.name === file.name));

  if (file.kind === "pdf") {
    $("pdf-pages").classList.remove("hidden");
    $("page-image").src = "";
    $("pdf-page-list").innerHTML = "<li>rendering pages…</li>";
    try {
      const payload = await post("/api/pdf/render", { path: file.name });
      renderPdfPageList(payload.pages);
    } catch (err) {
      $("pdf-page-list").innerHTML = `<li>${err.message}</li>`;
    }
  } else {
    $("pdf-pages").classList.add("hidden");
    $("detect-status").textContent = "press Load to open this page";
  }
}

function renderPdfPageList(pages) {
  const list = $("pdf-page-list");
  list.innerHTML = "";
  pages.forEach((page, index) => {
    const li = document.createElement("li");
    li.textContent = String(index + 1);
    li.title = page;
    li.addEventListener("click", () => {
      state.pdfPage = page;
      list.querySelectorAll("li").forEach((x) => x.classList.remove("selected"));
      li.classList.add("selected");
      clearWorkspace();
      $("detect-status").textContent = "press Load to open this page";
    });
    list.appendChild(li);
  });
  // Select the first page but do not open it; Load does that.
  if (pages.length) list.firstChild.click();
}

/* ------------------------------------------------------------- loading -- */

/* Selecting a file no longer loads it. Loading a page means decoding a
 * large image, running detection over it, and laying hundreds of hotspot
 * elements over the result, and doing all that on every click through the
 * file list left the previous page's work in memory behind the new one.
 * Load is explicit, and it clears before it fills. */

function clearWorkspace() {
  state.notes = [];
  state.figures = [];
  state.accidentals = [];
  state.skeleton = "";
  state.pageLoaded = false;

  const image = $("page-image");
  image.onload = null;
  image.onerror = null;
  image.removeAttribute("src");     // drop the decoded bitmap, not just the link

  $("note-hotspots").innerHTML = "";
  hideNoteInfo();
  $("detect-status").textContent = "";
  $("gabc-issues").innerHTML = "";
  state.chants = [];
  state.activeChant = null;
  if ($("chant-picker")) $("chant-picker").innerHTML = "";

  // The editor holds the user's own work, so it is only cleared when it is
  // still exactly the draft we put there. Anything they typed survives.
  const editor = $("gabc-editor");
  if (state.lastSkeletonInEditor && editor.value === state.lastSkeletonInEditor) {
    editor.value = "";
    renderGabc();
  }
  state.lastSkeletonInEditor = "";
}

async function loadPage() {
  const path = currentImagePath();
  if (!path) {
    $("detect-status").textContent = "choose a file first";
    return;
  }
  clearWorkspace();
  state.pageLoaded = true;
  showImage(path);
  await runDetect();
}

/* ------------------------------------------------------- GABC checking -- */

/* Two faults are worth catching by eye every time, because both are silent:
 * an empty () is a syllable the detector found no note for, and a second
 * asterisk is one the page does not have. */

function gabcIssues(source) {
  const body = source.includes("%%")
    ? source.slice(source.indexOf("%%") + 2)
    : source;
  const issues = [];

  // Empty groups. The line number is counted in the whole source so it
  // matches what the editor shows.
  const offset = source.includes("%%") ? source.indexOf("%%") + 2 : 0;
  const empty = [];
  const re = /\(\s*\)/g;
  let m;
  while ((m = re.exec(body)) !== null) {
    const at = offset + m.index;
    const line = source.slice(0, at).split(/\r?\n/).length;
    // the syllable it belongs to: the text just before the group
    const before = source.slice(Math.max(0, at - 24), at);
    const word = (before.match(/([^\s()]+)$/) || ["", ""])[1];
    empty.push({ line, word });
  }
  if (empty.length) {
    const where = empty
      .slice(0, 6)
      .map((e) => (e.word ? `${e.word}() line ${e.line}` : `line ${e.line}`))
      .join(", ");
    issues.push({
      level: "warn",
      text: `${empty.length} empty group${empty.length === 1 ? "" : "s"} — `
        + `no note was detected there: ${where}`
        + (empty.length > 6 ? ", …" : ""),
    });
  }

  // Asterisks. One is normal and belongs near the start; more than one is
  // almost always a word the OCR could not read.
  const stars = [];
  const starRe = /\*/g;
  while ((m = starRe.exec(body)) !== null) {
    const at = offset + m.index;
    stars.push(source.slice(0, at).split(/\r?\n/).length);
  }
  if (stars.length > 1) {
    issues.push({
      level: "warn",
      text: `${stars.length} asterisks (lines ${stars.join(", ")}) — `
        + `a chant normally has one, near the start. The extras are usually `
        + `words the OCR did not read.`,
    });
  }
  return issues;
}

function showGabcIssues() {
  const list = $("gabc-issues");
  if (!list) return;
  const issues = gabcIssues($("gabc-editor").value);
  list.innerHTML = "";
  issues.forEach((issue) => {
    const li = document.createElement("li");
    li.className = issue.level;
    li.textContent = issue.text;
    list.appendChild(li);
  });
}

/* -------------------------------------------------------------- viewer -- */

function currentImagePath() {
  if (!state.selected) return null;
  if (state.selected.kind === "pdf") return state.pdfPage;
  return state.selected.name;
}

function showImage(relPath) {
  const image = $("page-image");
  const route = state.overlayOn ? "/api/overlay" : "/api/image";
  // Cache-bust the overlay: detection results change when the pipeline does.
  const bust = state.overlayOn ? `&t=${Date.now()}` : "";
  image.src = `${route}?path=${encodeURIComponent(relPath)}${bust}`;
  // Hotspots can only be placed once the browser knows the rendered size.
  image.onload = placeHotspots;
  image.onerror = () => {
    // Overlay generation can fail (e.g. no staves found); fall back to raw.
    if (state.overlayOn) {
      image.onerror = null;
      image.src = `/api/image?path=${encodeURIComponent(relPath)}`;
      $("detect-status").textContent = "overlay unavailable for this image";
    }
  };
}

function toggleOverlay() {
  state.overlayOn = $("overlay-toggle").checked;
  const path = currentImagePath();
  // Only redraw a page that is actually open; otherwise this would load one
  // behind Load's back, which is the thing Load exists to prevent.
  if (path && state.pageLoaded) showImage(path);
}

async function runDetect() {
  const path = currentImagePath();
  if (!path) return;
  const status = $("detect-status");
  status.textContent = "detecting…";
  try {
    const result = await post("/api/detect", { path });
    state.skeleton = result.gabc_skeleton || "";
    state.notes = result.notes || [];
    state.figures = result.figures || [];
    state.accidentals = result.accidentals || [];
    state.chants = result.chants || [];
    const staves = result.staves.length;
    // Report the multi-note figures found; a page is mostly single puncta
    // and listing those crowds out what is actually informative.
    const named = {};
    state.figures.forEach((f) => {
      if (f.size > 1) named[f.name] = (named[f.name] || 0) + 1;
    });
    const spread = Object.entries(named)
      .sort((a, b) => b[1] - a[1])
      .map(([k, n]) => `${n} ${k}`)
      .join(", ");
    const applied = state.accidentals.filter((a) => a.applied).length;
    const suggested = state.accidentals.length - applied;
    const accText = state.accidentals.length
      ? ` — ${applied} accidental${applied === 1 ? "" : "s"}`
        + (suggested ? `, ${suggested} suggested` : "")
      : "";
    const chantText = state.chants.length > 1
      ? ` — ${state.chants.length} chants` : "";
    showChantPicker();
    status.textContent =
      `${staves} staves, ${state.notes.length} notes` + chantText +
      (spread ? ` — ${spread}` : "") + accText +
      (result.warnings.length ? ` — ${result.warnings[0]}` : "");
    if (state.overlayOn) showImage(path); // refresh with new detection
    placeHotspots();
  } catch (err) {
    status.textContent = err.message;
  }
}

/* ------------------------------------------------------- chants on a page -- */

/* A page of an antiphonale often carries more than one chant. Until they are
 * told apart the page exports as one file containing two chants run
 * together, which is not a chant and is not useful. The detector reports
 * where the breaks are; these are the buttons for choosing between them. */

function showChantPicker() {
  const picker = $("chant-picker");
  if (!picker) return;
  picker.innerHTML = "";
  const chants = state.chants || [];
  if (chants.length < 2) return;      // nothing to choose between

  const label = document.createElement("span");
  label.className = "label";
  label.textContent = `${chants.length} chants on this page:`;
  picker.appendChild(label);

  chants.forEach((chant) => {
    const button = document.createElement("button");
    button.textContent = `Chant ${chant.index}`;
    button.title = `Staves ${chant.staves.map((s) => s + 1).join(", ")}`;
    button.addEventListener("click", () => useChant(chant));
    picker.appendChild(button);
  });
}

function useChant(chant) {
  $("gabc-editor").value = chant.gabc;
  state.lastSkeletonInEditor = chant.gabc;
  state.activeChant = chant.index;
  document.querySelectorAll("#chant-picker button").forEach((b, i) => {
    b.classList.toggle("active", (state.chants[i] || {}).index === chant.index);
  });
  renderGabc();
  // Suggest a file name per chant so two chants off one page do not export
  // over each other.
  const name = $("export-name");
  if (name && (!name.value || /-chant\d+\.gabc$/.test(name.value))) {
    const stem = (state.selected ? state.selected.name : "page")
      .replace(/\.[^.]+$/, "").replace(/[^A-Za-z0-9]+/g, "-").toLowerCase();
    name.value = `${stem}-chant${chant.index}.gabc`;
  }
}

/* --------------------------------------------------- click to identify -- */

/* The overlay is a server-rendered PNG, so the notes in it are pixels, not
 * elements. To make them clickable we lay transparent hotspots over the
 * image at the detector's own coordinates — scaled by the ratio between the
 * image's natural size and whatever size it is actually displayed at, which
 * changes with the window. */
function placeHotspots() {
  const layer = $("note-hotspots");
  layer.innerHTML = "";
  const image = $("page-image");
  if (!state.identifyOn || !state.notes.length || !image.naturalWidth) return;

  const scale = image.clientWidth / image.naturalWidth;
  layer.style.width = `${image.clientWidth}px`;
  layer.style.height = `${image.clientHeight}px`;

  state.notes.forEach((note, index) => {
    // Size the target by the staff it sits on, so hotspots stay finger-sized
    // on a big scan and do not overlap on a small one.
    const size = Math.max(10, (note.spacing || 30) * 0.9 * scale);
    const figure = note.figure != null ? state.figures[note.figure] : null;
    const spot = document.createElement("button");
    // The figure class lets a porrectus be picked out at a glance, which
    // matters because its first two notes are not drawn as heads at all.
    spot.className = "hotspot kind-" + note.kind
      + (figure && figure.size > 1
        ? " figure-" + figure.name.replace(/\s+/g, "-")
        : "");
    spot.style.left = `${note.x * scale - size / 2}px`;
    spot.style.top = `${note.y * scale - size / 2}px`;
    spot.style.width = `${size}px`;
    spot.style.height = `${size}px`;
    spot.title = figure && figure.size > 1
      ? `${figure.name} (${figure.positions}) — this note: ${note.kind} ${note.position}`
      : `${note.kind} — ${note.position}`;
    spot.addEventListener("click", (event) => {
      event.stopPropagation();
      layer.querySelectorAll(".hotspot").forEach((h) => h.classList.remove("active"));
      spot.classList.add("active");
      showNoteInfo(note, index);
    });
    layer.appendChild(spot);
  });

  // Accidentals are not notes, so they get their own marker. A suggestion
  // is drawn differently from one the engine actually applied - the reader
  // needs to know which of the two they are looking at.
  state.accidentals.forEach((sign) => {
    const size = Math.max(10, (sign.spacing || 30) * 0.9 * scale);
    const spot = document.createElement("button");
    spot.className = "hotspot accidental"
      + (sign.applied ? " applied" : " suggested");
    spot.style.left = `${sign.x * scale - size / 2}px`;
    spot.style.top = `${sign.y * scale - size / 2}px`;
    spot.style.width = `${size}px`;
    spot.style.height = `${size}px`;
    spot.title = `${sign.kind} on ${sign.position} (${sign.gabc})`
      + (sign.applied ? " — written to the GABC" : " — suggestion only");
    spot.addEventListener("click", (event) => {
      event.stopPropagation();
      layer.querySelectorAll(".hotspot").forEach((h) => h.classList.remove("active"));
      spot.classList.add("active");
      showAccidentalInfo(sign);
    });
    layer.appendChild(spot);
  });
}

async function showAccidentalInfo(sign) {
  const db = await neumeData();
  const panel = $("note-info");
  $("note-info-name").textContent = sign.kind;
  $("note-info-gabc").textContent = `(${sign.gabc})`;
  $("note-info-desc").textContent = sign.applied
    ? "An accidental: not a note, and never sung. It alters the notes after "
      + "it on this position until the next bar line. This one is written "
      + "into the GABC."
    : "An accidental the engine found but does not trust enough to write. "
      + "It is shown so you can judge it — a false accidental would "
      + "transpose every following note on this position.";
  const detail = $("note-info-detail");
  detail.innerHTML = "";
  const measured = (db._recognition && db._recognition.accidentals) || {};
  const score = measured[sign.kind];
  const rows = [
    ["stands on", `position ${sign.position}`],
    ["writes", sign.gabc],
    ["match strength", sign.score.toFixed(2)],
    ["applied to the GABC", sign.applied ? "yes" : "no — suggestion only"],
  ];
  if (score) {
    rows.push(["accuracy for this kind",
      `${Math.round(score.f1 * 100)}% F1, ${Math.round(score.precision * 100)}% precision `
      + `(${score.n} examples)`]);
  }
  for (const [term, value] of rows) {
    const dt = document.createElement("dt");
    dt.textContent = term;
    const dd = document.createElement("dd");
    dd.textContent = value;
    detail.appendChild(dt);
    detail.appendChild(dd);
  }
  panel.classList.remove("hidden");
}

async function neumeData() {
  if (!state.neumes) {
    try {
      state.neumes = await api("/api/neumes");
    } catch {
      state.neumes = {};
    }
  }
  return state.neumes;
}

/* Find a kind's entry in the character database. Head shapes live under
 * `shapes`, multi-note forms under `neumes`; a name can legitimately be in
 * either, so check both rather than assuming. */
function describe(db, kind) {
  const shape = (db.shapes || {})[kind];
  if (shape) {
    return { description: shape.description, gabc: shape.gabc, detect: shape.detect };
  }
  const form = (db.neumes || []).find((n) => n.name === kind);
  if (form) {
    return {
      description: form.description, gabc: form.gabc, detect: form.detect,
      contour: form.contour, singing: form.singing,
    };
  }
  return null;
}

const ORDINALS = ["1st", "2nd", "3rd", "4th", "5th", "6th", "7th", "8th"];

async function showNoteInfo(note, index) {
  const db = await neumeData();
  const entry = describe(db, note.kind) || {};
  const panel = $("note-info");
  const figure = note.figure != null ? state.figures[note.figure] : null;

  // A note belonging to a multi-note neume is named by that neume first:
  // the head's own shape is the smaller fact. This is the whole point for
  // a porrectus, whose first two notes are one ribbon rather than heads.
  const heading = figure && figure.size > 1
    ? `${figure.name} · ${note.kind}`
    : note.kind;
  $("note-info-name").textContent = heading;
  $("note-info-gabc").textContent = figure && figure.size > 1
    ? `(${figure.positions})`
    : `(${note.gabc})`;

  let text = entry.description || "Not in the character database.";
  const recognised = (db._recognition && db._recognition.kinds) || [];
  // Say plainly when a kind is documented but not something the engine can
  // actually detect — otherwise the panel implies a confidence it lacks.
  if (recognised.length && !recognised.includes(note.kind)
      && note.kind !== "virga" && note.kind !== "liquescent") {
    text += "  (This kind is documented but not yet recognised automatically.)";
  }
  $("note-info-desc").textContent = text;

  const detail = $("note-info-detail");
  detail.innerHTML = "";
  const measured = (db._recognition && db._recognition.measured) || {};
  const score = measured[note.kind === "virga" ? "virga(stem)" : note.kind];
  const rows = [
    ["staff position", note.position],
    ["note number", `${index + 1} of ${state.notes.length}`],
    ["stem", note.stem ? "yes — descending on the right" : "no"],
    ["match strength", note.kind_score
      ? `${note.kind_score.toFixed(2)} (beat next by ${note.kind_margin.toFixed(2)})`
      : "geometric reading, not template-matched"],
  ];

  if (figure && figure.size > 1) {
    const fig = describe(db, figure.name) || {};
    rows.unshift(
      ["this neume", `${figure.name} — ${figure.size} notes on ${figure.positions}`],
      ["this note's place", `${ORDINALS[note.role] || note.role + 1} of the neume`],
      ["shape of the neume", fig.contour || figure.contour],
      ["how it is sung", fig.singing || `${figure.size} notes`],
    );
    if (fig.description) rows.push(["about this neume", fig.description]);
    // A porrectus draws its first two notes as one ribbon; say whether the
    // ribbon was actually found, because that is the evidence for the
    // reading rather than a restatement of it.
    if (figure.name.startsWith("porrectus")) {
      rows.push(["swoosh ribbon", figure.swoosh_confirmed
        ? "traced in the image — confirms this reading"
        : "not traced; this porrectus is read from the note contour alone"]);
      if (note.role === 0) {
        rows.push(["note well", "This note is drawn as the top-left end of the "
          + "ribbon, not as a square head."]);
      }
    }
  }
  if (score) {
    rows.push(["accuracy for this kind",
      `${Math.round(score.f1 * 100)}% F1 on held-out chants (${score.n} examples)`]);
  }
  if (entry.detect) {
    const cue = typeof entry.detect === "string"
      ? entry.detect
      : entry.detect.outline || Object.values(entry.detect)[0];
    rows.push(["how it is identified", cue]);
  }
  for (const [term, value] of rows) {
    const dt = document.createElement("dt");
    dt.textContent = term;
    const dd = document.createElement("dd");
    dd.textContent = value;
    detail.appendChild(dt);
    detail.appendChild(dd);
  }
  panel.classList.remove("hidden");
}

function hideNoteInfo() {
  $("note-info").classList.add("hidden");
  document.querySelectorAll("#note-hotspots .hotspot.active")
    .forEach((h) => h.classList.remove("active"));
}

/* ----------------------------------------------------------- rendering -- */

function renderGabc() {
  const target = $("chant-render");
  const status = $("render-status");
  const source = $("gabc-editor").value;

  // Report the problems in the GABC first, and unconditionally. A draft
  // with an empty () in it often fails to render at all, and that is the
  // moment the reason for it matters most - so this must not sit inside
  // the try below, where a throw would skip it.
  showGabcIssues();

  if (!source.trim()) {
    target.innerHTML = "";
    status.textContent = "";
    return;
  }

  // Split the header block off; exsurge takes the body, but the header's
  // annotation lines ("Ant.", "8 g.") are rendered above the initial, the
  // way the printed page shows them.
  let body = source;
  const annotations = [];
  if (source.includes("%%")) {
    const head = source.slice(0, source.indexOf("%%"));
    body = source.slice(source.indexOf("%%") + 2);
    for (const line of head.split(/\r?\n/)) {
      const m = line.match(/^\s*annotation\s*:\s*(.+?);?\s*$/i);
      if (m) annotations.push(m[1]);
    }
  }

  try {
    const context = new exsurge.ChantContext();
    context.setFont("'Book Antiqua', Georgia, serif", 16);
    const mappings = exsurge.Gabc.createMappingsFromSource(context, body);
    const score = new exsurge.ChantScore(context, mappings, true);
    if (annotations.length === 1) {
      score.annotation = new exsurge.Annotation(context, annotations[0]);
    } else if (annotations.length > 1) {
      score.annotation = new exsurge.Annotations(context, ...annotations);
    }
    score.performLayoutAsync(context, () => {
      score.layoutChantLines(context, target.clientWidth - 30, () => {
        target.innerHTML = score.createSvg(context);
        status.textContent = "";
      });
    });
  } catch (err) {
    target.innerHTML = `<div class="render-error">render failed:\n${err.message}</div>`;
    status.textContent = "error";
  }
}

function scheduleRender() {
  clearTimeout(state.renderTimer);
  state.renderTimer = setTimeout(renderGabc, 350);
}

/* -------------------------------------------------------------- export -- */

async function refreshPartials() {
  const select = $("continue-into");
  const previous = select.value;
  select.innerHTML = '<option value="">— new file —</option>';
  try {
    const payload = await api("/api/partials");
    for (const name of payload.partials) {
      const option = document.createElement("option");
      option.value = name;
      option.textContent = name;
      select.appendChild(option);
    }
    select.value = previous;
  } catch {
    /* partials are a convenience; folder errors surface elsewhere */
  }
  $("continue-mode-label").classList.toggle("hidden", !select.value);
}

async function doExport() {
  const status = $("export-status");
  if (!state.selected) {
    status.textContent = "select a file first";
    return;
  }
  const rawName = state.selected.kind === "pdf" && state.pdfPage
    ? state.pdfPage
    : state.selected.name;

  status.textContent = "exporting…";
  try {
    const payload = await post("/api/export", {
      raw: rawName,
      source: $("export-source").value,
      gabc: $("gabc-editor").value,
      export_name: $("export-name").value,
      carries_over: $("carries-over").checked,
      continue_into: $("continue-into").value,
      continue_mode: $("continue-mode").value,
    });
    status.textContent = `saved → ${payload.export_path}`;
    await refreshFiles();
    await refreshPartials();
  } catch (err) {
    status.textContent = err.message;
  }
}

// What each status reads as once it has been set, and how it fits in the
// narrow badge beside a file name.
const STATUS_SAID = {
  "done": "marked done",
  "skip-grego": "skipped — already on GregoBase",
  "skip-nochant": "skipped — no chants on this page",
};

const BADGE_TEXT = {
  "skip-grego": "grego",
  "skip-nochant": "no chant",
};

async function setRawStatus(value) {
  const status = $("export-status");
  if (!state.selected) {
    status.textContent = "select a file first";
    return;
  }
  const rawName = state.selected.kind === "pdf" && state.pdfPage
    ? state.pdfPage
    : state.selected.name;
  try {
    await post("/api/status", { raw: rawName, status: value });
    status.textContent = `${rawName} ${STATUS_SAID[value] || value}`;
    await refreshFiles();
  } catch (err) {
    status.textContent = err.message;
  }
}

const markDone = () => setRawStatus("done");

/* ---------------------------------------------------------------- init -- */

function wire() {
  $("apply-folders").addEventListener("click", applyFolders);
  $("refresh-files").addEventListener("click", refreshFiles);
  $("overlay-toggle").addEventListener("change", toggleOverlay);
  $("load-page").addEventListener("click", loadPage);
  $("run-detect").addEventListener("click", runDetect);
  $("identify-toggle").addEventListener("change", () => {
    state.identifyOn = $("identify-toggle").checked;
    if (!state.identifyOn) hideNoteInfo();
    placeHotspots();
  });
  $("note-info-close").addEventListener("click", hideNoteInfo);
  // The hotspots are positioned in CSS pixels, so they must be re-laid out
  // whenever the image's displayed size changes.
  window.addEventListener("resize", placeHotspots);
  $("gabc-editor").addEventListener("input", scheduleRender);
  $("use-skeleton").addEventListener("click", () => {
    // On a page holding two chants the whole-page skeleton is not a chant:
    // it runs them together, headings and all, which is exactly what the
    // picker exists to avoid. Honour the chosen one, and default to the
    // first rather than handing back the run-on draft.
    const chants = state.chants || [];
    if (chants.length > 1) {
      const chosen =
        chants.find((c) => c.index === state.activeChant) || chants[0];
      useChant(chosen);
      return;
    }
    if (!state.skeleton) {
      $("detect-status").textContent = "run Detect first";
      return;
    }
    $("gabc-editor").value = state.skeleton;
    state.lastSkeletonInEditor = state.skeleton;
    renderGabc();
  });
  $("export-button").addEventListener("click", doExport);
  $("mark-done").addEventListener("click", markDone);
  $("skip-grego").addEventListener("click", () => setRawStatus("skip-grego"));
  $("skip-nochant").addEventListener("click", () => setRawStatus("skip-nochant"));
  $("continue-into").addEventListener("change", () => {
    $("continue-mode-label").classList.toggle("hidden", !$("continue-into").value);
  });

  loadConfig().then(refreshPartials).catch(() => {});
}

document.addEventListener("DOMContentLoaded", wire);
