// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright 2026 dogfooter and contributors
// AGPL section 7(b) attribution applies. See NOTICE.
// AGPL section 7 additional permission for specified Meta components. See NOTICE.
// The first screen: the film that goes through the box and comes out as the mannequin, and the last few jobs.
// The style sheet moves the film, so no script runs while it goes by.
import {jobPath} from "./intake.js";
import {active} from "./stage.mjs";
import {lasting, timeLeft} from "./times.mjs";

const $ = id => document.getElementById(id);
const SHOWN = 4;                              // jobs
const LEFT = 3 * 60000;                       // milliseconds without a touch, and the screen was left on
const LOOP = 40, CELLS = LOOP + 24;           // pictures in one turn of the film, and with those that fill a wide screen
const FIRST = 20;                             // the picture that stands at the left when the film starts
const COLUMNS = 10, ROWS = 4, WIDTH = 360, HEIGHT = 270;       // docs/media/film-source.webp and film-mannequin.webp

// A picture of the sheets, without the pixel at its edges that a neighbour could shine through.
function picture(n, className) {
  const cell = document.createElement("i"), at = (i, size, count) => (i * size + 1) / ((count - 1) * size + 2) * 100 + "%";
  cell.className = className;
  cell.style.backgroundPosition = at(n % COLUMNS,WIDTH,COLUMNS) + " " + at(Math.floor(n / COLUMNS),HEIGHT,ROWS);
  return cell;
}

const write = (el, value) => {if (el.textContent !== value) el.textContent = value};
function part(tag, className, ...inside) {
  const el = document.createElement(tag);
  el.className = className;
  el.append(...inside);
  return el;
}

export class Opening {
  // `open(id)`: a job was chosen.
  constructor(t, decimal, open) {
    Object.assign(this,{t, decimal, open, still:false, left:false});
    this.tiles = new Map();
    // It goes to the right, so what comes later stands further left.
    for (const kind of ["source","mannequin"]) {
      $("film-" + kind).append(...Array.from({length:CELLS},(_,i) => picture((FIRST + LOOP - i % LOOP) % LOOP,kind)));
      $("sample-picture").append(picture(21,kind));
    }
    for (const type of ["pointermove","keydown","visibilitychange"]) document.addEventListener(type,() => this.here());
    this.here();
  }

  // The film stands still in a tab that nobody sees, and while this PC converts: both would use the graphics card.
  rest(still) {
    this.still = still;
    $("rail").classList.toggle("resting",still || this.left);
  }

  // It also stands still on a screen that was left on, and goes on when someone is back.
  here() {
    clearTimeout(this.leaving);
    this.leaving = setTimeout(() => {this.left = true; this.rest(this.still)},LEFT);
    if (!this.left) return;
    this.left = false;
    this.rest(this.still);
  }

  // `rows` as the server lists them, null before it has. `live` is the running job as it was last read.
  show(rows, live, busy) {
    const latest = (rows || []).slice(0,SHOWN).map(row => row.id !== live?.id ? row :
      {...row, state:live.state, percent:live.progress?.percent ?? null, remaining:live.progress?.remaining ?? null});
    $("latest").className = !rows ? "unknown" : latest.length ? "" : "none";
    const tiles = latest.map(row => this.tile(row,busy)), held = document.activeElement;
    this.tiles = new Map(latest.map((row,i) => [row.id,tiles[i]]));
    if (tiles.length === $("tiles").childElementCount && tiles.every((el,i) => el === $("tiles").children[i])) return;
    $("tiles").replaceChildren(...tiles);
    if (tiles.includes(held)) held.focus();
  }

  tile(row, busy) {
    let el = this.tiles.get(row.id);
    if (!el) {
      el = part("button","job",part("span","pic"),part("span","t",part("b",""),part("small","")));
      el.type = "button";
      el.onclick = () => this.open(row.id);
    }
    const [pic, text] = el.children, [name, about] = text.children, running = active(row);
    const shown = JSON.stringify([row.thumb,row.mannequin,row.range]);         // new when another part was cut or converted
    if (el.dataset.shown !== shown) {
      el.dataset.shown = shown;
      pic.replaceChildren(...["thumb","mannequin"].filter(kind => row[kind]).map(kind => {
        const image = new Image();
        image.alt = "";                                                        // the words beside it name the job
        image.className = kind;
        image.src = jobPath(row,"files/" + kind);
        image.onerror = () => image.remove();
        return image;
      }));
    }
    let bar = pic.querySelector("u");
    if (!running || row.percent === null) bar?.remove();
    else {
      if (!bar) pic.append(bar = document.createElement("u"));
      bar.style.width = row.percent + "%";
    }
    el.classList.toggle("run",running);
    el.disabled = busy;
    write(name,row.name || this.t("unnamed"));
    // Where they take two lines, the lines break between them.
    const words = [this.state(row),...this.details(row)];
    if (about.textContent !== words.join(" · ")) {
      about.replaceChildren(...words.flatMap((value,i) => i ? [" · ",part("span","",value)] : [part("em","",value)]));
    }
    return el;
  }

  state(row) {
    const {t} = this;
    if (row.state === "queued") return t("tileQueued");
    if (active(row)) return row.percent === null ? t("processing") : t("converting",{n:row.percent});
    return t({needs_user:"tilePick", done:"done", failed:"tileFailed"}[row.state] || "tileStopped");
  }

  // Only what the server has said already.
  details(row) {
    const {t} = this;
    if (active(row)) return Number.isFinite(row.remaining) ? [timeLeft(t,row.remaining)] : [];
    return [...(row.people > 1 ? [t("peopleCount",{n:row.people})] : []),
      t("secondsOnly",{s:this.decimal(Math.round((row.range.end - row.range.start) * 100) / 100)}),
      ...(row.took !== null ? [t("tileTook",{t:lasting(t,row.took)})] : [])];
  }
}
