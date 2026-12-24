// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright 2026 dogfooter and contributors
// AGPL section 7(b) attribution applies. See NOTICE.
// AGPL section 7 additional permission for specified Meta components. See NOTICE.
// The clip as a strip of film, one row for each person. A frame is dark at first, grey once the clip was looked through
// and in colour where the person was followed. Then their joints come up, and the bones at last.
import {color, dots, fitted, LIME, pen, skeleton, trace} from "./draw.js";

const FILTER = {dark:"grayscale(1) brightness(.17)", gray:"grayscale(1) brightness(.42)", joints:"grayscale(.7) brightness(.3)"};
const VEIL = {dark:.83, gray:.58, joints:.7};            // for a browser whose canvas has no filters
const filters = "filter" in CanvasRenderingContext2D.prototype;
const between = (n, low, high) => Math.max(low,Math.min(high,n));

function bounds(line) {
  const xs = line.map(p => p[0]), ys = line.map(p => p[1]);
  return [Math.min(...xs),Math.min(...ys),Math.max(...xs),Math.max(...ys)];
}

export class Film {
  constructor(canvas) {
    this.canvas = canvas;
    this.clear();
  }

  // `wide`: the width of the clip for a height of 1. `point`: where the only person was clicked.
  clear(wide = 1, point = null) {
    this.wide = wide;
    this.point = point;
    this.places = [];          // the frames that are kept for this strip
    this.people = [];          // what is known at them: outline, marks and joints by frame
    this.pictures = new Map();
    this.forget();
  }

  forget() {
    this.layers = new Map();
    this.size = "";
    this.tall = 0;
  }

  know(places, people) {
    if (String(places) !== String(this.places)) this.forget();
    this.places = places;
    this.people = people;
    this.cells = null;
  }

  // The next place without its picture. Those of the cells come first, the others are for the motion at the end.
  wanted() {
    return [...(this.cells || []).flat().map(cell => cell.at),...this.places].find(at => !this.pictures.has(at));
  }

  // Every cell of a row is cut out around its person, in heights of the picture. One person keeps the same size in all of
  // them, so that coming closer and walking away stay visible. A cell that was not reached yet is cut like the one before.
  cut(row, count, w, h, many) {
    const {wide, places} = this, lines = this.people[row]?.outline || {};
    const known = places.map(at => lines[at]).filter(line => line?.length > 2);
    if (!many) {
      const heights = known.map(line => {const [,top,,bottom] = bounds(line); return bottom - top}).sort((a,b) => a - b);
      const tall = between((heights[Math.floor(heights.length * .85)] || 1) * 1.3,.42,1);
      if (known.length === places.length || Math.abs(tall - this.tall) > .08 * this.tall) this.tall = tall;
    }
    let last = known[0] || (this.point && !many ? [this.point] : [[0,0],[1,1]]);
    return Array.from({length:count},(_,j) => {
      const at = places[between(Math.round((j + .5) / count * places.length - .5),0,places.length - 1)];
      if (lines[at]?.length > 2) last = lines[at];
      const [x0,y0,x1,y1] = bounds(last), shape = w / count / h;
      const cw = Math.min(wide,(many ? Math.min(1,Math.max(y1 - y0,60 / 270) * 1.12) : this.tall) * shape), ch = cw / shape;
      return {at, w:cw, h:ch, x:between((x0 + x1) / 2 * wide - cw / 2,0,wide - cw),
        y:between((y0 + y1) / 2 - ch / 2,0,Math.max(0,1 - ch))};
    });
  }

  // One kind of a whole row. Only the cells that have changed are drawn again.
  layer(kind, row, w, h, many) {
    const id = kind + row, person = this.people[row] || {}, cells = this.cells[row];
    if (!this.layers.has(id)) {
      const canvas = document.createElement("canvas");
      canvas.width = w;
      canvas.height = h;
      this.layers.set(id,{canvas, drawn:[]});
    }
    const {canvas,drawn} = this.layers.get(id), ctx = pen(canvas);
    ctx.imageSmoothingQuality = "high";
    cells.forEach((cell,j) => {
      const picture = this.pictures.get(cell.at), points = ["marks","joints"].includes(kind) ? person[kind]?.[cell.at] : null;
      const line = kind === "joints" && many ? person.outline?.[cell.at] : null;
      const now = [!!picture,cell.at,...[cell.x,cell.y,cell.w].map(n => n.toFixed(3)),!!points,!!line].join();
      if (drawn[j] === now) return;
      drawn[j] = now;
      const x = Math.round(j * w / cells.length), wide = w / cells.length, right = Math.round((j + 1) * w / cells.length) - 1;
      ctx.save();
      ctx.beginPath();
      ctx.rect(x,0,right - x,h);
      ctx.clip();
      ctx.fillStyle = "#16191e";
      ctx.fillRect(x,0,wide,h);
      if (picture) {
        const sx = picture.width / this.wide, sy = picture.height;
        if (filters && FILTER[kind]) ctx.filter = FILTER[kind];
        ctx.drawImage(picture,cell.x * sx,cell.y * sy,cell.w * sx,cell.h * sy,x,0,wide,h);
        if (filters) ctx.filter = "none";
        else if (FILTER[kind]) {
          ctx.fillStyle = `rgba(10,11,14,${VEIL[kind]})`;
          ctx.fillRect(x,0,wide,h);
        }
      }
      const map = p => [x + (p[0] * this.wide - cell.x) / cell.w * wide,(p[1] - cell.y) / cell.h * h];
      const unit = Math.max(1.2,h / 74);
      if (line?.length > 2) {                       // bones are too thin to see among several people
        trace(ctx,line,map);
        ctx.fillStyle = color(row + 1,true);
        ctx.fill();
      } else if (points && kind === "marks") dots(ctx,points,map,unit * .95);
      else if (points) skeleton(ctx,points,map,unit * 1.05);
      ctx.restore();
    });
    return canvas;
  }

  // `rows`, in shares of the clip: looked (0 to 1), color, marks and joints ([from, to] or null), again (0 to 1, null
  // without a second look), at (the frame being worked on, or null), failed.
  draw(rows) {
    const {canvas} = this, many = rows.length > 1;
    if (!canvas.clientWidth || !canvas.clientHeight || !rows.length) return;
    fitted(canvas);
    const W = canvas.width, H = canvas.height, ctx = pen(canvas), scale = W / canvas.clientWidth, gap = many ? 5 * scale : 0;
    const bar = Math.round((many ? 3 : 5) * scale), foot = bar + Math.round(3 * scale);
    const h = Math.max(1,Math.floor((H - gap * (rows.length - 1)) / rows.length) - foot);
    const count = Math.min(Math.max(4,Math.round(W / (h * (many ? .8 : .6)))),this.places.length || 40);
    const size = [W,h,count,rows.length].join();
    if (size !== this.size) {
      this.forget();
      this.size = size;
      this.cells = null;
    }
    ctx.clearRect(0,0,W,H);
    if (this.places.length) this.cells ??= rows.map((_,row) => this.cut(row,count,W,h,many));
    rows.forEach((row,p) => {
      const y = Math.round(p * (h + foot + gap));
      const wipe = (kind, [from,to]) => {
        const a = Math.round(from * W), b = Math.round(to * W);
        if (b > a && this.cells) ctx.drawImage(this.layer(kind,p,W,h,many),a,0,b - a,h,a,y,b - a,h);
      };
      wipe("dark",[row.looked,1]);
      wipe("gray",[0,row.looked]);
      const kinds = many ? ["color","joints"] : ["color","marks","joints"];      // dots would cover a person this small
      if (!row.failed) for (const kind of kinds) if (row[kind]) wipe(kind,row[kind]);
      if (row.again !== null) {                     // one person is checked from the end, so this fills from the right
        const top = y + h + foot - bar, filled = (row.failed ? 0 : row.again) * W;
        ctx.fillStyle = "#36383d";
        ctx.fillRect(0,top,W,bar);
        ctx.fillStyle = many ? color(p + 1,true) : LIME;
        ctx.fillRect(many ? 0 : W - filled,top,filled,bar);
      }
      if (row.at === null || row.failed) return;
      const x = between(row.at * W,scale,W - scale);
      ctx.fillStyle = "#fff";
      ctx.fillRect(x - scale,y,2 * scale,h);
      if (many) return;
      ctx.beginPath();
      ctx.moveTo(x - 6 * scale,y);
      ctx.lineTo(x + 6 * scale,y);
      ctx.lineTo(x,y + 8 * scale);
      ctx.fill();
    });
  }
}
