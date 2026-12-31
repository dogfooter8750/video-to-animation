// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright 2026 dogfooter and contributors
// AGPL section 7(b) attribution applies. See NOTICE.
// AGPL section 7 additional permission for specified Meta components. See NOTICE.
// A frame of the clip, and over it the outline and the joints of the people in it. Everything arrives in shares of the
// picture's width and height (docs/local-api.md).
import {palette} from "./stage.mjs";

export const LIME = "#e4ed6b";
const DARK = "#0a0b0ecc", SIDE = ["#ffffff",LIME,"#8fc7ff"];      // the middle, the left and the right of a body
const NECK = 23;                                                  // between the shoulders, after the joints that are sent
const BONES = [[0,NECK,0],[NECK,5,1],[NECK,6,2],[5,7,1],[7,9,1],[6,8,2],[8,10,2],[5,11,1],[6,12,2],[11,12,0],
  [11,13,1],[13,15,1],[15,17,1],[12,14,2],[14,16,2],[16,20,2]];
const DOTS = [0,...Array.from({length:12},(_,i) => i + 5),17,20,NECK];

export const color = (n, many) => many ? palette[(n - 1) % palette.length] : LIME;
const necked = points => [...points,[0,1].map(i => (points[5][i] + points[6][i]) / 2)];

// Drawn by the processor. The conversion beside it needs the graphics memory.
export const pen = canvas => canvas.getContext("2d",{willReadFrequently:true});

// A canvas gets as many pixels as it is shown with. True when that has changed.
export function fitted(canvas) {
  const scale = Math.min(2,window.devicePixelRatio || 1);
  const width = Math.round(canvas.clientWidth * scale), height = Math.round(canvas.clientHeight * scale);
  if (canvas.width === width && canvas.height === height) return false;
  canvas.width = width;
  canvas.height = height;
  return true;
}

export function trace(ctx, line, map) {
  const n = line.length;
  ctx.beginPath();
  for (let i = 0; i <= n; i++) {
    const a = map(line[i % n]), b = map(line[(i + 1) % n]), x = (a[0] + b[0]) / 2, y = (a[1] + b[1]) / 2;
    if (i) ctx.quadraticCurveTo(a[0],a[1],x,y);
    else ctx.moveTo(x,y);
  }
  ctx.closePath();
}

export function dots(ctx, points, map, radius) {
  const all = necked(points);
  for (const i of DOTS) {
    const [x,y] = map(all[i]);
    for (const [r,fill] of [[radius * 1.35,DARK],[radius,"#fff"]]) {
      ctx.beginPath();
      ctx.arc(x,y,r,0,7);
      ctx.fillStyle = fill;
      ctx.fill();
    }
  }
}

export function skeleton(ctx, points, map, width, sides = SIDE) {
  const all = necked(points);
  ctx.lineCap = "round";
  for (const over of [false,true]) for (const [a,b,side] of BONES) {
    ctx.strokeStyle = over ? sides[side] : DARK;
    ctx.lineWidth = over ? width : width * 1.9;
    ctx.beginPath();
    ctx.moveTo(...map(all[a]));
    ctx.lineTo(...map(all[b]));
    ctx.stroke();
  }
  dots(ctx,points,map,width * .95);
}

// Each finger is one line from its tip to the wrist: four points for each of the five, and the wrist is the last one.
function fingers(ctx, hands, map, width, sides) {
  ctx.lineCap = ctx.lineJoin = "round";
  for (const over of [false,true]) hands.forEach((points,hand) => {
    if (!points) return;
    ctx.strokeStyle = over ? sides[hand + 1] : DARK;
    ctx.lineWidth = over ? width : width * 1.9;
    ctx.beginPath();
    for (let tip = 0; tip < 20; tip += 4) {
      ctx.moveTo(...map(points[tip]));
      for (const i of [tip + 1,tip + 2,tip + 3,20]) ctx.lineTo(...map(points[i]));
    }
    ctx.stroke();
  });
}

// The left eye, the right one, the eyebrows in the same order, the lips from outside and from inside: the side of each line,
// and whether it ends where it began.
const FACE = [[1,true],[2,true],[1,false],[2,false],[0,true],[0,true]];

function features(ctx, lines, map, width, sides) {
  ctx.lineCap = ctx.lineJoin = "round";
  for (const over of [false,true]) FACE.forEach(([side,closed],i) => {
    ctx.strokeStyle = over ? sides[side] : DARK;
    ctx.lineWidth = over ? width : width * 1.9;
    ctx.beginPath();
    lines[i].forEach((point,k) => k ? ctx.lineTo(...map(point)) : ctx.moveTo(...map(point)));
    if (closed) ctx.closePath();
    ctx.stroke();
  });
}

function badge(ctx, n, [x,y], radius, fill) {
  ctx.beginPath();
  ctx.arc(x,y - radius * 1.25,radius,0,7);
  ctx.fillStyle = fill;
  ctx.fill();
  ctx.fillStyle = "#111";
  ctx.font = `800 ${radius * 1.25}px system-ui`;
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.fillText(n,x,y - radius * 1.2);
}

// `picture` fills `box`. `people`: {n, outline, marks, joints, hands, face, point}, each only when it is known. A face
// that was looked for and not found is null.
export function scene(ctx, box, picture, people, many) {
  const put = () => {if (picture) ctx.drawImage(picture,box.x,box.y,box.w,box.h)};
  const map = p => [box.x + p[0] * box.w,box.y + p[1] * box.h];
  ctx.imageSmoothingQuality = "high";
  put();
  if (!people.length) return;
  const unit = Math.max(2,box.h / 190), posed = people.some(p => p.joints || p.hands || p.face !== undefined);
  ctx.save();
  ctx.beginPath();
  ctx.rect(box.x,box.y,box.w,box.h);
  ctx.clip();
  if (posed || people.some(p => p.outline || p.marks)) {
    ctx.fillStyle = posed ? "#0a0b0ea8" : "#0a0b0e7d";
    ctx.fillRect(box.x,box.y,box.w,box.h);
  }
  for (const {n,outline,marks,joints,hands,face} of people) {
    const sides = many ? Array(3).fill(color(n,many)) : SIDE;
    if (outline?.length > 2) {
      ctx.save();                                    // the person stays bright, and a little less under the bones
      trace(ctx,outline,map);
      ctx.clip();
      ctx.globalAlpha = joints ? .55 : 1;
      put();
      ctx.restore();
      if (!joints) {
        trace(ctx,outline,map);
        ctx.lineJoin = "round";
        for (const [stroke,width] of [["#0a0b0e99",1.9],[color(n,many),1]]) {
          ctx.strokeStyle = stroke;
          ctx.lineWidth = unit * width;
          ctx.stroke();
        }
      }
    }
    if (joints) skeleton(ctx,joints,map,unit * 1.25,sides);
    else if (marks) dots(ctx,marks,map,unit * 1.5);
    if (hands) fingers(ctx,hands,map,unit * .65,sides);
    if (face) features(ctx,face,map,Math.max(1,unit * .4),sides);
  }
  for (const {n,outline,marks,joints,hands = [],face,point} of people) {
    const shape = [outline,joints,marks,...hands,...(face || [])].find(points => points?.length);
    const radius = Math.max(8,box.h * .026);
    if (shape && many) badge(ctx,n,map(shape.reduce((a,b) => b[1] < a[1] ? b : a)),radius,color(n,many));
    if (shape || !point) continue;
    const [x,y] = map(point);                        // where someone was clicked, before anything has been found there
    for (const [r,fill] of [[radius * 1.3,"#0a0b0e99"],[radius * 1.15,"#fff"],[radius * .85,color(n,true)]]) {
      ctx.beginPath();
      ctx.arc(x,y,r,0,7);
      ctx.fillStyle = fill;
      ctx.fill();
    }
  }
  ctx.restore();
}

// The largest box of the picture's shape inside the canvas.
export function inside(canvas, width, height) {
  const scale = Math.min(canvas.width / width,canvas.height / height);
  return {x:(canvas.width - width * scale) / 2, y:(canvas.height - height * scale) / 2, w:width * scale, h:height * scale};
}
