// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright 2026 dogfooter and contributors
// AGPL section 7(b) attribution applies. See NOTICE.
// AGPL section 7 additional permission for specified Meta components. See NOTICE.
// Self-contained studio illustration. Only numeric geometry and local constants enter the SVG.
let svgIndex = 0;
function still(mode="source") {
  const rig = mode === "rig", id = "fig" + (++svgIndex);
  const grad = (key, colors, rotation=0) => '<linearGradient id="'+id+key+'" gradientTransform="rotate('+rotation+' .5 .5)">'+
    colors.map((c,i)=>'<stop offset="'+i/(colors.length-1)+'" stop-color="'+c+'"/>').join("")+'</linearGradient>';
  const url = key=>"url(#"+id+key+")";
  const windowGrid=Array.from({length:8},(_,i)=>'<g transform="translate('+(i*106-30)+',0)"><path d="M0 0H97V249H0Z" fill="'+url("glass")+'"/><path d="M0 170H97M48 0V249M0 56H97" stroke="#726454" stroke-width="4"/><path d="M3 4H94V245H3Z" fill="none" stroke="#fff6de" stroke-width="3" opacity=".55"/></g>').join("");
  const boards=Array.from({length:17},(_,i)=>'<path d="M'+(i*50)+' 310L'+(i*110-480)+' 470"/>').join("");
  const hall='<rect width="800" height="450" fill="#866d57"/>'+windowGrid+
    '<path d="M0 248H800V312H0Z" fill="'+url("wall")+'"/><path d="M0 253H800M0 309H800" stroke="#684c39" stroke-width="8"/>'+
    '<path d="M0 0H70V307H0ZM730 0H800V307H730ZM162 0H185V310H162ZM610 0H634V310H610Z" fill="#584947"/>'+
    '<path d="M0 222H800M0 226H800" stroke="#926147" stroke-width="6"/><path d="M0 219H800" stroke="#fde3a4" stroke-width="3"/>'+
    '<path d="M0 315H800V450H0Z" fill="'+url("floor")+'"/><path d="M50 450L310 311H439L259 450ZM355 450L540 311H606L465 450ZM518 450L665 311H793L699 450Z" fill="#ffe5b8" opacity=".48"/>'+
    '<g fill="none" stroke="#654332" opacity=".24">'+boards+'<path d="M0 325H800M0 343H800M0 364H800M0 392H800M0 427H800"/></g>'+
    '<path d="M0 0H400L0 360Z" fill="#ffedd9" opacity=".16"/>';
  const mesh='<rect width="800" height="450" fill="'+url("night")+'"/><g fill="none" stroke="#6490ab" opacity=".35">'+boards+
    '<path d="M0 310H800M0 321H800M0 336H800M0 356H800M0 385H800M0 426H800M400 0V450" /></g>'+
    '<ellipse cx="393" cy="389" rx="179" ry="19" fill="none" stroke="#97e9ff" stroke-width="2" opacity=".32"/>';
  function actor(mannequin, other=false) {
    const base=mannequin?url("silver"):other?"#357177":url("orange");
    const dark=mannequin?"#86a5bb":other?"#215461":"#a4341b";
    const trouser=mannequin?url("silver"):url("pants");
    const sole=mannequin?"#7097ac":"#f3e7cc";
    const skin=mannequin?url("silver"):other?"#af7153":"#be7951";
    const joint=(x,y,r)=>mannequin?'<circle cx="'+x+'" cy="'+y+'" r="'+r+'" fill="#354b60" stroke="#6dd3ff" stroke-width="2"/>':"";

    return '<ellipse cx="398" cy="390" rx="125" ry="9" opacity=".25" fill="#161620"/>'+
      '<g class="dancer"><g class="leg-a">'+
      '<path d="M388 200L362 198Q339 237 339 275L293 368L312 376L378 296L405 231Z" fill="'+trouser+'"/>'+
      '<path d="M367 231L357 278L310 365L333 337L375 289L395 237Z" fill="#364859" opacity=".4"/>'+
      '<path d="M296 364L314 371L310 388H265L265 382L287 376Z" fill="'+sole+'"/>'+
      '<path d="M268 389H311L312 384H266Z" fill="#243440"/>'+joint(356,282,11)+
      '</g><g class="leg-b"><path d="M380 209L413 202L463 268L510 371L491 377L428 291L371 243Z" fill="'+trouser+'"/>'+
      '<path d="M407 246L447 285L489 368L427 290L379 245Z" opacity=".34" fill="#192537"/>'+
      '<path d="M492 372L509 365L520 377L545 383V390H493Z" fill="'+sole+'"/>'+
      '<path d="M492 388H545" stroke="#283540" stroke-width="4"/>'+joint(445,279,12)+joint(391,212,17)+
      '</g><g class="torso"><path d="M363 109L368 86L389 83L386 115Z" fill="'+skin+'"/>'+
      '<g class="arm-a"><path d="M360 110L315 135L244 120L241 138L317 163L373 139Z" fill="'+base+'"/>'+
      '<path d="M241 121L223 115L202 119L216 126L207 132L222 132L242 138Z" fill="'+skin+'"/>'+
      '<path d="M252 135L319 151L346 133L320 162Z" fill="'+dark+'" opacity=".7"/>'+joint(315,148,9)+'</g>'+
      '<g class="arm-b"><path d="M403 110L473 101L538 50L554 66L485 132L410 143Z" fill="'+base+'"/>'+
      '<path d="M538 50L542 38L565 27L557 43L576 40L555 65Z" fill="'+skin+'"/>'+
      '<path d="M420 132L481 122L527 85L486 132L407 143Z" fill="'+dark+'"/>'+joint(479,116,10)+'</g>'+
      '<path d="M368 104Q377 118 388 104L416 110Q437 125 413 166L418 212Q382 226 349 212L358 177L340 119Z" fill="'+base+'"/>'+
      '<path d="M355 158L366 175L406 187L373 184L351 211L363 172Z" fill="'+dark+'" opacity=".7"/>'+
      '<path d="M361 111L373 128L407 112L383 151Z" fill="#fff3cb" opacity=".24"/>'+
      '<path d="M350 207Q381 214 418 204L416 216L351 218Z" fill="'+dark+'"/>'+joint(352,122,11)+joint(413,120,11)+
      '<path d="M357 65Q354 40 379 40Q400 40 402 60L405 72L399 75L395 91L379 96L360 81Z" fill="'+skin+'"/>'+
      (mannequin?'<path d="M359 60L381 70L400 60L397 81L378 94L361 80Z" fill="#95b7c9" opacity=".55"/>':
       '<path d="M359 82Q345 65 352 47Q357 34 380 35Q403 37 402 57L382 55L374 73L368 69L368 86Z" fill="#252535"/>'+
       '<path d="M383 42Q354 22 342 43Q324 58 296 52Q318 70 341 65L359 52Z" fill="#272333"/>'+
       '<path d="M393 64L398 65" stroke="#432f2e" stroke-width="3"/><path d="M384 86L393 82" fill="none" stroke="#8a4d39" stroke-width="2"/>')+
      '</g></g>';
  }
  return '<svg class="still" viewBox="0 0 800 450" xmlns="http://www.w3.org/2000/svg" aria-hidden="true"><defs>'+
    grad("glass",["#9cb5b9","#ede4c9","#fff1ce"],90)+grad("wall",["#af886b","#9a775b"],90)+
    grad("floor",["#a87953","#deb687","#b47656"],90)+grad("orange",["#a83220","#ff5822","#ff8632"],20)+
    grad("silver",["#6c8eab","#edfaff","#92b4d1"],12)+grad("night",["#112033","#2c4459","#172434"],90)+
    grad("pants",["#202233","#414154","#24293b"],12)+'</defs>'+
    (rig?mesh:hall)+(rig?"":'<g transform="translate(357 96) scale(.68)">'+actor(false,true)+'</g>')+
    actor(rig)+'</svg>';
}

export function studio() {
  const backdrop = document.getElementById("backdrop");
  backdrop.innerHTML = still();
  const thumbs = document.getElementById("thumbnails");
  thumbs.innerHTML = still() + still("rig");
  for (const image of document.querySelectorAll(".premiere .still")) {
    image.setAttribute("preserveAspectRatio","xMidYMid slice");
  }
}

export function example(container) {
  container.innerHTML = still() + still("rig");
  const actors = [...container.querySelectorAll(".dancer")].map(el => ({
    el, torso:el.querySelector(".torso"), a:el.querySelector(".arm-a"), b:el.querySelector(".arm-b"),
    left:el.querySelector(".leg-a"), right:el.querySelector(".leg-b")
  }));
  return seconds => {
    const phase = seconds * Math.PI * 2 / 5;
    const weight = Math.sin(phase), lift = Math.sin(phase * 2);
    for (const body of actors) {
      body.el.setAttribute("transform", "translate(" + 34 * weight + " " + 4 * Math.abs(lift) + ")");
      body.torso.setAttribute("transform","rotate(" + 6 * weight + " 389 213)");
      body.left.setAttribute("transform","rotate(" + 10 * Math.max(0,weight) + " 365 209)");
      body.right.setAttribute("transform","rotate(" + 10 * Math.min(0,weight) + " 401 209)");
      body.a.setAttribute("transform","rotate(" + 26 * lift + " 361 124)");
      body.b.setAttribute("transform","rotate(" + 25 * (1 - Math.cos(phase*2)) + " 408 124)");
    }
  };
}
