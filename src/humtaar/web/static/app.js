// Small progressive enhancement; every page works without this file.
//   data-live      the box updates the page as you type
//   data-swap      a form replaces its own part of the page
//   data-into      a form puts its reply in another part of the page
//   data-copy      copies the text of an element
//   data-copy-url  copies what a link points to, instead of downloading it
// Requests sent here carry HX-Request: true, so the server answers with a fragment.
"use strict";

function post(form, button) {
  // form.getAttribute("action"), never form.action: these forms have an input named
  // "action", and form.action would return that input instead of the URL.
  return fetch(form.getAttribute("action"),
    { method: "POST", body: new FormData(form, button || undefined), headers: { "HX-Request": "true" } });
}

document.addEventListener("submit", async (event) => {
  const form = event.target;
  const { swap, into, busy, live } = form.dataset;
  if (live) { event.preventDefault(); update(form); return; }
  if (!swap && !into) return;
  event.preventDefault();
  const button = event.submitter;
  const target = document.querySelector(swap || into);
  if (button) button.disabled = true;
  if (into && busy) target.textContent = busy;
  try {
    const response = await post(form, button);
    const html = await response.text();
    if (into) {
      target.innerHTML = html;
    } else if (response.ok) {
      const tpl = document.createElement("template");
      tpl.innerHTML = html.trim();
      const open = target.querySelector("details[open]");
      target.replaceWith(tpl.content);
      const fresh = document.querySelector(swap + " > details");
      if (open && fresh) fresh.open = true;
    } else {
      alert(new DOMParser().parseFromString(html, "text/html").body.textContent.trim() || "That didn't work.");
    }
  } catch (err) {
    if (into) target.textContent = "Humtaar isn't running any more. Start it again.";
    else alert("Humtaar isn't running any more. Start it again.");
  } finally {
    if (button) button.disabled = false;
  }
});

let timer = null;
let latest = 0;
async function update(form) {
  clearTimeout(timer);
  const q = form.elements.q.value.trim();
  const url = form.getAttribute("action") + (q ? "?" + new URLSearchParams({ q }) : "");
  const mine = ++latest;
  const response = await fetch(url, { headers: { "HX-Request": "true" } });
  if (mine !== latest || !response.ok) return;  // something newer was typed
  const html = await response.text();
  if (mine !== latest) return;
  document.querySelector(form.dataset.live).innerHTML = html;
  history.replaceState(null, "", url);
}
document.addEventListener("input", (event) => {
  const form = event.target.closest("form[data-live]");
  if (!form) return;
  clearTimeout(timer);
  timer = setTimeout(() => update(form), 300);
});

async function copy(text) {
  try {
    if (window.ClipboardItem) {
      // Handing over a promise keeps the click's permission while the text is fetched.
      const blob = Promise.resolve(text).then((t) => new Blob([t], { type: "text/plain" }));
      await navigator.clipboard.write([new ClipboardItem({ "text/plain": blob })]);
    } else {
      await navigator.clipboard.writeText(await text);
    }
  } catch (err) {  // blocked, or an older browser
    const area = document.createElement("textarea");
    area.value = await text;
    document.body.append(area);
    area.select();
    const copied = document.execCommand("copy");
    area.remove();
    if (!copied) throw err;
  }
}
document.addEventListener("click", async (event) => {
  const button = event.target.closest("[data-copy], [data-copy-url]");
  if (!button) return;
  event.preventDefault();
  const label = button.dataset.label || (button.dataset.label = button.textContent);
  const url = "copyUrl" in button.dataset ? button.href : null;
  try {
    await copy(url ? fetch(url).then((r) => { if (!r.ok) throw new Error(r.status); return r.text(); })
      : document.querySelector(button.dataset.copy).innerText);
    button.textContent = "Copied";
  } catch (err) {
    button.textContent = url ? "Downloaded" : "Couldn't copy";
    if (url) location.href = url;  // the same text, as a file
  }
  setTimeout(() => (button.textContent = label), 1500);
});
