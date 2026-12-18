// Small progressive enhancement. Every page works without this file; with it, forms
// marked data-swap update their part of the page in place, the search box updates
// results as you type, and data-copy buttons copy text. Requests it sends carry
// HX-Request: true, so the server answers with a fragment instead of a redirect.
"use strict";
// form.getAttribute("action"), never form.action: these forms have an input named
// "action", and form.action would return that input instead of the URL.

function swap(selector, html) {
  const target = document.querySelector(selector);
  if (!target) return;
  const tpl = document.createElement("template");
  tpl.innerHTML = html.trim();
  target.replaceWith(...tpl.content.childNodes);
}

document.addEventListener("submit", async (event) => {
  const form = event.target;
  if (!(form instanceof HTMLFormElement) || !form.dataset.swap) return;
  event.preventDefault();
  const button = event.submitter;
  if (button) button.disabled = true;
  try {
    const body = new FormData(form, button || undefined);
    const response = await fetch(form.getAttribute("action"), { method: "POST", body, headers: { "HX-Request": "true" } });
    const html = await response.text();
    if (response.ok) swap(form.dataset.swap, html);
    else alert(new DOMParser().parseFromString(html, "text/html").body.innerText.trim() || "That didn't work.");
  } catch (err) {
    form.submit();  // fall back to an ordinary request
  } finally {
    if (button) button.disabled = false;
  }
});

let searchTimer = null;
let searchSeq = 0;
document.addEventListener("input", (event) => {
  const form = event.target.closest && event.target.closest("form[data-live]");
  if (!form) return;
  clearTimeout(searchTimer);
  searchTimer = setTimeout(async () => {
    const params = new URLSearchParams(new FormData(form));
    const url = form.getAttribute("action") + "?" + params;
    const seq = ++searchSeq;
    const response = await fetch(url, { headers: { "HX-Request": "true" } });
    if (seq !== searchSeq || !response.ok) return;  // a newer search has started
    document.querySelector(form.dataset.live).innerHTML = await response.text();
    history.replaceState(null, "", "/search?" + params);
  }, 300);
});

document.addEventListener("click", async (event) => {
  const button = event.target.closest && event.target.closest("[data-copy]");
  if (!button) return;
  const text = document.querySelector(button.dataset.copy).innerText;
  await navigator.clipboard.writeText(text);
  const label = button.textContent;
  button.textContent = "Copied";
  setTimeout(() => (button.textContent = label), 1500);
});
