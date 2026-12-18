// The page as text, the way it is on the screen right now.
//
// This one function is put into the page when the user presses the button, and
// at no other time. It only reads: it changes nothing on the page, and sends
// nothing anywhere itself. What it returns goes back to the popup, which shows
// the user how much there is before anything leaves the browser.
//
// It must stand alone (the browser copies it into the page as text), so
// everything it needs is inside it.
function privateAiExtract(limit) {
  const SKIP = /^(SCRIPT|STYLE|NOSCRIPT|TEMPLATE|HEAD|IFRAME|OBJECT|CANVAS|VIDEO|AUDIO|SVG|INPUT|SELECT)$/i;
  const HEADING = /^H([1-6])$/;
  const out = [];
  let line = "";
  let prefix = "";
  let keep = 0; // inside <pre>: lines are kept as they are

  const flush = () => {
    const text = keep ? line.replace(/\s+$/, "") : line.replace(/\s+/g, " ").trim();
    if (text) out.push(prefix + text);
    line = "";
    prefix = "";
  };

  function walk(node) {
    if (node.nodeType === 3) {
      if (!keep) { line += node.nodeValue; return; }
      const rows = node.nodeValue.split("\n");
      rows.forEach((row, i) => { if (i) flush(); line += row; });
      return;
    }
    if (node.nodeType !== 1) return;
    const tag = node.tagName.toUpperCase();
    if (SKIP.test(tag)) return;
    if (tag === "BR") { flush(); return; }
    const style = getComputedStyle(node);
    if (style.display === "none" || style.visibility === "hidden" || style.visibility === "collapse") return;
    if (tag === "IMG") {
      const alt = (node.getAttribute("alt") || "").replace(/\s+/g, " ").trim().slice(0, 200);
      if (alt) line += " [image: " + alt + "] ";
      return;
    }
    if (tag === "TEXTAREA") { // something the user is writing, perhaps the very thing they want read
      flush();
      for (const row of String(node.value || "").split("\n")) { line = row; flush(); }
      return;
    }
    const cell = style.display === "table-cell";
    const block = !cell && !/^(inline|contents|ruby)/.test(style.display);
    if (block) flush(); else if (cell) line += " | "; else if (style.display !== "inline" && style.display !== "contents") line += " ";
    const heading = HEADING.exec(tag);
    if (heading) prefix = "#".repeat(Number(heading[1])) + " ";
    else if (tag === "LI" || style.display === "list-item") prefix = "- ";
    if (tag === "PRE") keep++;

    // What is shown is the element's shadow tree if it has one, with its own children put into the slots.
    let kids = node.childNodes;
    if (tag === "SLOT") {
      const given = node.assignedNodes({ flatten: true });
      if (given.length) kids = given;
    } else if (node.shadowRoot) {
      kids = node.shadowRoot.childNodes;
    }
    for (const kid of kids) walk(kid);

    if (tag === "PRE") { flush(); keep--; }
    if (block) flush();
  }

  walk(document.body || document.documentElement);
  flush();
  const selected = String(window.getSelection ? window.getSelection() : "")
    .split("\n").map((row) => row.replace(/\s+/g, " ").trim()).filter(Boolean).join("\n");
  return {
    url: location.href,
    title: document.title,
    text: out.join("\n").slice(0, limit),
    selection: selected.slice(0, limit),
  };
}
