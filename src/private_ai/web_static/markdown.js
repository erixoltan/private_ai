"use strict";
// Markdown, as models write it, turned into page elements for the formatted
// view. The elements are built one by one and text is only ever set as text:
// nothing the model wrote is parsed as HTML, so it cannot add a script, a
// style or an element of its own choosing. Images are shown as links, since
// the page loads nothing from the internet.

const renderMarkdown = (() => {
  const make = (tag, className) => {
    const node = document.createElement(tag);
    if (className) node.className = className;
    return node;
  };

  // ---- within a line: code, links, bold, italic, struck out ----

  const INLINE = new RegExp(
    [
      /\\([\\`*_{}[\]()#+\-.!~|>])/, // 1: a character escaped with a backslash
      /(`+)([\s\S]*?[^`])\2(?!`)/, // 3: code
      /(!?)\[([^\]\n]*)\]\(\s*<?([^\s()<>]+(?:\([^\s()<>]*\)[^\s()<>]*)*)>?(?:\s+"[^"\n]*")?\s*\)/, // 4 5 6: link or image
      /\*\*(?!\*)(?=\S)([\s\S]*?\S)\*\*/, // 7: bold
      /(?<![A-Za-z0-9_])__(?=\S)([\s\S]*?\S)__(?![A-Za-z0-9_])/, // 8: bold
      /~~(?=\S)([\s\S]*?\S)~~/, // 9: struck out
      /(?<![\w*\\])\*(?=[^\s*])([^*]*?[^\s*\\])\*(?![\w*])/, // 10: italic; not the stars in 2*3*4
      /(?<![A-Za-z0-9_])_(?=[^\s_])([^_]*?[^\s_])_(?![A-Za-z0-9_])/, // 11: italic
      /(https?:\/\/(?:[^\s<>()]|\([^\s<>()]*\))+)/, // 12: a bare address
      /\*\*\*(?=\S)([\s\S]*?\S)\*\*\*/, // 13: bold and italic
    ]
      .map((r) => r.source)
      .join("|"),
    "g",
  );

  function link(address, into) {
    // Only addresses that open a web page or a mail window become links.
    if (!/^(https?:\/\/|mailto:)/i.test(address)) return null;
    const a = make("a");
    a.href = address;
    a.target = "_blank";
    a.rel = "noopener noreferrer";
    into.append(a);
    return a;
  }

  function plain(text, into) {
    const lines = text.split("\n");
    lines.forEach((line, i) => {
      if (i) into.append(make("br"));
      if (line) into.append(line);
    });
  }

  function inline(text, into, inLink, depth = 0) {
    if (depth > 8) return plain(text, into);
    let at = 0;
    for (const m of text.matchAll(INLINE)) {
      if (m[12] !== undefined && inLink) continue;
      plain(text.slice(at, m.index), into);
      at = m.index + m[0].length;
      const wrap = (tag, inner) => {
        const node = make(tag);
        inline(inner, node, inLink, depth + 1);
        into.append(node);
      };
      if (m[1] !== undefined) into.append(m[1]);
      else if (m[3] !== undefined) {
        const code = make("code");
        code.textContent = m[3].replace(/\n/g, " ").replace(/^ (.*) $/, "$1");
        into.append(code);
      } else if (m[6] !== undefined) {
        const a = inLink ? null : link(m[6], into);
        if (!a) plain(m[0], into);
        else if (m[4]) a.textContent = m[5] || m[6]; // an image: its description, linked
        else inline(m[5] || m[6], a, true, depth + 1);
      } else if (m[7] !== undefined) wrap("strong", m[7]);
      else if (m[8] !== undefined) wrap("strong", m[8]);
      else if (m[9] !== undefined) wrap("del", m[9]);
      else if (m[10] !== undefined) wrap("em", m[10]);
      else if (m[11] !== undefined) wrap("em", m[11]);
      else if (m[13] !== undefined) {
        const strong = make("strong");
        const em = make("em");
        inline(m[13], em, inLink, depth + 1);
        strong.append(em);
        into.append(strong);
      } else {
        // Punctuation after an address belongs to the sentence, not to the address.
        const address = m[12].replace(/[.,;:!?'"*_`\]]+$/, "");
        link(address, into).textContent = address;
        at -= m[12].length - address.length;
      }
    }
    plain(text.slice(at), into);
  }

  // ---- lines: headings, lists, code, quotes, tables, paragraphs ----

  const FENCE = /^ {0,3}(`{3,}|~{3,})(.*)$/;
  const HEADING = /^ {0,3}(#{1,6})\s+(.*?)(?:\s+#+)?\s*$/;
  const RULE = /^ {0,3}([-*_])(?:\s*\1){2,}\s*$/;
  const QUOTE = /^ {0,3}>\s?(.*)$/;
  const ITEM = /^( *)([-*+]|\d{1,9}[.)])(?: +(.*)|)$/;
  const DIVIDER = /^\s*\|?\s*:?-+:?\s*(\|\s*:?-+:?\s*)*\|?\s*$/;

  const indentOf = (line) => line.length - line.trimStart().length;
  const cells = (line) =>
    line
      .trim()
      .replace(/^\|/, "")
      .replace(/(?<!\\)\|$/, "")
      .split(/(?<!\\)\|/)
      .map((cell) => cell.trim().replace(/\\\|/g, "|"));
  const startsTable = (lines, i) =>
    lines[i].includes("|") && i + 1 < lines.length && lines[i + 1].includes("-") && DIVIDER.test(lines[i + 1]) &&
    cells(lines[i]).length === cells(lines[i + 1]).length;
  const startsBlock = (lines, i) =>
    FENCE.test(lines[i]) || HEADING.test(lines[i]) || RULE.test(lines[i]) || QUOTE.test(lines[i]) ||
    (ITEM.test(lines[i]) && lines[i].trim().length > 1 && indentOf(lines[i]) < 4) || startsTable(lines, i);

  function table(lines, i, into) {
    const sides = cells(lines[i + 1]).map((c) => (c.endsWith(":") ? (c.startsWith(":") ? "center" : "right") : ""));
    const node = make("table");
    const row = (line, tag, parent) => {
      const tr = make("tr");
      const given = cells(line);
      sides.forEach((side, column) => {
        const cell = make(tag, side);
        inline(given[column] || "", cell);
        tr.append(cell);
      });
      parent.append(tr);
    };
    const head = make("thead");
    row(lines[i], "th", head);
    const body = make("tbody");
    i += 2;
    for (; i < lines.length && lines[i].trim() && lines[i].includes("|"); i++) row(lines[i], "td", body);
    node.append(head, body);
    const scroller = make("div", "table");
    scroller.append(node);
    into.append(scroller);
    return i;
  }

  function list(lines, i, into, depth) {
    const first = ITEM.exec(lines[i]);
    const indent = first[1].length;
    const ordered = /\d/.test(first[2]);
    const node = make(ordered ? "ol" : "ul");
    if (ordered && parseInt(first[2], 10) !== 1) node.start = parseInt(first[2], 10);
    const sameList = (line) => {
      const m = ITEM.exec(line);
      return m && m[1].length <= indent + 1 && m[1].length >= indent && /\d/.test(m[2]) === ordered && !RULE.test(line)
        ? m
        : null;
    };
    while (i < lines.length) {
      const m = sameList(lines[i]);
      if (!m) break;
      const content = indent + m[2].length + 1;
      const item = [m[3] || ""];
      i++;
      for (; i < lines.length; i++) {
        const line = lines[i];
        if (!line.trim()) {
          let next = i + 1;
          while (next < lines.length && !lines[next].trim()) next++;
          if (next < lines.length && indentOf(lines[next]) >= indent + 2) item.push("");
          else break;
        } else if (indentOf(line) >= indent + 2) item.push(line.slice(Math.min(indentOf(line), content)));
        else if (item[item.length - 1] !== "" && !startsBlock(lines, i)) item.push(line.trim()); // carried on unindented
        else break;
      }
      const li = make("li");
      const box = /^\[([ xX])\]\s+/.exec(item[0]); // a task: [ ] or [x]
      if (box) item[0] = (box[1] === " " ? "☐ " : "☑ ") + item[0].slice(box[0].length);
      blocks(item, li, depth + 1);
      const paragraphs = [...li.children].filter((child) => child.tagName === "P");
      if (paragraphs.length === 1) paragraphs[0].replaceWith(...paragraphs[0].childNodes);
      node.append(li);
      // A blank line between two items of the same list does not end it.
      let next = i;
      while (next < lines.length && !lines[next].trim()) next++;
      if (next < lines.length && sameList(lines[next])) i = next;
    }
    into.append(node);
    return i;
  }

  function blocks(lines, into, depth = 0) {
    let i = 0;
    while (i < lines.length) {
      const line = lines[i];
      let m;
      if (!line.trim()) i++;
      else if (depth > 12) {
        const p = make("p");
        plain(lines.slice(i).join("\n"), p);
        into.append(p);
        return;
      } else if ((m = FENCE.exec(line))) {
        // Code: everything up to the closing fence, or to the end while it is still being written.
        const close = new RegExp("^ {0,3}" + m[1][0] + "{" + m[1].length + ",}\\s*$");
        const body = [];
        for (i++; i < lines.length && !close.test(lines[i]); i++) body.push(lines[i]);
        i++;
        const pre = make("pre");
        const code = make("code");
        code.textContent = body.join("\n");
        pre.append(code);
        into.append(pre);
      } else if ((m = HEADING.exec(line))) {
        const heading = make("h" + m[1].length);
        inline(m[2], heading);
        into.append(heading);
        i++;
      } else if (RULE.test(line)) {
        into.append(make("hr"));
        i++;
      } else if (QUOTE.test(line)) {
        const quoted = [];
        for (; i < lines.length && (m = QUOTE.exec(lines[i])); i++) quoted.push(m[1]);
        const quote = make("blockquote");
        blocks(quoted, quote, depth + 1);
        into.append(quote);
      } else if (startsTable(lines, i)) i = table(lines, i, into);
      else if (ITEM.test(line) && line.trim().length > 1) i = list(lines, i, into, depth);
      else {
        const text = [line.trim()];
        for (i++; i < lines.length && lines[i].trim() && !startsBlock(lines, i); i++) text.push(lines[i].trim());
        const p = make("p");
        inline(text.join("\n"), p);
        into.append(p);
      }
    }
  }

  return (text) => {
    const fragment = document.createDocumentFragment();
    blocks(String(text).replace(/\r\n?/g, "\n").replace(/\t/g, "    ").split("\n"), fragment);
    return fragment;
  };
})();
