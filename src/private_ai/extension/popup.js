// The private_ai button: read the page in front of the user, show how much
// there is, and send it to private_ai on this computer when they say so.
//
// Nothing here runs until the button is pressed. Pressing it is also what
// lets the page be read at all (the activeTab permission), so this extension
// cannot see a page the user has not pointed it at.

const api = globalThis.browser || chrome;
const LIMIT = 300000; // characters of one page
const PORTS = "8767, 8765"; // where `private-ai app` and `private-ai web` listen unless told otherwise
const NOT_RUNNING = "private_ai is not running. Start it with `private-ai app` or `private-ai web`, then try again.";

const $ = (id) => document.getElementById(id);
const count = (n) => n.toLocaleString() + (n === 1 ? " character" : " characters");

function say(where, text, bad) {
  where.textContent = text;
  where.classList.toggle("bad", Boolean(bad));
}

function ports(text) {
  return String(text).split(/\D+/).map(Number).filter((n) => n > 0 && n < 65536);
}

// Find private_ai and hand it the page. The key is checked first, so that a
// page is never sent to some other program that happens to be on a port.
async function deliver(settings, body) {
  let refused = "";
  for (const port of ports(settings.ports)) {
    const address = `http://127.0.0.1:${port}/capture`;
    const headers = { Authorization: "Bearer " + settings.key, "Content-Type": "application/json" };
    try {
      const check = await fetch(address, { headers });
      const known = await check.json().catch(() => ({}));
      if (!check.ok || known.ok !== true) {
        refused = known.error || `Something on port ${port} answered, but not as private_ai does.`;
        continue;
      }
      if (body === null) return known;
      const sent = await fetch(address, { method: "POST", headers, body: JSON.stringify(body) });
      const answer = await sent.json().catch(() => ({}));
      if (sent.ok) return answer;
      refused = answer.error || `private_ai answered with an error (${sent.status}).`;
    } catch {
      // nothing is listening on this port; try the next
    }
  }
  throw new Error(refused || NOT_RUNNING);
}

async function readPage() {
  const [tab] = await api.tabs.query({ active: true, currentWindow: true });
  const [found] = await api.scripting.executeScript({ target: { tabId: tab.id }, func: privateAiExtract, args: [LIMIT] });
  return found.result;
}

function showSetup(settings, note) {
  $("send").hidden = true;
  $("setup").hidden = false;
  $("key").value = settings.key;
  $("ports").value = settings.ports;
  say($("setup-status"), note || "");
  $("key").focus();
  $("save").onclick = async () => {
    const next = { key: $("key").value.trim(), ports: ports($("ports").value).join(", ") || PORTS };
    if (!next.key) return say($("setup-status"), "Paste the key first.", true);
    await api.storage.local.set(next);
    try {
      await deliver(next, null);
    } catch (problem) {
      // Saved all the same: the key may be right and private_ai merely not running.
      return say($("setup-status"), "Saved. " + problem.message, true);
    }
    showSend(next);
  };
}

async function showSend(settings) {
  $("setup").hidden = true;
  $("send").hidden = false;
  $("open-setup").onclick = () => showSetup(settings);
  say($("status"), "Reading the page…");
  let page;
  try {
    page = await readPage();
  } catch {
    page = null;
  }
  if (!page || !(page.text || page.selection)) {
    return say($("status"), "This page cannot be read: the browser keeps extensions out of it, or it has no text.", true);
  }
  $("title").textContent = page.title || page.url;
  say($("status"), "");

  const offer = (button, label, text, selection) => {
    if (!text) return;
    button.hidden = false;
    button.textContent = `${label} (${count(text.length)})`;
    button.onclick = async () => {
      $("send-page").disabled = $("send-selection").disabled = true;
      say($("status"), "Sending…");
      try {
        const answer = await deliver(settings, { url: page.url, title: page.title, text, selection });
        const cut = answer.cut || text.length >= LIMIT ? " The page was too long to send whole; the end is missing." : "";
        say($("status"), `Sent, ${count(answer.chars)}.${cut} Now ask the assistant about the page you sent.`);
      } catch (problem) {
        say($("status"), problem.message, true);
        $("send-page").disabled = $("send-selection").disabled = false;
      }
    };
  };
  offer($("send-selection"), "Send the selected text", page.selection, true);
  offer($("send-page"), "Send the whole page", page.text, false);
  (page.selection ? $("send-selection") : $("send-page")).focus();
}

api.storage.local.get({ key: "", ports: PORTS }).then((settings) => {
  if (settings.key) showSend(settings);
  else showSetup(settings);
});
