"use strict";
// Everything shown comes from the local server. Model output is only ever
// inserted as text (textContent), never as HTML. The formatted view builds
// its elements in markdown.js, under the same rule.

const $ = (id) => document.getElementById(id);
const el = (tag, className, text) => {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
};

let providers = [];
let current = null; // id of the conversation on screen, or null for a new one
let running = false;
let follower = null; // AbortController for the event stream being read
let lastBlock = null; // {type, node} of the block still receiving text
let baseTitle = "private_ai";
let waitingCount = 0; // conversations with a permission question open
let reminderCount = 0; // reminders that have come due and not been dismissed
let project = ""; // the folder a new coding task works in unless another is chosen
let projects = []; // folders coding tasks have worked in before
let sandboxNote = ""; // how a coding task's commands run on this machine
let workspaces = []; // the projects: a folder shared by the conversations in it. Not the project of a coding task.
let openWorkspace = null; // id of the project whose conversations the side panel lists, or null for all of them
let here = null; // id of the project the conversation on screen is in, or the one about to be started will be
let conversations = []; // as last listed in the side panel
let codingNext = false; // whether the conversation about to be started is a coding task

async function api(path, options) {
  const response = await fetch(path, options);
  const data = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(data.error || response.statusText);
  return data;
}
const post = (path, body) =>
  api(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body || {}) });

// ---- transcript ----

function nearBottom() {
  const t = $("transcript");
  return t.scrollHeight - t.scrollTop - t.clientHeight < 80;
}
function append(node) {
  const stick = nearBottom();
  $("transcript").querySelector(".empty")?.remove();
  $("transcript").append(node);
  if (stick) node.scrollIntoView({ block: "end" });
}

// ---- formatted or raw ----
// A reply or a report is Markdown. It is shown either formatted, as a web page
// would show it, or raw, exactly as the model wrote it. The choice is kept in
// this browser.

let formatted = localStorage.getItem("private_ai.formatted") !== "no";
function showMarkdown(node, raw) {
  node.raw = raw;
  node.classList.toggle("md", formatted);
  if (formatted) node.replaceChildren(renderMarkdown(raw));
  else node.textContent = raw;
}
function showPlain(node, text) {
  delete node.raw;
  node.classList.remove("md");
  node.textContent = text;
}
// While a reply is arriving it is drawn again at most once a frame.
let redraw = null;
function drawSoon(node) {
  if (redraw) return;
  redraw = requestAnimationFrame(() => {
    redraw = null;
    const stick = nearBottom();
    showMarkdown(node, node.raw);
    if (stick) $("transcript").scrollTop = $("transcript").scrollHeight;
  });
}
function setFormatted(value) {
  formatted = value;
  localStorage.setItem("private_ai.formatted", value ? "yes" : "no");
  $("formatted").checked = value;
  for (const node of document.querySelectorAll("#transcript .block.text, #research-report")) {
    if (node.raw !== undefined) showMarkdown(node, node.raw);
  }
}

function closeThinking() {
  if (lastBlock && lastBlock.type === "thinking") lastBlock.node.closest("details").open = false;
}
function addBlock(type, text, live) {
  let target;
  if (lastBlock && lastBlock.type === type && (type === "text" || type === "thinking")) {
    if (type === "text") {
      lastBlock.node.raw += text;
      if (live) drawSoon(lastBlock.node);
      else showMarkdown(lastBlock.node, lastBlock.node.raw);
      return;
    }
    const stick = nearBottom();
    lastBlock.node.textContent += text;
    if (stick) lastBlock.node.scrollIntoView({ block: "end" });
    return;
  }
  closeThinking();
  if (type === "thinking") {
    const details = el("details", "thinking");
    details.open = Boolean(live);
    details.append(el("summary", "", "Thinking"));
    target = el("div", "", text);
    details.append(target);
    append(details);
  } else {
    target = el("div", "block " + type, type === "notice" ? `[${text}]` : text);
    if (type === "text") showMarkdown(target, text);
    if (type === "user") {
      const move = el("button", "move", "⇄");
      move.type = "button";
      move.title = "Move this question and its answer to another conversation";
      move.setAttribute("aria-label", move.title);
      move.onclick = () => chooseTarget(target);
      target.append(move);
    }
    append(target);
  }
  lastBlock = { type, node: target };
}
function addQuestion(conversationId, event) {
  closeThinking();
  lastBlock = null;
  const card = el("div", "ask");
  card.dataset.question = event.id;
  card.append(el("p", "", event.question));
  const choices = el("div", "choices");
  for (const [key, label] of Object.entries(event.choices)) {
    const button = el("button", "", label);
    button.type = "button";
    button.onclick = () =>
      post(`/api/conversations/${conversationId}/answer`, { id: event.id, answer: key }).catch(() => {});
    choices.append(button);
  }
  card.append(choices);
  if ("n" in event.choices) {
    // Saying what to do instead is a no, and the assistant is told the words.
    const instead = el("form", "instead");
    const words = el("input");
    words.placeholder = "Or say no, and what to do instead";
    const say = el("button", "", "No, do that");
    say.type = "submit";
    instead.append(words, say);
    instead.onsubmit = (submitted) => {
      submitted.preventDefault();
      const answer = words.value.trim();
      if (answer.length > 2)
        post(`/api/conversations/${conversationId}/answer`, { id: event.id, answer }).catch(() => {});
    };
    card.append(instead);
  }
  card.choiceLabels = event.choices;
  append(card);
}
function settleQuestion(event) {
  const card = document.querySelector(`.ask[data-question="${event.id}"]`);
  if (!card) return;
  card.classList.add("settled");
  if (event.answer === "a") $("code-free").checked = true; // "any command in this task" was the answer
  card.querySelector(".instead")?.remove();
  const label = card.choiceLabels[event.answer] || (event.answer.length > 2 ? "no: " + event.answer : "no");
  card.querySelector(".choices").replaceWith(el("div", "", "Answered: " + label));
}

// ---- what the assistant changed in the user's files ----

function drawChanges(data) {
  const files = $("changes-files");
  files.replaceChildren();
  if (!data.files.length) files.append(el("p", "", "Nothing differs from how it was."));
  for (const file of data.files) {
    files.append(el("h3", "", `${file.path} (${file.state})`));
    if (file.diff) files.append(el("pre", "", file.diff));
  }
  const undo = $("changes-undo");
  undo.replaceChildren();
  if (data.undone) {
    const names = data.undone.restore.map((item) => item.path).join(", ");
    undo.append(el("p", "", names ? "Undone: " + names : "Nothing could be undone for that request."));
  }
  for (const item of data.undo.skipped) undo.append(el("p", "hint", `Undo would leave ${item.path} alone: ${item.why}.`));
  if (data.undo.restore.length) {
    undo.append(el("p", "", "Undoing the last request that changed files would:"));
    for (const item of data.undo.restore) {
      undo.append(el("h3", "", `${item.path} (${item.state})`));
      if (item.diff) undo.append(el("pre", "", item.diff));
    }
    const button = el("button", "", "Undo that request's changes");
    button.type = "button";
    button.disabled = running;
    button.onclick = async () => {
      try {
        drawChanges(await post(`/api/conversations/${current}/undo`, {}));
      } catch (error) {
        undo.append(el("p", "hint", error.message));
      }
    };
    undo.append(button);
  }
  $("changes-open").hidden = !data.files.length && !data.undo.restore.length && !data.undo.skipped.length;
}
async function showChanges() {
  if (!current) return;
  drawChanges(await api(`/api/conversations/${current}/changes`));
  if (!$("changes").open) $("changes").showModal();
}
async function refreshChangesButton(id) {
  let count = 0;
  try {
    if (id) count = (await api(`/api/conversations/${id}`)).changes;
  } catch (error) {
    // gone, or not saved yet: nothing to show
  }
  if (id === current) $("changes-open").hidden = !count;
}
function clearTranscript(message) {
  lastBlock = null;
  $("transcript").replaceChildren();
  if (message) $("transcript").append(el("p", "empty", message));
}

// ---- following a reply ----

function setRunning(value) {
  running = value;
  $("send").hidden = value;
  $("stop").hidden = !value;
  $("stop").disabled = false;
  if (!value) doing = null;
  drawStatus();
}

// ---- what is going on right now ----
// The server says what the work has reached ("status" events). Shown with how
// long that has lasted and, when the stream has gone silent, for how long, so
// that slow can be told from stuck.

let doing = null; // {text, since} while a reply is being worked on
let heardAt = 0; // when the last event of any kind was produced

const clock = (seconds) => `${Math.floor(seconds / 60)}:${String(Math.floor(seconds % 60)).padStart(2, "0")}`;
function drawStatus() {
  const status = $("status");
  $("send").classList.toggle("ready", Boolean($("input").value.trim() || attached.some((f) => f.id || f.saved)));
  if (!running) {
    status.className = "";
    $("status-text").textContent = "Idle";
    return;
  }
  const now = Date.now() / 1000;
  const text = (doing && doing.text) || "starting";
  const asking = text === "waiting for your answer";
  const silent = now - heardAt;
  // Silence means something only while the model is the one producing ("the model is thinking",
  // "... writing its reply"): a command that is running, or a model not yet heard from, is timed by the clock alone.
  const quiet = doing && text.startsWith("the model is") && silent > 15;
  let line = text[0].toUpperCase() + text.slice(1);
  if (doing) line += " · " + clock(now - doing.since);
  if (quiet) line += " · nothing new for " + clock(silent);
  status.className = asking ? "asking" : quiet ? "working quiet" : "working";
  $("status-text").textContent = line;
}
setInterval(drawStatus, 1000);

function handle(conversationId, event) {
  if (event.at) heardAt = event.at;
  if (event.type === "status") {
    doing = { text: event.text, since: event.at || Date.now() / 1000 };
    drawStatus();
  } else if (event.type === "ask") addQuestion(conversationId, event);
  else if (event.type === "answered") settleQuestion(event);
  else if (event.type === "notice" || event.type === "error") addBlock(event.type, event.text);
  else addBlock(event.type, event.text, true);
}
async function follow(conversationId) {
  follower?.abort();
  const controller = (follower = new AbortController());
  setRunning(true);
  try {
    const response = await fetch(`/api/conversations/${conversationId}/events`, { signal: controller.signal });
    if (!response.ok) throw new Error("not running");
    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      let end;
      while ((end = buffer.indexOf("\n")) >= 0) {
        const line = buffer.slice(0, end).trim();
        buffer = buffer.slice(end + 1);
        if (!line || current !== conversationId) continue;
        try {
          handle(conversationId, JSON.parse(line));
        } catch (error) {
          // A fault in this page, not a lost connection: the reply goes on, so keep following it.
          console.error("could not show an event", error);
        }
      }
    }
  } catch (error) {
    if (controller.signal.aborted) return; // the user moved to another conversation
    addBlock("error", "Lost the connection to private-ai. Is it still running in the terminal?");
  }
  if (follower === controller) {
    follower = null;
    closeThinking();
    lastBlock = null;
    setRunning(false);
    refreshList();
    refreshResearch(); // the reply may have started some
    refreshSchedule(); // or changed the schedule
    refreshChangesButton(conversationId); // or files
    refreshStanding(); // or used the web
  }
}

// ---- conversations ----

async function refreshList() {
  const state = await api("/api/state");
  providers = state.providers;
  project = state.project;
  projects = state.projects;
  sandboxNote = state.sandbox || "";
  maxAttachment = state.max_attachment;
  conversations = state.conversations;
  workspaces = state.workspaces;
  $("workspaces-problem").hidden = !state.workspaces_problem;
  $("workspaces-problem").textContent = state.workspaces_problem;
  if (openWorkspace && !workspaceOf(openWorkspace)) openWorkspace = null;
  drawWorkspaces();
  const list = $("conversations");
  list.replaceChildren();
  const shown = state.conversations.filter((c) => !openWorkspace || c.workspace === openWorkspace);
  if (!shown.length) list.append(el("li", "none", openWorkspace ? "None in this project yet." : "None yet."));
  if (current && !researchShown) {
    const c = state.conversations.find((x) => x.id === current); // it may be one the list leaves out
    if (c) showIdentity(c);
  }
  for (const c of shown) {
    const item = el("li", c.id === current ? "current" : "");
    item.dataset.id = c.id;
    if (c.color) item.dataset.color = c.color;
    item.append(el("span", "emoji", c.emoji || ""));
    const open = el("button", "open");
    open.type = "button";
    open.append(el("span", "title", c.title || "(untitled)"));
    open.append(el("span", "date" + (c.waiting ? " running" : ""), c.waiting ? "waiting for you" : c.running ? "answering…" : (c.coding ? "code · " : "") + (!openWorkspace && workspaceOf(c.workspace) ? workspaceOf(c.workspace).name + " · " : "") + new Date(c.updated * 1000).toLocaleString([], { dateStyle: "medium", timeStyle: "short" })));
    open.onclick = () => openConversation(c.id);
    const rename = el("button", "rename", "✎");
    rename.type = "button";
    rename.title = "Rename this conversation";
    rename.setAttribute("aria-label", rename.title);
    rename.onclick = () => renameConversation(c);
    const remove = el("button", "delete", "×");
    remove.type = "button";
    remove.title = "Delete this conversation";
    remove.onclick = () => deleteConversation(c);
    item.append(open, rename, remove);
    list.append(item);
  }
  return state;
}
// The open conversation's title, emoji and colour, shown above the transcript
// and around the message box so it is clear where a message is about to go.
function showIdentity(conversation) {
  $("title").textContent = conversation ? conversation.title || "(untitled)" : "New conversation";
  $("title-emoji").textContent = (conversation && conversation.emoji) || "";
  for (const node of [$("title-bar"), $("composer")]) {
    if (conversation && conversation.color) node.dataset.color = conversation.color;
    else delete node.dataset.color;
  }
  baseTitle = conversation && conversation.title ? conversation.title + " — private_ai" : "private_ai";
  drawTitle();
}
// The count of things waiting leads the tab's title, so it shows while another tab is in front.
function drawTitle() {
  const count = waitingCount + reminderCount;
  document.title = (count ? `(${count}) ` : "") + baseTitle;
}
function setCurrent(id) {
  current = id;
  $("rename-open").hidden = !id;
  for (const item of $("conversations").children) item.classList.toggle("current", item.dataset.id === id);
  // Kept in the address so a reload comes back to the same conversation.
  history.replaceState(null, "", id ? "#" + id : location.pathname);
  refreshStanding();
}
// ---- projects ----

const workspaceOf = (id) => workspaces.find((w) => w.id === id);

function drawWorkspaces() {
  const list = $("workspace-list");
  list.replaceChildren();
  const add = (id, name, title) => {
    const item = el("li", openWorkspace === id ? "current" : "");
    const open = el("button", "open");
    open.type = "button";
    open.title = title;
    open.append(el("span", "title", name));
    open.onclick = () => {
      openWorkspace = id;
      newConversation(false);
    };
    item.append(open);
    list.append(item);
  };
  if (workspaces.length) add(null, "All conversations", "Conversations in every project and in none");
  for (const w of workspaces) add(w.id, (w.asks ? "⚠ " : "") + w.name + (w.local_only ? " · local only" : ""), w.asks ? "Something in this project needs your attention: see its details" : w.folder);
  const w = workspaceOf(openWorkspace);
  $("conversations-heading").textContent = w ? "Conversations in " + w.name : "Conversations";
  const select = $("workspace");
  select.replaceChildren();
  for (const { id, name } of [{ id: "", name: "None" }, ...workspaces]) {
    const option = el("option", "", name);
    option.value = id;
    select.append(option);
  }
  setHere(here);
}
// movable: whether the conversation can be in a project at all.
function setHere(id, movable) {
  here = id && workspaceOf(id) ? id : null;
  $("workspace").value = here || "";
  $("workspace-open").hidden = !here;
  if (movable !== undefined) $("workspace-row").hidden = !movable;
  // A file put into one project is not something to mention in another conversation. It stays in its folder.
  if (attached.some((f) => f.workspace && f.workspace !== here)) attached = attached.filter((f) => !f.workspace || f.workspace === here);
  drawAttached();
}
$("workspace").onchange = async () => {
  const chosen = $("workspace").value || null;
  try {
    if (current) await post(`/api/conversations/${current}/workspace`, { workspace: chosen });
    if (openWorkspace) openWorkspace = chosen;
    setHere(chosen);
    if (!current) startingIn();
    refreshList();
  } catch (error) {
    setHere(here);
    addBlock("error", error.message);
    lastBlock = null;
  }
};
// What an empty conversation says of where it is.
function startingIn() {
  const w = workspaceOf(here);
  showIdentity(w ? { title: "New conversation in " + w.name } : null);
  clearTranscript(w ? `The assistant can read everything in the project “${w.name}”. Files you attach here are kept in ${w.folder}.` : WELCOME);
}

$("workspace-new").onclick = () => {
  $("workspace-create-form").reset();
  $("workspace-create-problem").textContent = "";
  $("workspace-create").showModal();
  $("workspace-create-name").focus();
};
$("workspace-create-close").onclick = () => $("workspace-create").close();
$("workspace-create-form").onsubmit = async (event) => {
  event.preventDefault();
  let made;
  try {
    made = await post("/api/workspaces", {
      name: $("workspace-create-name").value,
      folder: $("workspace-create-folder").value,
      local_only: $("workspace-create-local").checked,
    });
  } catch (error) {
    $("workspace-create-problem").textContent = error.message;
    return;
  }
  $("workspace-create").close();
  await refreshList();
  openWorkspace = made.id;
  newConversation(false);
  if (made.problem || made.include.some((i) => !i.approved)) showWorkspace(made.id);
};

let detailed = null; // id of the project the details dialog is about

// fields: whether to fill in the boxes too, which would lose what is being typed in them.
function drawWorkspace(w, fields) {
  $("workspace-heading").textContent = w.name;
  $("workspace-folder").textContent = w.folder;
  $("workspace-problem").textContent = w.problem;
  const files = $("workspace-files");
  files.replaceChildren(...w.files.map((name) => el("li", "", name)));
  if (!w.files.length) files.append(el("li", "hint", "None yet. Attach one in a conversation, or put it in the folder."));
  const list = $("workspace-include");
  list.replaceChildren();
  for (const i of w.include) {
    const item = el("li");
    const what = el("span", "", i.path + (i.note ? " — " + i.note : "") + (i.exists ? "" : " (not there now)"));
    if (!i.approved) what.append(el("p", "hint problem", "This was added to the project's file, but not by you on this page. It is not read without asking until you allow it."));
    item.append(what);
    const button = (label, action) => {
      const b = el("button", "", label);
      b.type = "button";
      b.setAttribute("aria-label", label + ": " + i.path);
      b.onclick = () => changeWorkspace("/" + action, { path: i.path });
      item.append(b);
    };
    if (!i.approved && i.exists) button("Allow", "include");
    button("Take out", "exclude");
    list.append(item);
  }
  if (!fields) return;
  $("workspace-name").value = w.name;
  $("workspace-about").value = w.about;
  $("workspace-local").checked = w.local_only;
}
async function showWorkspace(id) {
  detailed = id;
  drawWorkspace(await api("/api/workspaces/" + id), true);
  if (!$("workspace-details").open) $("workspace-details").showModal();
  $("workspace-details").scrollTop = 0;
}
async function changeWorkspace(action, body, fields) {
  try {
    drawWorkspace(await post("/api/workspaces/" + detailed + action, body), fields);
    refreshList();
    return true;
  } catch (error) {
    $("workspace-problem").textContent = error.message;
    $("workspace-details").scrollTop = 0;
    return false;
  }
}
$("workspace-open").onclick = () => here && showWorkspace(here).catch(() => {});
$("workspace-close").onclick = () => $("workspace-details").close();
$("workspace-include-form").onsubmit = async (event) => {
  event.preventDefault();
  const path = $("workspace-include-path").value.trim();
  if (path && (await changeWorkspace("/include", { path, note: $("workspace-include-note").value }))) $("workspace-include-form").reset();
};
$("workspace-form").onsubmit = async (event) => {
  event.preventDefault();
  const saved = await changeWorkspace("", { name: $("workspace-name").value, about: $("workspace-about").value, local_only: $("workspace-local").checked }, true);
  if (saved) $("workspace-details").close();
};
$("workspace-remove").onclick = async () => {
  if (!confirm("Remove this project? Its folder and files stay where they are, and its conversations are kept outside any project.")) return;
  try {
    await api("/api/workspaces/" + detailed, { method: "DELETE" });
  } catch (error) {
    $("workspace-problem").textContent = error.message;
    $("workspace-details").scrollTop = 0;
    return;
  }
  $("workspace-details").close();
  await refreshList();
  if (!current) startingIn();
};

const WELCOME = "Start a conversation. Everything is stored on this computer.";
function newConversation(coding) {
  follower?.abort();
  follower = null;
  showResearchView(false);
  setCurrent(null);
  codingNext = coding === true;
  showIdentity(codingNext ? { title: "New coding task" } : null);
  setRunning(false);
  showCodeSetup(codingNext ? { project, folders: [] } : null);
  $("changes-open").hidden = true;
  setHere(codingNext ? null : openWorkspace, !codingNext);
  if (codingNext) {
    clearTranscript(
      "Choose the code folder above, then describe the work to do. You are asked before a file is changed or a command is run, unless your rules already allow it.",
    );
  } else startingIn();
  document.body.classList.remove("menu-open");
  refreshList();
  $("input").focus();
}
async function openConversation(id) {
  follower?.abort();
  follower = null;
  setRunning(false);
  showResearchView(false);
  let conversation;
  try {
    conversation = await api(`/api/conversations/${id}`);
  } catch (error) {
    setCurrent(null);
    showIdentity(null);
    showCodeSetup(null);
    clearTranscript(id === location.hash.slice(1) ? "" : error.message);
    if (!$("transcript").firstChild) clearTranscript(WELCOME);
    return;
  }
  setCurrent(id);
  codingNext = false;
  if (openWorkspace && conversation.workspace !== openWorkspace) openWorkspace = null; // so that the list shows it
  setHere(conversation.workspace, conversation.movable);
  showIdentity(conversation);
  clearTranscript();
  showCodeSetup(conversation.project ? conversation : null);
  $("changes-open").hidden = !conversation.changes;
  for (const block of conversation.blocks) {
    addBlock(block.type, block.text);
    if (block.type !== "text" && block.type !== "thinking") lastBlock = null;
    if (block.type === "user") lastBlock = null;
  }
  closeThinking();
  lastBlock = null;
  if (conversation.provider) await selectProvider(conversation.provider, conversation.model);
  if (conversation.pending !== null) addBlock("user", conversation.pending);
  lastBlock = null;
  document.body.classList.remove("menu-open");
  refreshList();
  $("transcript").scrollTop = $("transcript").scrollHeight;
  if (conversation.running) follow(id);
}
let renaming = null; // id of the conversation the dialog is about
function renameConversation(c) {
  renaming = c.id;
  $("rename-title").value = c.title || "";
  $("rename-problem").textContent = "";
  $("rename").showModal();
  $("rename-title").select();
}
$("rename-open").onclick = () => {
  const c = conversations.find((x) => x.id === current);
  if (c) renameConversation(c);
};
$("rename-close").onclick = () => $("rename").close();
$("rename-form").onsubmit = async (event) => {
  event.preventDefault();
  try {
    await post(`/api/conversations/${renaming}/title`, { title: $("rename-title").value });
  } catch (error) {
    $("rename-problem").textContent = error.message;
    return;
  }
  $("rename").close();
  refreshList();
};
async function deleteConversation(c) {
  if (!confirm(`Permanently delete "${c.title || "(untitled)"}"?`)) return;
  try {
    await api(`/api/conversations/${c.id}`, { method: "DELETE" });
  } catch (error) {
    alert(error.message);
    return;
  }
  if (c.id === current) newConversation();
  else refreshList();
}

// ---- the folders of a coding task ----
// Where it works, and what else it may read. The project is chosen before the
// first message and fixed after it; the other folders can be changed any time.

let codeFolders = [];

function showCodeSetup(task) {
  $("code-setup").hidden = !task;
  if (!task) return;
  codeFolders = [...task.folders];
  $("code-project").value = task.project;
  $("code-project").disabled = Boolean(current);
  $("code-folder").value = "";
  $("code-free-row").hidden = !current; // a task that has not begun has nothing to switch yet
  $("code-free").checked = Boolean(task.free_commands);
  drawCodeFolders();
  codeHint();
}
function codeHint(problem) {
  const hint = $("code-hint");
  hint.classList.toggle("problem", Boolean(problem));
  hint.textContent =
    problem ||
    "Relative paths start in the project folder and commands run there. All of these folders can be read without a question; changes, commands and anything elsewhere still follow your approval rules. What is read goes to the model in use. " +
      sandboxNote;
}
function drawCodeFolders() {
  const list = $("code-folders");
  list.replaceChildren();
  for (const folder of codeFolders) {
    const item = el("li", "", folder);
    const remove = el("button", "delete", "×");
    remove.type = "button";
    remove.title = "Stop reading this folder without asking";
    remove.setAttribute("aria-label", remove.title + ": " + folder);
    remove.onclick = () => setCodeFolders(codeFolders.filter((f) => f !== folder));
    item.append(remove);
    list.append(item);
  }
}
// For a task that has started the server keeps the list; before that it goes with the first message.
async function setCodeFolders(folders) {
  try {
    codeFolders = current ? (await post(`/api/conversations/${current}/folders`, { folders })).folders : folders;
    codeHint();
  } catch (error) {
    codeHint(error.message);
  }
  drawCodeFolders();
}
async function checkFolder(text) {
  return api("/api/folder?path=" + encodeURIComponent(text));
}
async function addCodeFolder() {
  const text = $("code-folder").value.trim();
  if (!text) return;
  const checked = await checkFolder(text);
  if (!checked.folder) return codeHint(checked.error);
  $("code-folder").value = "";
  if (!codeFolders.includes(checked.folder)) await setCodeFolders([...codeFolders, checked.folder]);
}
// Folders that would complete what is being typed; for an empty project box, the ones used before.
async function offerFolders(input) {
  const typed = input.value;
  const options = typed.trim() ? (await checkFolder(typed)).options : input === $("code-project") ? projects : [];
  if (input.value !== typed) return; // typed on while this was being looked up
  $("folder-options").replaceChildren(
    ...options.map((path) => {
      const option = el("option");
      option.value = path;
      return option;
    }),
  );
}
for (const id of ["code-project", "code-folder", "workspace-create-folder", "workspace-include-path"]) {
  $(id).addEventListener("input", () => offerFolders($(id)).catch(() => {}));
  $(id).addEventListener("focus", () => offerFolders($(id)).catch(() => {}));
}
$("code-project").addEventListener("change", async () => {
  const checked = await checkFolder($("code-project").value);
  if (checked.folder) $("code-project").value = checked.folder;
  codeHint(checked.error);
});
$("code-folder-add").onclick = () => addCodeFolder().catch((error) => codeHint(error.message));
$("code-folder").addEventListener("keydown", (event) => {
  if (event.key === "Enter") {
    event.preventDefault();
    addCodeFolder().catch((error) => codeHint(error.message));
  }
});

// ---- moving an exchange ----

async function chooseTarget(userBlock) {
  if (running || !current) return;
  // The transcript shows every saved message, so the nth question on screen is the nth exchange.
  const exchange = [...document.querySelectorAll("#transcript > .user")].indexOf(userBlock);
  const source = current;
  const state = await api("/api/state");
  const list = $("targets");
  list.replaceChildren();
  const add = (emoji, title, color, target) => {
    const button = el("button");
    button.type = "button";
    if (color) button.dataset.color = color;
    button.append(el("span", "", emoji), el("span", "", title));
    button.onclick = async () => {
      $("move").close();
      try {
        const result = await post(`/api/conversations/${source}/move`, { exchange, target });
        if (result.source_deleted) await openConversation(result.target_id);
        else await openConversation(source);
      } catch (error) {
        addBlock("error", error.message);
        lastBlock = null;
      }
    };
    const item = el("li");
    item.append(button);
    list.append(item);
  };
  for (const c of state.conversations) {
    if (c.id !== source && !c.running) add(c.emoji || "", c.title || "(untitled)", c.color, c.id);
  }
  add("+", "A new conversation", null, null);
  $("move").showModal();
}

// ---- provider and model ----

function showPolicy() {
  drawAttached(); // it says where a file will go
  const p = providers.find((x) => x.name === $("provider").value);
  const line = $("policy");
  line.replaceChildren();
  if (!p) return;
  if (p.local) {
    line.append(el("span", "badge local", "Local"), " — nothing leaves this machine.");
    return;
  }
  line.append(el("span", "badge cloud", "Cloud"), " — your messages are sent to " + p.name + (p.type && p.type !== p.name ? " (" + p.type + ")" : "") + ". ");
  if (p.policy_note) line.append(p.policy_note + " This is the provider's claim; private_ai cannot verify it. ");
  if (p.policy_url) {
    const link = el("a", "", "Read their policy");
    link.href = p.policy_url;
    link.target = "_blank";
    link.rel = "noopener noreferrer";
    line.append(link);
  }
}
// Amazon Bedrock: the data retention setting AWS reports for this connection and model.
async function showRetention() {
  const name = $("provider").value;
  const model = $("model").value;
  const p = providers.find((x) => x.name === name);
  $("retention").textContent = "";
  if (!p || p.local || !p.ready) return; // the server answers for Bedrock and has nothing to say about the rest
  let text = "";
  try {
    text = (await api("/api/retention?provider=" + encodeURIComponent(name) + "&model=" + encodeURIComponent(model))).text;
  } catch (error) {
    text = "data retention could not be read: " + (error.message || error);
  }
  if ($("provider").value !== name || $("model").value !== model) return; // changed again while asking
  $("retention").textContent = text && text[0].toUpperCase() + text.slice(1) + ".";
}
// ---- how private, safe, available and smart this is ----
// Worked out by the server (assessment.py), which gives the line to show and the reasons for it.

let standing = null;
let standingAsked = 0;
let standingTimer = null;

async function refreshStanding(notes) {
  const asked = ++standingAsked;
  clearTimeout(standingTimer);
  const setup = { provider: $("provider").value, model: $("model").value, conversation: current || "" };
  let found = null;
  try {
    // With notes: save them and have a model read them now.
    found = notes === undefined ? await api("/api/assessment?" + new URLSearchParams(setup)) : await post("/api/assessment", { ...setup, notes });
  } catch (error) {
    if (notes !== undefined) $("standing-ai").textContent = error.message;
    if (notes !== undefined) return;
    // no provider that can be used, or a conversation not saved yet: there is nothing to say
  }
  if (asked !== standingAsked) return; // something changed while asking, and a later answer is on its way
  standing = found;
  if (found && found.ai.status === "running") standingTimer = setTimeout(() => refreshStanding(), 3000);
  $("standing").hidden = !found;
  $("standing").textContent = found ? found.line : "";
  $("standing").classList.toggle("harm", Boolean(found && found.issues.some((i) => i.severity === "harm")));
  if ($("standing-more").open) drawStanding();
}
function drawStanding() {
  const parts = $("standing-parts");
  parts.replaceChildren();
  if (!standing) return;
  $("standing-ai").textContent = standing.ai_line;
  $("standing-assess").disabled = standing.ai.status === "running";
  const table = (rows) => {
    const t = el("table");
    for (const cells of rows) {
      const row = el("tr");
      for (const text of cells) row.append(el("td", "", text));
      t.append(row);
    }
    parts.append(t);
  };
  if (standing.issues.length) {
    parts.append(el("h3", "", "What could be better"));
    for (const i of standing.issues) {
      const line = el("p");
      line.append(el("span", i.severity === "harm" ? "harm" : "", (i.severity === "harm" ? "⚠ " : "") + i.text), ": " + i.fix);
      parts.append(line);
    }
  }
  for (const c of Object.values(standing.components)) {
    parts.append(el("h3", "", c.label + (c.active ? "" : ` (not counted: ${c.not_counted || "not used in this conversation"})`)));
    table(Object.entries(c.scores).map(([name, s]) => [name, (s.level || "?") + "/5", s.why + (s.by === "ai" ? ` (your notes, read by a model on ${s.assessed}: “${s.quote}”)` : ` (${s.basis})`)]));
    if (c.incomplete) parts.append(el("p", "hint", c.incomplete));
  }
  parts.append(el("h3", "", "What the numbers mean"));
  table(
    Object.entries(standing.levels).flatMap(([name, levels]) =>
      [5, 4, 3, 2, 1].map((n) => [n === 5 ? name : "", n + "/5", levels[n]]),
    ),
  );
}
$("standing").onclick = () => {
  drawStanding();
  $("standing-notes").value = standing ? standing.notes : "";
  $("standing-more").showModal();
  $("standing-more").scrollTop = 0; // opening it moves to the button at the end
};
$("standing-assess").onclick = () => refreshStanding($("standing-notes").value);
$("standing-close").onclick = () => $("standing-more").close();

async function loadModels(preferred) {
  const name = $("provider").value;
  const p = providers.find((x) => x.name === name);
  const select = $("model");
  const loading = el("option", "", "loading…");
  loading.value = ""; // sending now uses the provider's default model
  select.replaceChildren(loading);
  let models = [];
  let failure = "";
  try {
    models = (await api("/api/models?provider=" + encodeURIComponent(name))).models;
  } catch (error) {
    failure = String(error.message || error); // the provider may not offer a list; fall back to its default below
  }
  if ($("provider").value !== name) return; // changed again while loading
  const chosen = preferred || p.model || models[0] || "";
  if (chosen && !models.includes(chosen)) models.unshift(chosen);
  select.replaceChildren();
  for (const m of models) select.append(el("option", "", m));
  select.value = chosen;
  select.title = failure ? "The list of models could not be loaded: " + failure : "";
  if (failure && models.length) {
    const why = el("option", "", "(list unavailable: hover for the reason)");
    why.disabled = true;
    select.append(why);
  }
  if (!models.length) {
    const none = el("option", "", "(no models found)");
    none.value = "";
    select.append(none);
  }
  showRetention(); // not waited for
  refreshStanding();
}
async function selectProvider(name, model) {
  const p = providers.find((x) => x.name === name);
  if (!p || !p.ready) return;
  $("provider").value = name;
  showPolicy();
  await loadModels(model);
}
function fillProviders(state) {
  const select = $("provider");
  select.replaceChildren();
  for (const p of state.providers) {
    const option = el("option", "", p.name + (p.local ? " (local)" : "") + (p.ready ? "" : " — no API key"));
    option.value = p.name;
    option.disabled = !p.ready;
    select.append(option);
  }
  const preferred = state.providers.find((p) => p.name === state.default_provider && p.ready);
  select.value = (preferred || state.providers.find((p) => p.ready) || {}).name || "";
}

// ---- web search ----

function fillSearch(search) {
  const select = $("search");
  select.replaceChildren();
  for (const s of search.services) {
    const option = el("option", "", s.name + (s.local ? " (local)" : "") + (s.ready ? "" : " — no API key"));
    option.value = s.name;
    option.disabled = !s.ready;
    select.append(option);
  }
  select.value = search.using;
  const line = $("search-policy");
  line.replaceChildren();
  const s = search.services.find((x) => x.name === search.using);
  if (!s) return;
  line.append("Web search: you are asked before each query is sent. " + (s.note || "") + " ");
  if (s.url) {
    const link = el("a", "", "Read more");
    link.href = s.url;
    link.target = "_blank";
    link.rel = "noopener noreferrer";
    line.append(link);
  }
}
$("search").onchange = async () => {
  fillSearch(await post("/api/search", { name: $("search").value }));
  refreshStanding();
};

// ---- research ----
// Jobs run on the server and are listed in the side panel under the
// conversations. Opening one puts its report where the transcript would be.

let researchShown = null; // id of the job on screen, or null while a conversation is
let researchTimer = null;
let researchDrawn = ""; // what the job on screen looked like when last drawn

function showResearchView(on) {
  $("research-view").hidden = !on;
  $("transcript").hidden = on;
  $("composer").hidden = on;
  if (!on) researchShown = null;
  else showCodeSetup(null);
  for (const item of $("research-list").children) item.classList.toggle("current", on && item.dataset.id === researchShown);
}
async function openResearch(id) {
  follower?.abort();
  follower = null;
  setRunning(false);
  setCurrent(null);
  setHere(null, false);
  researchShown = id;
  researchDrawn = "";
  showResearchView(true);
  history.replaceState(null, "", "#research:" + id);
  document.body.classList.remove("menu-open");
  $("research-actions").replaceChildren();
  showPlain($("research-report"), "");
  await refreshResearch();
}
async function drawResearch(id) {
  let job;
  try {
    job = await api("/api/research/" + id);
  } catch (error) {
    if (researchShown === id) newConversation();
    return;
  }
  if (researchShown !== id) return;
  showIdentity({ title: job.title || job.topic, emoji: job.emoji, color: job.color });
  $("research-question").textContent = job.title ? job.topic : "";
  const actions = $("research-actions");
  actions.replaceChildren();
  const button = (label, action) => {
    const b = el("button", "", label);
    b.type = "button";
    b.onclick = action;
    actions.append(b);
    return b;
  };
  if (job.status === "running") {
    button("Stop", async () => {
      await post(`/api/research/${id}/stop`);
      refreshResearch();
    });
  } else {
    if (job.report) button("Copy report", () => navigator.clipboard.writeText(job.report));
    if (job.report && job.outline) {
      // The plan is the thinking behind the report: its outline and the reasoning for each section.
      const toggle = button("Show the plan", () => {
        const showingPlan = toggle.textContent === "Show the report";
        showMarkdown($("research-report"), showingPlan ? job.report : job.outline);
        toggle.textContent = showingPlan ? "Show the plan" : "Show the report";
      });
    }
    if (!job.report && !job.gathered) {
      // Cut off or stopped before the reading was done. Starting again is a new job with new limits.
      button("Start again", async () => {
        const again = await post("/api/research", { topic: job.topic, provider: $("provider").value, model: $("model").value });
        await openResearch(again.id);
      });
    }
    if (!job.report && job.gathered) {
      // The reading was done and only the writing failed: no searching is repeated.
      button("Write the report again", async () => {
        await post("/api/research", { retry: id, provider: $("provider").value, model: $("model").value });
        refreshResearch();
      });
    }
  }
  const progress = job.log.map((line) => "· " + line).join("\n");
  const failed =
    job.status === "failed"
      ? `\n\nThis research failed: ${job.error}`
      : job.status === "interrupted"
        ? "\n\nThis research was cut off: private-ai stopped while it was running."
        : "";
  if (job.report) showMarkdown($("research-report"), job.report);
  else showPlain($("research-report"), progress + failed);
}
async function refreshResearch() {
  const data = await api("/api/research");
  $("research-allows").textContent = data.allows;
  const list = $("research-list");
  list.replaceChildren();
  if (!data.jobs.length) list.append(el("li", "none", "No research yet."));
  for (const job of data.jobs) {
    const item = el("li", job.id === researchShown ? "current" : "");
    item.dataset.id = job.id;
    if (job.color) item.dataset.color = job.color;
    item.append(el("span", "emoji", job.emoji || ""));
    const open = el("button", "open");
    open.type = "button";
    open.title = job.topic;
    open.append(el("span", "title", job.title));
    const when = new Date(job.created * 1000).toLocaleString([], { dateStyle: "medium", timeStyle: "short" });
    const line = job.status === "running" ? job.last || "starting…" : job.status === "done" ? when : `${job.status} · ${when}`;
    open.append(el("span", "date " + job.status, line));
    open.onclick = () => openResearch(job.id);
    const remove = el("button", "delete", "×");
    remove.type = "button";
    remove.title = "Delete this research";
    remove.onclick = () => deleteResearch(job);
    item.append(open, remove);
    list.append(item);
  }
  const shown = data.jobs.find((job) => job.id === researchShown);
  if (researchShown && !shown) newConversation();
  // Drawn again only when something changed, so a plan being read is not swapped back to the report.
  const looks = shown ? [shown.status, shown.last, shown.title, shown.color].join("|") : "";
  if (shown && looks !== researchDrawn) {
    researchDrawn = looks;
    await drawResearch(shown.id);
  }
  clearTimeout(researchTimer);
  if (data.jobs.some((job) => job.status === "running")) researchTimer = setTimeout(refreshResearch, 2500);
}
async function deleteResearch(job) {
  if (!confirm(`Permanently delete the research "${job.title}"?`)) return;
  try {
    await api("/api/research/" + job.id, { method: "DELETE" });
  } catch (error) {
    alert(error.message);
    return;
  }
  if (job.id === researchShown) newConversation();
  else refreshResearch();
}
$("research-open").onclick = () => {
  $("research").showModal();
  refreshResearch();
};
$("research-close").onclick = () => $("research").close();
$("research-form").onsubmit = async (event) => {
  event.preventDefault();
  const topic = $("research-topic").value.trim();
  if (!topic) return;
  try {
    const started = await post("/api/research", { topic, provider: $("provider").value, model: $("model").value });
    $("research-topic").value = "";
    $("research").close();
    await openResearch(started.id);
  } catch (error) {
    $("research-allows").textContent = "Could not start: " + error.message;
  }
};

// ---- background activity ----
// Replies and research carry on with the page closed. This keeps the side
// panel current and lists the questions that are waiting for an answer.

let activitySeen = null;

// ---- a newer version ----
// The server starts itself again when private_ai's code has changed (see
// update.py). This page is then the old one, and loads itself again as soon as
// that disturbs nothing; until then it offers a button.

let pageCode = null; // the version of the server this page came from
let touchedAt = Date.now(); // when the user last did something here
for (const kind of ["pointerdown", "keydown", "wheel"]) addEventListener(kind, () => (touchedAt = Date.now()), { passive: true });

function undisturbed() {
  if (running || codingNext || attached.length || $("input").value.trim() || document.querySelector("dialog[open]")) return false;
  return document.hidden || (Date.now() - touchedAt > 20000 && !researchShown && nearBottom()); // not under a reader's eyes
}
function drawUpdate({ code, update }) {
  pageCode = pageCode || code;
  const old = code !== pageCode;
  if (old && undisturbed()) return location.reload();
  const [text, button] = old
    ? ["private_ai has been updated.", "Reload this page"]
    : {
        waiting: ["A new version of private_ai is ready. It starts when what is running now has finished.", "Stop it and restart now"],
        failed: ["A new version of private_ai was found, but it does not start, so this one carries on. The reason is in app.log in the data folder.", ""],
        manual: ["A new version of private_ai is ready. To use it, stop private-ai web in its terminal and start it again.", ""],
      }[update] || ["", ""];
  $("update").hidden = !text;
  if ($("update-text").textContent !== text) $("update-text").textContent = text; // said aloud once, not every time
  $("update-act").textContent = button;
  $("update-act").hidden = !button;
  $("update-act").onclick = () => (old ? location.reload() : post("/api/restart").catch(() => {}));
}

async function pollActivity() {
  try {
    const activity = await api("/api/activity");
    drawUpdate(activity);
    const seen = JSON.stringify(activity);
    if (seen !== activitySeen) {
      const first = activitySeen === null;
      activitySeen = seen;
      const list = $("waiting-list");
      list.replaceChildren();
      for (const w of activity.waiting) {
        const item = el("li");
        if (w.color) item.dataset.color = w.color;
        item.append(el("span", "emoji", w.emoji || ""));
        const open = el("button", "open");
        open.type = "button";
        open.title = w.question;
        open.append(el("span", "title", w.title || "(untitled)"), el("span", "date running", w.question));
        open.onclick = () => openConversation(w.id);
        item.append(open);
        list.append(item);
      }
      $("waiting").hidden = !activity.waiting.length;
      waitingCount = activity.waiting.length;
      drawTitle();
      if (!first) {
        refreshList();
        refreshResearch();
      }
    }
  } catch (error) {
    /* the server has gone; whatever the user does next will say so */
  }
  setTimeout(pollActivity, 3000);
}

// ---- the Google account: connect and disconnect ----
// Signing in happens on Google's own page, which the server opens in the
// browser; this dialog only starts it and watches for how it ends.

let googleTimer = null;

function drawGoogle(data) {
  $("google-status").textContent = data.account
    ? `Connected: ${data.account}`
    : data.pending
      ? "Waiting for you to sign in with Google…"
      : "No account is connected.";
  $("google-problem").hidden = !data.problem;
  $("google-problem").textContent = data.problem || "";
  $("google-waiting").hidden = !data.pending;
  if (data.url) $("google-link").href = data.url;
  $("google-connect").hidden = data.pending || !data.ready;
  $("google-connect").textContent = data.account ? "Sign in again, or with another account" : "Connect a Google account";
  $("google-cancel").hidden = !data.pending;
  $("google-disconnect").hidden = !data.account || data.pending;
  clearTimeout(googleTimer);
  if (data.pending && $("google").open) googleTimer = setTimeout(refreshGoogle, 1500);
}
async function refreshGoogle() {
  try {
    drawGoogle(await api("/api/google"));
  } catch (error) {
    /* the server has gone; whatever the user does next will say so */
  }
}
async function googleAct(action) {
  try {
    drawGoogle(await post("/api/google/" + action));
  } catch (error) {
    $("google-problem").hidden = false;
    $("google-problem").textContent = error.message;
  }
}
$("google-open").onclick = () => {
  $("google").showModal();
  refreshGoogle();
};
$("google-close").onclick = () => $("google").close();
$("google-connect").onclick = () => googleAct("connect");
$("google-cancel").onclick = () => googleAct("cancel");
$("google-disconnect").onclick = () =>
  confirm("Disconnect this Google account? The assistant will no longer be able to read its mail or calendar.") &&
  googleAct("disconnect");

// ---- the schedule and its reminders ----
// The schedule is changed by talking to the assistant; here it is shown, with
// a tick for done. A reminder that has come due sits at the top of the side
// panel until it is dismissed, and is counted in the tab's title.

let scheduleTimer = null;
let notified = new Set(); // reminders already raised as desktop notifications

function drawSchedule(data) {
  const reminders = $("reminder-list");
  reminders.replaceChildren();
  for (const r of data.reminders) {
    const item = el("li");
    const what = el("span", "open");
    what.append(el("span", "title", r.title), el("span", "date running", r.when));
    what.title = r.notes || r.title;
    item.append(what);
    if (r.kind === "task") {
      const done = el("button", "", "Done");
      done.type = "button";
      done.onclick = () => scheduleAct("done", { id: r.id });
      item.append(done);
    }
    const seen = el("button", "", "OK");
    seen.type = "button";
    seen.title = "Dismiss this reminder";
    seen.onclick = () => scheduleAct("seen", { id: r.id, at: r.at });
    item.append(seen);
    reminders.append(item);
    const key = r.id + "@" + r.at;
    if (!notified.has(key)) {
      notified.add(key);
      if ("Notification" in window && Notification.permission === "granted") new Notification(r.title, { body: r.when });
    }
  }
  $("reminders").hidden = !data.reminders.length;
  reminderCount = data.reminders.length;
  drawTitle();

  const sections = $("schedule-sections");
  sections.replaceChildren();
  if (data.problem) sections.append(el("p", "error", data.problem));
  else if (!data.sections.length) sections.append(el("p", "hint", "Nothing is scheduled."));
  for (const section of data.sections) {
    sections.append(el("h3", section.key, section.heading));
    const list = el("ul");
    for (const row of section.items) {
      const item = el("li");
      if (row.kind === "task") {
        const box = el("input", "mark");
        box.type = "checkbox";
        box.title = "Mark as done";
        box.setAttribute("aria-label", "Mark as done: " + row.title);
        box.onchange = () => scheduleAct("done", { id: row.id });
        item.append(box);
      } else item.append(el("span", "mark", "·"));
      const what = el("span", "what", row.title);
      what.append(el("span", "when", row.when));
      if (row.notes) what.append(el("span", "notes", row.notes));
      const remove = el("button", "delete", "×");
      remove.type = "button";
      remove.title = "Delete from the schedule";
      remove.setAttribute("aria-label", remove.title + ": " + row.title);
      remove.onclick = () => confirm(`Delete "${row.title}" from the schedule?`) && scheduleAct("remove", { id: row.id });
      item.append(what, remove);
      list.append(item);
    }
    sections.append(list);
  }
  $("schedule-notify").hidden = !("Notification" in window) || Notification.permission !== "default";
}
async function scheduleAct(action, body) {
  try {
    drawSchedule(await post("/api/schedule/" + action, body));
  } catch (error) {
    alert(error.message);
  }
}
async function refreshSchedule() {
  clearTimeout(scheduleTimer);
  try {
    drawSchedule(await api("/api/schedule"));
  } catch (error) {
    /* the server has gone; whatever the user does next will say so */
  }
  scheduleTimer = setTimeout(refreshSchedule, 20000);
}
$("schedule-open").onclick = () => {
  $("schedule").showModal();
  refreshSchedule();
};
$("schedule-close").onclick = () => $("schedule").close();
$("schedule-notify").onclick = async () => {
  await Notification.requestPermission();
  refreshSchedule();
};

// ---- memory ----

async function showMemory(facts) {
  facts = facts || (await api("/api/memory")).facts;
  const list = $("facts");
  list.replaceChildren();
  if (!facts.length) list.append(el("li", "", "Nothing remembered yet."));
  for (const fact of facts) {
    const item = el("li");
    const remove = el("button", "", "Forget");
    remove.type = "button";
    remove.onclick = async () => showMemory((await post("/api/memory/forget", { fact })).facts);
    item.append(el("span", "", fact), remove);
    list.append(item);
  }
  if (!$("memory").open) $("memory").showModal();
}

// ---- message box size ----
// Grows with the text up to a quarter of the window, then scrolls. Once the
// user drags it to a size of their own, that size is kept until the page is reloaded.

let sizedByUser = false;
let autoHeight = null; // the height last set here, to tell a drag from our own change

function fitInput() {
  if (sizedByUser) return;
  const input = $("input");
  input.style.height = "auto";
  const borders = input.offsetHeight - input.clientHeight;
  const wanted = input.scrollHeight + borders;
  const limit = Math.max(input.offsetHeight, Math.floor(window.innerHeight * 0.25));
  input.style.height = Math.min(wanted, limit) + "px";
  input.style.overflowY = wanted > limit ? "auto" : "hidden";
  autoHeight = input.offsetHeight;
}
$("input").addEventListener("input", fitInput);
$("input").addEventListener("input", drawStatus);
window.addEventListener("resize", fitInput);
// A height that did not come from fitInput can only be the user dragging the corner.
new ResizeObserver(() => {
  if (!sizedByUser && autoHeight !== null && Math.abs($("input").offsetHeight - autoHeight) > 2) {
    sizedByUser = true;
    $("input").style.overflowY = "auto";
  }
}).observe($("input"));

// ---- files to go with the next message ----
// A browser gives a page the contents of a chosen file, not its place on the
// disk. They go to private-ai on this computer, which keeps the text.

let maxAttachment = 0; // bytes, as the server allows
// {name, id once the server has it, problem if it could not be read}. In a project a file is put in its folder:
// {name, workspace, saved: the name it got there, unreadable: why the assistant cannot read it}.
let attached = [];

function drawAttached() {
  const list = $("attached-list");
  list.replaceChildren();
  for (const file of attached) {
    const where = file.saved && workspaceOf(file.workspace);
    const state = where ? ` (kept in ${where.name}${file.unreadable ? "; the assistant cannot read this one" : ""})` : file.id ? "" : " (reading…)";
    const item = el("li", file.problem ? "problem" : "", file.problem || (file.saved || file.name) + state);
    if (file.unreadable) item.title = file.unreadable;
    const remove = el("button", "", "×");
    remove.type = "button";
    remove.title = file.saved ? "Do not mention this file; it stays in the project" : "Take this file off";
    remove.setAttribute("aria-label", remove.title + ": " + file.name);
    remove.onclick = () => {
      attached = attached.filter((f) => f !== file);
      if (file.id) api("/api/attachments/" + file.id, { method: "DELETE" }).catch(() => {});
      drawAttached();
    };
    item.append(remove);
    list.append(item);
  }
  $("attached").hidden = !attached.length;
  const p = providers.find((x) => x.name === $("provider").value);
  $("attached-note").textContent = !attached.some((f) => !f.problem)
    ? ""
    : p && p.local
      ? "The assistant can read this in this conversation. It stays on this computer (local model)."
      : `The assistant can read this in this conversation. What it reads is sent to ${p ? p.name : "the provider"} (cloud).`;
  drawStatus();
}
async function attachFile(chosen) {
  const file = here ? { name: chosen.name, workspace: here } : { name: chosen.name };
  attached.push(file);
  drawAttached();
  try {
    if (chosen.size > maxAttachment) throw new Error(`${chosen.name} is too big: the most is ${Math.floor(maxAttachment / 1e6)} MB.`);
    const kept = await api((file.workspace ? `/api/workspaces/${file.workspace}/files` : "/api/attachments") + "?name=" + encodeURIComponent(chosen.name), {
      method: "POST",
      headers: { "Content-Type": "application/octet-stream" },
      body: chosen,
    });
    if (attached.includes(file)) Object.assign(file, kept);
    else if (kept.id) api("/api/attachments/" + kept.id, { method: "DELETE" }).catch(() => {}); // taken off while it was being read
  } catch (error) {
    file.problem = error.message;
  }
  drawAttached();
}
$("attach").onclick = () => $("attach-files").click();
$("attach-files").onchange = () => {
  for (const chosen of $("attach-files").files) attachFile(chosen);
  $("attach-files").value = ""; // so that the same file can be chosen again
  $("input").focus();
};

// ---- sending ----

async function send() {
  const text = $("input").value.trim();
  if (running || attached.some((f) => !f.id && !f.saved && !f.problem)) return; // a file is still being read
  const files = attached.filter((f) => f.id || f.saved);
  if (!text && !files.length) return;
  const handed = files.filter((f) => f.id);
  const added = files.filter((f) => f.saved).map((f) => f.saved);
  const shown = [text, added.length ? `[Added to the project: ${added.join(", ")}]` : "", handed.length ? `[Attached: ${handed.map((f) => f.name).join(", ")}]` : ""]
    .filter(Boolean)
    .join("\n\n");
  setRunning(true);
  try {
    const result = await post("/api/chat", {
      conversation_id: current,
      coding: !current && codingNext,
      project: !current && codingNext ? $("code-project").value.trim() : null,
      folders: !current && codingNext ? codeFolders : null,
      provider: $("provider").value,
      model: $("model").value || null,
      text,
      attachments: handed.map((f) => f.id),
      workspace: current || codingNext ? null : here,
      added,
    });
    if (!current) showIdentity({ title: shown.slice(0, 60) });
    setCurrent(result.conversation_id);
    if (codingNext) {
      // The task has begun: from here its project is fixed, as the server recorded it.
      codingNext = false;
      api(`/api/conversations/${result.conversation_id}`).then((c) => c.id === current && showCodeSetup(c)).catch(() => {});
    }
  } catch (error) {
    setRunning(false);
    addBlock("error", error.message);
    lastBlock = null;
    return;
  }
  $("input").value = "";
  attached = attached.filter((f) => !f.problem && !files.includes(f)); // one chosen meanwhile stays
  fitInput();
  drawAttached();
  closeThinking();
  lastBlock = null;
  addBlock("user", shown);
  lastBlock = null;
  $("transcript").scrollTop = $("transcript").scrollHeight;
  follow(current);
}

$("composer").addEventListener("submit", (event) => {
  event.preventDefault();
  send();
});
$("input").addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    send();
  }
});
$("stop").onclick = () => {
  if (!current) return;
  $("stop").disabled = true; // until the work has ended, which setRunning hears about
  post(`/api/conversations/${current}/stop`).catch(() => {});
};
$("code-free").onchange = async () => {
  const box = $("code-free");
  try {
    box.checked = (await post(`/api/conversations/${current}/commands`, { free: box.checked })).free_commands;
    refreshStanding();
  } catch (error) {
    box.checked = !box.checked;
    codeHint(error.message);
  }
};
$("new").onclick = () => newConversation(false);
$("new-code").onclick = () => newConversation(true);
$("menu").onclick = () => document.body.classList.toggle("menu-open");
$("changes-open").onclick = () => showChanges().catch(() => {});
$("changes-close").onclick = () => $("changes").close();
$("memory-open").onclick = () => showMemory();
$("memory-close").onclick = () => $("memory").close();
$("move-close").onclick = () => $("move").close();
$("formatted").checked = formatted;
$("formatted").onchange = () => setFormatted($("formatted").checked);
$("provider").onchange = () => {
  showPolicy();
  $("retention").textContent = ""; // what it said was about the other provider
  loadModels();
};
$("model").onchange = () => {
  showRetention();
  refreshStanding();
};

(async function start() {
  clearTranscript(WELCOME);
  showIdentity(null);
  refreshSchedule(); // not waited for, and not held up by a provider that is slow to list its models
  const state = await refreshList();
  fillProviders(state);
  fillSearch(state.search);
  showPolicy();
  fitInput();
  await loadModels();
  await refreshResearch();
  pollActivity();
  if (location.hash.startsWith("#research:")) await openResearch(location.hash.slice(10));
  else if (location.hash.length > 1) await openConversation(location.hash.slice(1));
  $("input").focus();
})();
