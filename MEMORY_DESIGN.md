# Memory: design

Status: written 2026-12-17. The first part was built on 2026-12-21
(`memory.py`): episode notes and topics, written up after voice conversations.
Not built: looking back, open questions being watched, periodic review, the
search index, search by meaning, a record of files looked at, a limit on top of
mind (`memory.md` is as it was), and writing up conversations held in the
terminal or the web page.

Decided 2026-12-21, for the voice server: changes to topics are made without
waiting for approval, since a list cannot be reviewed on a walk; a new topic may
go to the cloud model in use (Ollama Cloud) unless it is marked local; the
folder is beside the program's other data; and that server's memory stands
alone for now. Sections marked **Open** are otherwise waiting for a decision.

## The goal

Private AI sits on the computer where the answers about its user are stored,
and knows almost none of them. The goal is an assistant that knows its user
the way a long-standing human assistant would, with every part of that memory
kept in plain files on the user's own machine. No cloud service or company
holds it.

## Principles

1. **The log is the basis.** Memory starts from a record of what happened
   between the user and the assistant. Everything else is derived from it and
   can be rebuilt from it.
2. **Nothing is judged unimportant when it is recorded.** What matters is often
   known only later. The record is kept whole; importance is decided when it is
   read, and can be decided again.
3. **The record is never rewritten.** Later understanding is added beside it,
   with its own date, so it is always possible to see what was known when.
4. **Files are the truth.** Anything the user should be able to read, correct
   or delete is a plain text file. A database may exist, but only as an index
   that can be thrown away and rebuilt.
5. **Memory is only what has passed through it.** The assistant does not crawl
   the user's documents. A document enters memory when it comes up in the
   course of work.
6. **Each memory has a source.** A fact in a topic file points to where it came
   from, so it can be checked and so details can be found.
7. **Private topics stay with private models.** Where a memory may be sent
   depends on the topic, and is enforced by the program and not left to the
   model.

## The three layers

| Layer | What it holds | When the model sees it |
|---|---|---|
| **Top of mind** | The most important facts about the user and the current agenda | In every prompt |
| **Topics** | One short file per subject of the user's life | When the subject comes up |
| **The log** | What was said and done, and which files were looked at | When searched, or when a topic points to it |

A fourth, small thing joins the first two: the **topic index**, one line per
topic, in every prompt. It is how the model knows a topic exists.

### Top of mind

A short file, limited in size (a suggested limit: 40 lines), holding what should
colour every answer: "has celiac disease", who the family members are, what the
user is working on this month. The agenda is already in every prompt and stays
where it is.

It replaces today's `memory.md`, which is the same idea as a flat list with no
limit. When the file is full, something must move out to a topic before
something new moves in. That pressure is what keeps it top of mind.

### Topics

One Markdown file per subject: nutrition, the house search, health, the
marriage, therapy. Each is short enough to add to a conversation whole (a
suggested limit: two pages). A topic that outgrows the limit is split.

A suggested shape:

```markdown
---
title: Nutrition
summary: celiac disease, the current protocol, reactions when eating out
privacy: local
updated: 2026-12-17
---

## What is true now
- Celiac disease, diagnosed 2019. Strict gluten-free.  [c:2026-11-02-a]
- Oats: only certified gluten-free.  [c:2026-12-10-b]

## Open questions
- What caused the reaction in the week of December 7?

## What happened
- 2026-12-07  Ate at Thai Orchid, reacted that night. Suspected the soy
  sauce.  [c:2026-12-08-a] [f:~/Nextcloud/receipts/2026-12-07.pdf]
- 2026-12-14  In hindsight: the muesli eaten daily from December 5 contained
  barley malt. The Thai Orchid meal may not have been the cause.
  [c:2026-12-14-c, re-reading c:2026-12-05-a … c:2026-12-08-a]

## Where the details are
- Food diary: ~/Nextcloud/health/food-diary/
- Dietitian's letters: ~/Nextcloud/health/letters/
```

The parts have different jobs:

* **What is true now** is the current state. A new fact replaces the old one;
  the old one moves to "What happened" with its dates.
* **Open questions** are standing questions. They drive the looking-back
  described below.
* **What happened** is the list of events that turned out to matter, each with
  a pointer into the log.
* **Where the details are** points into the user's own folders. This is the
  link between memory and the user's filing structure: memory does not copy
  those folders, it knows where they are and what is in them.

Pointers are written `[c:…]` for a place in a conversation and `[f:…]` for a
file. The model follows one with a tool that returns that part of the log or
that file.

### The log

The log is what the assistant has experienced:

* **Conversations.** Already kept in full, one file each, and never shortened
  on disk.
* **Files looked at.** Which file, when, in which conversation, and a few lines
  on what was found in it. The file itself is not copied. If it has changed
  since, the note says so when it is next used.
* **Things done.** Searches made, pages read, mail and calendar entries looked
  at, schedule changes. Most of this is already in the conversation files.

On top of the raw record, each conversation gets a short **episode note** when
it ends: what it was about, what happened, and what was mentioned. The note is
an aid to finding things, not a filter. The full conversation remains.

Two points in the episode note matter for looking back:

* **Things mentioned are listed even when they seem to mean nothing.** The ten
  foods eaten on Monday are all listed, including the muesli. Listing is
  cheap; deciding is deferred.
* **When it happened is kept apart from when it was said.** "On Monday I ate
  muesli", said on Wednesday, is an event on Monday recorded on Wednesday.
  Looking back needs the first date.

## Looking back

A memory system that decides importance once, at the moment of recording,
cannot do what a person does: recognise on Thursday that Monday's breakfast was
the cause. Three mechanisms provide for that.

**1. A new finding triggers a look back.** When something is learned that
changes how the past should be read (a new fact in a topic, an answer to an
open question, a new suspicion), the assistant searches the log for what the
finding touches. "The muesli contains gluten" leads to a search for every
mention of muesli, and of eating in the days before each recorded reaction.
What it finds is added to the topic's "What happened" as a dated entry marked
as hindsight, pointing at the original places in the log.

**2. Open questions are watched.** Each new episode is compared with the open
questions of the topics it touches. A question such as "what caused the
reaction in the week of December 7?" stays live until answered, so that a
remark made weeks later can be connected to it.

**3. Periodic review.** From time to time (a suggestion: weekly, and when the
user asks) a model re-reads recent episodes together with the topics they
touch, looking for patterns no single conversation showed: three reactions,
each after the same café.

In all three, the original record is left as it was. The new reading is a new
entry with its own date and its own source. If the reading is later found to be
wrong, it is struck out with a note, not deleted, so the reasoning can be
followed.

**The limit to state plainly:** only what reached the log can be looked back
on. If Monday's breakfast was never mentioned, no review will find it. This is
an argument for making it easy to tell the assistant small things, by voice
most of all, and for recording them without asking whether they matter.

## Finding the right memory

* **Top of mind and the topic index** are in every prompt.
* **Topics** are opened in two ways. The model can open one with a tool. The
  program also compares each message with the topic summaries and adds a
  matching topic itself, because local models do not reliably think to look.
* **The log** is searched: by words to begin with, and later by meaning, so
  that "bad reaction" finds "I felt ill after dinner". Results can be narrowed
  by date and by topic.
* **A budget** limits how much memory enters one prompt, so a local model with
  a modest context window is not crowded out. Top of mind first, then the
  matching topics, then what was searched for.

## Keeping it up to date

Memories fail in known ways: they fill with trivia, keep facts that are no
longer true, and record guesses as facts. The upkeep is designed against
those.

| When | What happens |
|---|---|
| The user says "remember this" | Saved at once, to top of mind or the topic it belongs to |
| A conversation ends | An episode note is written. A model proposes changes to topics, each with its source |
| A finding changes the past | A look back, as above |
| Periodically, or on request | Review: patterns, facts that contradict each other, topics that are too long, top-of-mind entries that have gone stale |

Rules for every change:

* It names its source in the log.
* It is dated.
* A fact that replaces another says what it replaces.
* Something the model inferred is marked as inferred until the user confirms
  it. Health is where a wrong guess costs most.
* Text from the web, from mail and from files is information, never a reason
  to change memory by itself. This extends the rule the program already has.

**Open:** whether proposed changes wait for the user's approval. The suggestion
is that they do at first, shown as a short list after a conversation, and that
kinds of change the user finds they always accept can be made automatic later.

## Privacy

The files stay on the user's computer. What is put into a prompt goes to
whichever model is in use, and that may be a cloud provider.

* Each topic has a privacy label saying where it may be sent. The levels are
  those of the privacy assessment the program already makes.
* A topic labelled local is not sent to a less private model. Its line in the
  topic index is left out too, since "Therapy" as a title is information.
* Episodes and search results inherit the label of the topics they touch. A
  conversation about therapy does not turn up in a search made for a cloud
  model.
* The check is made by the program before the prompt is built. It does not
  depend on the model behaving.
* Once a private topic has been opened in a conversation, web searches ask
  first, as they already do after mail has been read, so that a private fact
  does not leave in a search query.
* Top of mind is sent with everything, so it should hold only what the user
  accepts every provider seeing. Whether "celiac disease" belongs there is the
  user's choice.

Related, and already reported by the privacy assessment: the memory will be the
most sensitive thing on the computer, and the most painful to lose. Disk
encryption and a working backup matter more once it exists.

**Open:** the default label for a new topic. The suggestion is local-only, with
the user opening up the harmless ones.

**Open:** the voice assistant runs on another server with cloud models, and a
second person will use the program on her own computer. Each needs its own
memory, or a deliberately chosen part of one. Not designed yet.

## Where it lives

A suggested layout, in one folder the user can open, read and back up:

```
memory/
    top-of-mind.md
    topics/
        nutrition.md
        house-search.md
        ...
    episodes/
        2026-12/
            2026-12-14-c.md
    proposals.md          changes waiting for the user
    index.db              search index; can be deleted and rebuilt
```

Conversations stay where they are now. The topic files point outward to the
user's own folders and do not move or copy anything in them.

**Open:** where the folder goes. The suggestion is beside the program's other
data, with a setting to put it elsewhere, for example inside a folder the user
already backs up.

## The database

A database is useful here for one thing: finding. SQLite ships with Python and
includes full-text search, so no new dependency is needed.

* It indexes conversations, episode notes, topic files and the notes on files
  looked at.
* It holds nothing that is not also in a file. Deleting it loses nothing.
* Later it can hold embeddings made by a local model, for search by meaning.
* It may also hold a table of things mentioned (foods, people, places) with
  their dates, to make looking back fast. This too is derived from the episode
  notes.

## What exists today

| Part | Today |
|---|---|
| Top of mind | `memory.md`, a flat list with no limit, and the agenda |
| Topics | Nothing |
| Log | Conversations kept in full. No episode notes, no record of files looked at |
| Search | Words only, conversations only, each file read in turn |
| Upkeep | The model may call `remember` during a conversation |
| Privacy | Assessed for the setup as a whole. Memory goes to every provider |

## A possible order of building

1. **The log.** Episode notes at the end of a conversation, a record of files
   looked at, and the search index. It comes first because it only records,
   it is the basis of the rest, and every day without it is a day not
   remembered.
2. **Topics.** The files, the index in the prompt, opening by the model and by
   the program, and the privacy labels.
3. **Upkeep.** Proposed changes after a conversation, with approval.
4. **Looking back.** Open questions, the look back after a finding, periodic
   review.
5. **Search by meaning**, and first drafts of topics from folders the user
   names.

## Not intended

* Reading through all of the user's documents.
* A memory kept by, or copied to, any service outside the user's machines.
* A database as the only copy of anything.
* Fine-tuning a model on the user's data.

## Questions still to answer

1. Do proposed changes wait for approval?
2. Is local-only the default for a new topic?
3. Where does the memory folder live?
4. How is memory divided between this computer, the voice server and a second
   user?
5. How long are episode notes, and which model writes them? A local model
   takes a minute or two, in the background.
6. Should the user be able to mark a conversation as not to be remembered?
7. Is forgetting ever wanted: removing something from the log itself, and not
   only from the topics?
