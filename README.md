# private_ai

by Erik Zoltan

Personal use AI with local privacy enforced.

This AI agent program enforces a local privacy policy.

* Your information is stored on your computer.

* Local AI models can be used that never send your data anywhere.

* Cloud AI models can be used if they have a policy of no training and no data retention.

* You can configure a local privacy policy that protects your information.

New here? [GETTING_STARTED.md](GETTING_STARTED.md) goes from installing to a
first conversation, step by step.

## Using it

Requires Python 3.11 or later. Running it needs nothing else: from this
directory, `PYTHONPATH=src python3 -m private_ai` works as it is, in place of
`private-ai` below.

To get the `private-ai` command, install it into a virtual environment. This
step downloads the build tool (hatchling) from PyPI, so it needs a connection:

    python3 -m venv .venv      # on Ubuntu or Debian, first: sudo apt install python3-venv
    .venv/bin/pip install -e .
    source .venv/bin/activate  # puts private-ai on your PATH in this shell

With [uv](https://docs.astral.sh/uv/), which is installed separately:
`uv venv && uv pip install -e .`, then activate the same way. A plain
`pip install -e .` outside a virtual environment is refused by the system
Python on recent Ubuntu and Debian ("externally-managed-environment").

Ubuntu 24.04 and later come with a new enough Python. On 22.04 the system
Python is 3.10, which is too old: `uv venv --python 3.12` downloads a newer one.

    private-ai providers       # what is configured, and each provider's data policy
    private-ai check           # test the connection to each provider
    private-ai status          # how private, safe, available and smart your setup is (--assess: read your notes first)
    private-ai chat            # talk to the agent in the terminal
    private-ai chat --provider fireworks
    private-ai chat --resume   # continue the latest conversation
    private-ai web             # the same agent in a web page, on this machine only
    private-ai app             # the web page as a desktop application (see below)
    private-ai agenda          # your schedule: what is overdue, today and the days ahead

API keys and settings go in `~/.config/private_ai/config.toml`:

    default_provider = "fireworks"      # without this, chat uses local Ollama
    FIREWORKS_API_KEY = "..."
    OLLAMA_API_KEY = "..."
    BEDROCK_API_KEY = "..."
    BASETEN_API_KEY = "..."

    [providers.bedrock]
    region = "us-east-1"                # each Region offers different models (default us-west-2)

Conversations, the agent's memory of your preferences, your schedule, pages it
has read and research reports are plain files in `~/.local/share/private_ai/`.
Delete or edit them whenever you like.

`private-ai web` prints a link containing a one-time secret. The page is served
only on 127.0.0.1, only to a browser that opened that link, and only until you
press Ctrl-C. It loads nothing from the internet. To use it from another
computer, forward the port over SSH (`ssh -L 8765:127.0.0.1:8765 host`) rather
than exposing it.

Work carries on in the background for as long as `private-ai web` is running,
whether or not the page is open:

* A reply that is being written is finished and saved. To stop replies that
  nobody is watching after a while, start with `--detached-timeout SECONDS`.
* A permission question waits for you. Open questions are listed at the top
  of the side panel under "Waiting for you", and counted in the tab's title.
  Nothing is allowed on your behalf while you are away.
* Research keeps going, as described below.

Above the message box the page says what is going on: waiting for the model,
the model thinking or writing, a tool or command running, waiting for your
answer, or idle, with how long that has lasted. If the model was producing
words and then stopped, it also says for how long nothing new has arrived,
which is how slow is told from stuck. The button beside it is blue when there
is nothing to send, green when it would send what you typed, and red when it
would stop the work. Stop takes effect at once, even while the model is silent.

Replies and research reports are written in Markdown. With "Formatted" ticked
at the top of the page they are shown as a web page would show them, with
headings, lists, tables and links; unticked, you see the raw text exactly as
the model wrote it. The choice is remembered by your browser. Formatting is
done in the page itself and never treats what the model wrote as HTML.

Pressing Ctrl-C stops all of it. A reply that was not finished is lost.
Research keeps what it had gathered, and is shown as stopped or interrupted.

To give a conversation a name of your own, use the pencil beside it in the side
panel, or Rename above the transcript. A name you gave is never replaced by
the model's.

After the first reply, the model gives each conversation a short title, an
emoji and a colour, so conversations are easy to tell apart. Long conversations
keep working: once one passes a size limit (`context_tokens`, per provider,
default 48000), the model is sent a summary of the earlier part instead of the
whole thing. Nothing is removed from the saved conversation.

With Ollama on your own machine, `context_tokens` also sets the size of the
model's context window: the model is loaded with room for that much
conversation and a reply (64,000 tokens by default), or with all the model
supports if that is less. A larger window takes more memory, so if a model
has become slow or no longer fits, lower it under `[providers.ollama]`. A
message that still does not fit is refused with an error, where Ollama would
otherwise have dropped the start of it without saying so.

A reply that runs into the model's limit on length is not acted on: a file
change or command in it may be incomplete, so nothing in it is run, and the
model is asked to take a smaller step.

A conversation can be carried on with another provider. Before it first goes
to a cloud provider that has not had it, you are asked, since everything in
it would be sent there, including files read while a local model was in use.

If you ask something in the wrong conversation, move it: in the web page use
the arrows button on your question, in the terminal `/move N` (or `/move new`).
The question and its answer go to the end of the conversation you choose.

## Several connections to one provider

A connection is a name of your own with `type` set to a built-in provider. Use
the name wherever a provider is named: `--provider`, `/provider`,
`default_provider`, the list in the web page. For example, one Amazon Bedrock
connection that keeps nothing, and one that can use Claude Fable:

    [providers.bedrock_zdr]
    type = "bedrock"
    api_key = "..."                     # leave out to use the provider's usual key
    region = "us-east-2"
    endpoint = "runtime"                # most Claude models, and GLM 5.3 or later, need this one
    retention = "none"                  # the most data retention you accept
    model = "us.anthropic.claude-opus-5-5"

    [providers.bedrock_fable]
    type = "bedrock"
    api_key = "..."
    region = "us-east-1"
    endpoint = "runtime"
    retention = "aws_review"
    model = "us.anthropic.claude-fable-5-2"

Put these after the top-level lines, at the end of the file. A connection with a
key of its own never uses another one. Before a conversation moves from one
connection to another you are asked, as with any change of cloud provider.

`model` is only what a connection starts with. `--model`, `/model` and the list in
the web page switch to any other model the same connection offers.

### Data retention on Amazon Bedrock

For a Bedrock connection, private_ai asks AWS how long prompts are kept and shows
the answer in `private-ai providers`, `private-ai check`, at the start of a
chat and under the provider list in the web page:

| Setting | What AWS keeps |
|---|---|
| `none` | Nothing (zero data retention, ZDR), except content its automatic check flags as child abuse material. Models that need more are refused. |
| `default` | Whatever the model's own policy says: nothing for most, something for OpenAI's GPT models, for example. |
| `aws_review` | For models that require it, prompts and replies for up to 30 days, which AWS may review. Claude Fable 5, 5.1 and 5.2 need this setting. Other models do not keep more because of it. |

`retention` in the config file is a limit. With it, nothing is sent unless AWS
reports that setting or a stricter one, and nothing is sent if the setting
cannot be read. AWS is asked again every five minutes while you work. Without
it, the setting is only shown.

**The setting belongs to an AWS account, not to an API key**, and AWS keeps a
separate one for each Region and for each of the endpoints `runtime` and
`mantle` (the default). So two connections differ in retention only if they use
different accounts, Regions or endpoints. A Region where it was never set is at
`default`. To change it (the key needs permission; private_ai never does this):

    # endpoint "runtime"
    curl -X PUT https://bedrock.REGION.amazonaws.com/data-retention \
      -H "Authorization: Bearer $AWS_BEARER_TOKEN_BEDROCK" \
      -H "Content-Type: application/json" -d '{"mode": "none"}'

    # endpoint "mantle"
    curl -X PUT https://bedrock-mantle.REGION.api.aws/v1/data_retention \
      -H "Authorization: Bearer $AWS_BEARER_TOKEN_BEDROCK" \
      -H "Content-Type: application/json" -d '{"mode": "none"}'

This is what AWS reports about itself; private_ai cannot check what AWS does.

## How private is it?

One line sums up your setup, at the start of a chat in the terminal and at the
top of the web page:

    Privacy 3/5 (model) · Safety 3/5 (files) · Availability 1/5 ⚠ no backup found · Smart 5/5

Each goes from 1 to 5, and more is better. `private-ai status`, `/status` in a
chat, or a click on the line in the web page gives the reason for each.

| | Privacy: who can see it | Safety: what could go wrong | Availability: will I still have it | Smart: how capable |
|---|---|---|---|---|
| 5 | Never leaves this computer | What could do harm is confined or asked about | Backed up elsewhere, restoring tried | A frontier model |
| 4 | Stays on machines you run | One protection is missing | Backed up in another place | Large, beyond a 24GB GPU |
| 3 | A company that keeps nothing | A lost or misused computer would expose something | One backup | What a 24GB GPU can run |
| 2 | A company that may keep it, or does not say | Much can happen without asking | A synced copy or an old backup | What a small GPU can run |
| 1 | A company that may train on it | Anything can happen without asking | A single copy | What a laptop without a GPU can run |

* **The weakest part decides**, and is named in brackets. ⚠ marks what can
  really hurt.
* **Unknown is never counted as good.** A question mark means something could
  not be found out.
* **A conversation remembers where it has been.** Once it has gone to a less
  private model, switching back does not raise its score. Web search counts from
  the first search or page in that conversation. Conversations from before this
  was recorded show a question mark.
* **Smart is an estimate**, from the model's name and size.

Say what the program cannot see for itself at the end of the config file:

    [privacy]
    backup = "offsite"                  # none, nearby, offsite, or tested (offsite, and restoring was tried)
    disk_encrypted = true

    [privacy.places]                    # whose machine it is: my_network, my_server or company
    "gpu.example.org" = "my_server"     # a server with models, or the one your files are synced with

    [privacy.terms.my_provider]         # what a provider you added promises
    retention = "none"                  # none or kept
    training = "no"                     # no or yes
    basis = "contract"                  # contract or policy

    [privacy.smart]                     # your own opinion, by part of a model's name
    "glm-5.4" = 5

What you say never overrules what AWS reports for a Bedrock connection. The
whole assessment is JSON (`private-ai status --json`), and the latest is in
`~/.local/share/private_ai/assessment.json` for other programs to show in their
own way; `src/private_ai/assessment.py` describes it. A new thing to assess is
one more function there.

### In your own words

Much of it cannot be seen by a program, or fits none of these settings. Describe
it in `~/.local/share/private_ai/privacy.md`, or in the box that opens with a
click on the line in the web page:

    - My home folder is backed up every night to a disk at my sister's house.
    - A copy goes to my Dropbox, without encryption.
    - My son also uses this computer, with my login.

A model reads this next to the program's own findings and adjusts the scores. It
does so when you ask (`/assess`, `private-ai status --assess`, or "Save and
assess") and by itself when your setup or your notes have changed: another
provider, another backup, a folder that is now synced. With a local model it can
take a minute or two; you can carry on meanwhile. Without notes it never runs.

A model can be wrong, so the program holds it to these rules:

* Each change has to rest on words that really are in your notes, and they are
  shown with it.
* It can lower a score, but raise only one the program could not check. It cannot
  overrule what AWS reports, or where your prompts go when that was checked.
* It does not judge how smart a model is.
* After 30 days, what it said gets a question mark.

Your notes are a list of weak points, so **only a model on this computer reads
them**, unless you name another provider:

    [privacy]
    assessor = "bedrock_zdr"            # or "off": only when asked, and then a local model
    assessor_model = "..."              # otherwise that provider's default

The automatic part then sends your notes to that provider too.

It looks at private_ai's own files, not at your project folders, mail account or
phone. It finds Nextcloud, Dropbox, OneDrive and iCloud folders and Déjà Dup
backups, and no other kinds.

## As a desktop application

`private-ai web` serves the page until you press Ctrl-C. `private-ai app` is
the same page for a dock or taskbar icon:

    private-ai app             # open the window, starting the server in the background if needed
    private-ai app --status    # is the server running, and is it busy
    private-ai app --restart   # stop it and start it again, after changing the config file, say
    private-ai app --stop
    private-ai app --install   # add a Private AI icon to your applications
    private-ai app --uninstall

* **The server stays running** after the window is closed, so replies and
  research carry on and reminders are waiting when you look. Opening the icon
  again opens a window on the same server. With `--quit-when-closed` it stops
  itself once no window has been open for a few minutes and nothing is
  running; unfinished replies and research keep it alive until they are done.
* **The window** is one of its own, without tabs or an address bar, if
  Chrome, Brave, Chromium or Edge is installed. Otherwise, or with
  `--window tab`, it is a tab in your usual browser.
* **Installing.** `--install` remembers the options given with it, so
  `private-ai app --install --quit-when-closed` makes an icon that behaves
  that way. Add `--login` to start the server whenever you log in. On Linux
  the icon's right-click menu has Restart and Stop. Then pin it: on Linux,
  find Private AI in your applications; on a Mac, drag it to the Dock from the
  Applications folder inside your home folder.
* **After changing the code** (a `git pull`, say) there is nothing to do. The
  server notices within seconds, checks that the new version starts, and
  restarts itself once no reply or research is running. A page left open
  reloads itself, or shows a button if you are in the middle of something.
  While something is running, the page offers to stop it and restart now. If
  the new version does not start, the old one carries on and `app.log` says
  why. What you allowed "for this session" is asked again after a restart.
  `private-ai app --restart` restarts at once, with the options it had; replies
  and research that were running are stopped, and it tells you so. Use it after
  changing the config file, which is not watched.
* **Keys.** An icon does not see what your terminal's shell sets, so API keys
  must be in the config file, not only in environment variables.

The server listens on port 8767 on this machine only (`--port` changes it).
Its record, `app.json` in the data folder, holds its secret, readable only by
you; `app.log` beside it says when it started and stopped.

### Setting it up on a Mac

1. Install Python 3.11 or later from python.org. The Python that comes with
   macOS is older.
2. Get the code somewhere other than Documents, Desktop or Downloads, which
   macOS guards from background programs:

       git clone <this repository> ~/git/private_ai
       cd ~/git/private_ai

3. Write `~/.config/private_ai/config.toml` with `default_provider` and the
   provider's key (see `src/private_ai/providers.py`), and `chmod 600` it.
4. Check it, then install the icon and have it start at login:

       PYTHONPATH=src python3 -m private_ai check fireworks
       PYTHONPATH=src python3 -m private_ai app --install --login

5. Drag Private AI from `~/Applications` to the Dock.

To update: `git pull`. The server restarts itself as the new version.
(A server from before it could do this has to be replaced once: click the icon.)
(With `pip install -e .` done once, `private-ai` works in place of
`PYTHONPATH=src python3 -m private_ai`.)

## Schedule

The assistant keeps your schedule: tasks and events. Tell it in any
conversation, in the terminal, the web page, a coding task or by voice:

    you> Dentist on Thursday at 2 for an hour, and I must renew my passport by the 15th.
    you> Remind me at 5 to call Bob.
    you> What have I got this week?
    you> I've sent off the passport form. Move the dentist to Friday at 10.

* **A task** is something to do. It stays open, and becomes overdue, until it
  is marked done. It need not have a date.
* **An event** happens at a time and passes by itself.
* Either can repeat: daily, on weekdays, weekly, monthly or yearly. Marking a
  repeating task done moves it to its next date.

The assistant changes the schedule without asking, as it does its memory, and
each change is shown as it is made, with the weekday and date so that a
mistake is noticed. Every item has a number, such as #12.

**What the assistant sees.** Every conversation is given the current time and
what is open: overdue tasks, today, the next seven days, and tasks with no
date. So it can answer "am I free on Thursday?" without looking anything up,
and it says at the start of a conversation if something is overdue or about to
begin. For other dates, or for what was done, it looks in the schedule itself.
This goes to the model in use, so with a cloud provider your schedule is sent
to that provider with each message. The research agent never sees it.

**Reminders.** A reminder is due 15 minutes before something with a time, and
on the day for something with only a date, unless you say otherwise ("remind
me a day before", "no reminder").

* In the terminal, due reminders are printed above the next `you>` prompt.
  One that comes due while the prompt is waiting is shown when you next press
  Enter. On starting, `chat` and `code` print what is overdue and what today
  holds.
* In the web page, a reminder appears at the top of the side panel and is
  counted in the tab's title, until you press OK, or Done for a task. With
  "Show reminders as desktop notifications", under Schedule, the browser also
  raises a notification, for as long as the page is open in some tab.
* By voice, the assistant knows what is due and says so when you next speak.
  It does not speak up by itself.
* Nothing reminds you while no part of private_ai is running.

    private-ai agenda                  # overdue, today, the next 7 days, and tasks with no date
    private-ai agenda --days 30
    private-ai agenda --done 12        # mark item 12 as done
    /agenda [DAYS]                     # the same, in the terminal chat
    /done 12                           # and /done 12 undo to open it again

In the web page, "Schedule" in the side panel shows the same list, with a box
to tick a task done and a cross to delete an item.

The schedule is one file, `~/.local/share/private_ai/schedule.json`, with
dates written as `2026-12-03` or `2026-12-03T14:00` in your local time. You
can edit it by hand; if it cannot be read afterwards, the assistant says so
and leaves it alone. It is separate from Google Calendar, which the assistant
can read but never change: see the next section.

## Topics: what it knows about your life

Besides single facts (`remember`), the assistant keeps a short file on each
subject that comes up again: your nutrition, a health condition, a book, a plan.
Each says what is true now, what is still open, and what happened, and every
line names the conversation it came from.

* **By voice it fills itself.** When a voice conversation has been quiet for 20
  minutes, a model (the one the voice agent uses) writes a short note on it and
  updates the topics. Conversations in the terminal and the web page are not
  written up yet, but they do use the topics.
* **It is used when the subject comes up.** Every conversation but a coding task is
  given the titles and summaries, and a topic in full once a message touches it.
* **Nothing is lost.** A fact that is replaced moves to "What happened". What
  the assistant said, and you did not, is marked as not confirmed.
* **You can correct it**, in conversation ("that's wrong, I stopped the
  muesli") or in the files, which are plain text.
* **Private topics.** "Keep my therapy topic on this computer" marks it local:
  a cloud model is then shown neither the topic, nor its title, nor the
  conversations that touched it. What was said before that has already been sent.
* **Private projects.** Conversations in a project for local models only are
  not written up, because topics are shown to every model. A note made before
  the project was private is kept from cloud models.
* What other people wrote does not become a memory. After mail or a captured
  page is read, and in an answer about the calendar, only what you said yourself
  is used.

    private-ai topics                          # what there is
    private-ai topics nutrition                # print one
    private-ai topics therapy --privacy local  # only for models on this computer

The files are in `~/.local/share/private_ai/memory/`: `topics/` and
`episodes/` (the notes). The design, and what is still to come, is in
[MEMORY_DESIGN.md](MEMORY_DESIGN.md).

## Gmail and Google Calendar

The assistant can read your Gmail and your Google Calendar. It cannot send,
answer, archive, delete, or add or change an event: it asks Google for two
read-only permissions, and Google enforces them.

Setting it up, once:

1. In the [Google Cloud console](https://console.cloud.google.com/auth/overview),
   in a project with the Gmail API and the Google Calendar API turned on, set
   up the consent screen (audience: External) and add your own address under
   Audience, Test users.
2. Under Clients, create a client of type "Desktop app", and save the file it
   offers for download as `~/.config/private_ai/google_client.json`. Or put
   `client_id` and `client_secret` under `[google]` in the config file.
3. Run `private-ai google`, or in the web page press "Mail and calendar" in
   the side panel and then "Connect a Google account", and agree in the
   browser that opens. Google warns that the app is not verified; it is
   yours, so continue.

    private-ai google                  # connect, or say which account is connected
    private-ai google --again          # sign in again, or with another account
    private-ai google --disconnect     # forget the sign-in and cancel it at Google

While the consent screen is in "Testing", Google ends the sign-in after 7
days; run `private-ai google --again`, or publish the app (it stays unverified,
which is fine for your own use) to make it last.

What to know:

* With a cloud provider, the mail and events the assistant reads are sent to
  that provider, like anything else in the conversation. Every question says
  so. With a local model they stay on this machine.
* Each search of your mail, each message read and each look at the calendar is
  asked about, unless you answer "for this session" or "always", or write a
  rule (actions `mail` and `calendar`, matched by the account's address).
* Mail is text that anyone can send you, and it may be written to steer an
  assistant. So it is marked as untrusted; links in it that sign someone in or
  reset a password, and one-time codes, are withheld from the model; and once
  mail or the calendar has been read in a conversation, the assistant asks
  before it remembers anything, changes your schedule or sends a web search.
* Attachments are named but not opened. The calendar shows the calendars
  ticked in Google Calendar, with times in this machine's time zone.
* The sign-in is kept in `~/.config/private_ai/google_token.json`, in the
  folder the assistant's own file tools and commands cannot reach.
* **By voice**, the calendar is read without asking, and mail after one yes in
  each conversation. A rule in `approvals.toml` with `ask` or `deny` is stricter.
  Each search of the web, and each thing kept or put on the schedule, is still
  asked about once either has been read.
* **On a machine without a browser**, `private-ai google --paste` signs in with the
  browser of another computer. A service that may not write to its config folder
  can keep the sign-in elsewhere: `PRIVATE_AI_GOOGLE_TOKEN=/path/to/file`.
* Connecting or disconnecting in the web page takes effect at once, in
  conversations already open too. After `private-ai google` in a terminal,
  a server that is already running needs restarting (`private-ai app --restart`).

## The web

The agent can search the web, read your news feeds and read web pages.

    private-ai providers                   # also lists the search services
    private-ai search "a query"            # try the search service chat would use
    private-ai search "a query" --with wikipedia

No single search service is built in. Choose one with `default_search` in the
config file, with `/search NAME` in the terminal, or in the web page:

| Name | What it is | Needs |
|---|---|---|
| `searxng` | A SearXNG server you run yourself. It asks public search engines on your behalf, with no account. | a running server |
| `brave` | Brave Search API | `BRAVE_API_KEY` |
| `ollama` | Ollama's web search API | `OLLAMA_API_KEY` |
| `wikipedia` | Wikipedia only | nothing |

Without `default_search`, the first of these that is set up is used, and
Wikipedia if none is.

What leaves your machine, and when you are asked:

* **Searching.** A query goes to the search service, which your model
  provider's privacy policy does not cover. You are shown each query and where
  it is going before it is sent. You can allow one search or all searches for
  the session.
* **News.** The feeds are downloaded whole and filtered on your machine, so
  the news sites never learn what you asked about. You are not asked.
* **Reading a page.** The site sees a request from your address, with no
  cookies. A page is read without asking only if its address came from you or
  from a search or news result. For any other address, which the model made
  up, you are asked first.
* **Pages that refuse.** Many sites block programs, and pages built by
  JavaScript come back empty. Such a page is opened in the assistant's own
  browser instead (see The browser). If that fails too and you have an Ollama
  key, you are offered Ollama's page-reading service, which would see the
  address. Otherwise the agent uses the excerpt from the search result and
  says so.
* **Limits.** At most 6 searches and 8 pages per message.

Every page read is saved in `~/.local/share/private_ai/pages/`, so the agent
can find it again in later conversations. Text from the web is marked as
untrusted before the model sees it, but no marking makes a model immune to a
page written to mislead it. That is why file changes and commands go through
your approval rules (see Approvals), and why a wide rule deserves thought.

## The browser

When a page cannot be read plainly, the assistant opens it in Firefox, lets it
finish building itself, and reads what is there. This needs Firefox installed
and nothing else. It happens by itself in conversations and in research; the
model can also ask for it when a plain copy was clearly not the whole page.

    private-ai browser                     # open the assistant's browser as a window
    private-ai browser https://example.org/login
    private-ai browser --read URL          # print a page as the assistant would read it
    private-ai browser --look URL          # print it as the assistant sees it when using it

* **A profile of its own.** The assistant's browser is separate from the one
  you browse with. It starts signed in to nothing, and your everyday history,
  passwords and sessions are out of its reach.
* **You sign in, not the assistant.** `private-ai browser` opens that profile
  as an ordinary window. Sign in there to the sites the assistant should be
  able to read, and close it. From then on a page on those sites is read as
  you would see it, so sign in only where you want that. Passwords are not
  saved in the profile; the sign-in itself (the site's cookies) is. The
  assistant cannot use the browser while the window is open.
* **Reading only looks.** When the assistant reads a page this way, nothing
  is clicked, typed or submitted. The rule for addresses is the same as
  before: one that came from you or from a search or news result is read, and
  for any other you are asked.
* **A page runs.** Unlike plain reading, the site sees an ordinary browser:
  its scripts run, it loads what it likes from other sites, and this profile's
  cookies are sent. A page is closed as soon as it has been read.
* **Using a page is asked about.** The assistant can also open a page to use
  it: follow links, press buttons, fill in a form. See below.
* **Public sites only.** The browser is set up to refuse this machine and the
  local network, including when a page redirects there or tries to load
  something from there.
* **No window, and not left running.** It runs out of sight and is closed
  after two minutes without use.

Settings, if you need them, go under `[browser]` in the config file:
`enabled = false` turns it off, `firefox = "/path/to/firefox"` names the
program, `profile = "/path"` moves the profile, and `headless = false` shows
the window while the assistant reads. The profile is in
`~/.local/share/private_ai/browser/`, or, when Firefox is the snap package
(as on Ubuntu), in `~/snap/firefox/common/private_ai-browser/`, the only place
that package can use.

Some sites detect a remote-controlled browser and show a captcha instead of
the page. The assistant does not answer those. It tells you, and you can open
the page with `private-ai browser URL` and answer it yourself; the site may
then let later reads through, though some never do.

### Clicking and filling in forms

In a conversation the assistant can open a page to use it. It sees the page
as text in which everything that can be clicked or filled in has a number,
and it clicks or types by number:

    Customer name: [1 field "Customer name:" = ""]
    [4 radio "Small", off] Small
    [13 button "Submit order"]

* **Each click and each thing typed is asked about first**, like a command.
  The question for a click shows what is clicked and, for a link, where it
  leads. The question for typing shows the exact words and the field, since
  whatever is typed goes to the site.
* **A site can be approved** for the session, the project or always, for
  clicking and for typing separately. After that the assistant works on that
  site without asking, and each step is still shown as it happens.
* **What looks consequential is always asked.** A button or link that says
  buy, pay, order, send, submit, post, delete, sign up, sign out and the
  like, or that belongs to a form with a password or card field, is asked
  about every time with a warning, even on an approved site. This goes by the
  words on the button, so it is a help and not a guarantee: approve a whole
  site only where a wrong click costs little.
* **Never passwords or card numbers.** The assistant cannot type into a
  password or payment card field, or choose a file to upload. Sign in
  yourself with `private-ai browser`.
* **The page stays open** between steps, running as pages do, until the
  browser has gone unused for fifteen minutes. Research never clicks or
  types; it only reads.

What it does not do yet: pages inside frames are not shown, there is no
dragging, hovering or scrolling, and it will not open this machine or the
local network, so it cannot test a web app you are developing.

To run SearXNG on this machine only, with Docker:

    mkdir -p ~/.config/searxng
    cat > ~/.config/searxng/settings.yml <<EOF
    use_default_settings: true
    server:
      secret_key: "$(python3 -c 'import secrets; print(secrets.token_hex(32))')"
      limiter: false
    search:
      formats: [html, json]
    EOF
    docker run -d --name searxng --restart unless-stopped -p 127.0.0.1:8888:8080 \
      -v ~/.config/searxng/settings.yml:/etc/searxng/settings.yml:ro searxng/searxng

Then in `~/.config/private_ai/config.toml`:

    default_search = "searxng"

    [news]                              # optional: your own feeds instead of the built-in four
    feeds = ["https://feeds.bbci.co.uk/news/world/rss.xml"]

## Pages from your own browser

Some sites are only worth reading signed in, with a person at the controls,
and turn a program away: Reddit, Facebook, X and the like. For those the
assistant does not browse at all. You do, in your everyday browser, and a
small extension hands it the page you are looking at when you say so.

    private-ai extension          # how to install it, and the key it needs
    private-ai extension --list   # the pages sent so far

Setting it up, once:

1. Run `private-ai extension`. It prints a folder and a key.
2. In Chrome or Chromium open `chrome://extensions`, turn on Developer mode,
   press Load unpacked and choose that folder. (Firefox can load it too, from
   `about:debugging`, but forgets it each time Firefox closes.)
3. Press the private_ai button in the toolbar and paste the key.

Using it: with private_ai running (`private-ai app` or `private-ai web`), go
to any page, open what you want read, and press the button. It shows how much
text there is and offers to send the whole page, or only the text you have
selected. Then ask the assistant: "what do you make of the thread I sent?"

* **It reads only when you press the button.** The extension asks the browser
  for the page in front of you at that moment and for nothing else. It has no
  access to other tabs, your history or your passwords, and nothing of it
  runs in a page you have not pointed it at.
* **It sends what is on the page as you see it**, as text: replies you
  opened, what you scrolled far enough to load, a post you are drafting.
  Hidden parts, and what is typed into password and other one-line fields,
  are left out. A site that only keeps on the page what is near the screen
  (X does) gives only that.
* **It goes to this computer and nowhere else**: to private_ai on 127.0.0.1.
  The site sees nothing different from a person reading.
* **It never acts.** It cannot click, type, post or reply, and neither can
  the assistant through it. The assistant suggests; you do.
* **The key only lets a page in.** Nothing can be read or started with it,
  and a web site's own page cannot use it. Until you run `private-ai
  extension` there is no key and the door is shut. `--new-key` replaces it.
* **Each page is kept as a text file** in
  `~/.local/share/private_ai/captures/`, named by date, site and title, with
  its address and the time at the top. They are yours to read, copy into
  your notes, or delete. The assistant can list and search them later.
* **A cloud model is asked about.** With a model on this machine a page you
  sent is read straight away. With a cloud provider you are asked first, and
  told where it would go: a page you are signed in to may hold other
  people's posts and your own messages.
* **What is on such a page is other people's writing**, so it is treated as
  mail is: marked as untrusted, and once one has been read in a
  conversation, nothing is kept in memory or the schedule and no web search
  is sent without your seeing it first. An address found in it is asked about
  before it is opened.

## Research

The research agent takes a topic and works through five steps:

1. Plan the search queries.
2. Search, and read the pages, taking notes on each.
3. Look for what is missing, then search and read again.
4. Plan the report. The model thinks through what the notes establish and
   writes an outline: for each section, the points to make, the sources for
   each, and its reasoning. The plan is kept, and you can read it.
5. Write the report from the plan and the notes. This pass asks the model for
   little thinking, since the thinking is in the plan.

    private-ai research "How do heat pumps perform below freezing?"
    private-ai research --list
    private-ai research --show 1 > report.md
    private-ai research --plan 1           # the outline and reasoning behind report 1
    private-ai research --retry 1          # write the report again from saved notes

In the terminal chat use `/research TOPIC`. In the web page, research is
listed in the side panel under the conversations: "New research" starts a job,
which runs in the background while you carry on, for as long as
`private-ai web` is running, and clicking one opens its report. Like a
conversation, each piece of research gets a short title, an emoji and a colour
from the model, which is shown only the topic for this. You can also just ask
for research in a conversation: the assistant proposes a topic and you approve
it.

* **One approval, stated limits.** Starting a job allows up to 8 searches with
  the current search service and up to 16 pages, without a question for each
  (`--searches` and `--pages` change the limits on the command line).
* **The researcher sees only the topic.** It is not given your memory,
  conversations or files, so nothing private can end up in a search query
  unless you wrote it in the topic.
* **Pages that refuse are read with the browser**, if there is one, which is
  on this machine and uses the sign-ins you gave it. Those it cannot read
  either are skipped, and listed in the saved job. No third-party reading
  service is used.
* **A job that was cut off is marked interrupted**, whether the program was
  closed or the computer went off. If it had finished reading, the report can
  be written from the saved notes (`--retry`, or "Write the report again").
  Otherwise "Start again" begins a new job on the same topic.
* **Reports are kept** in `~/.local/share/private_ai/research/`, with the notes
  and sources behind them. The assistant sees the list of reports in every
  conversation and can read them, so you can discuss one later.

A report is only as good as the pages found and the model that read them.
Check the sources before relying on a claim.

## Files

The agent can read and write local files, but only with your approval. The
question says whether the contents would stay on your machine or go to a cloud
provider. Before a file is written you are shown what would be written: the
contents of a new file, or the lines that change in an existing one.

* The folder holding your API keys and approval rules is always off limits.
* The assistant cannot write to its own data folder with the file tools.
* Places that usually hold secrets (`~/.ssh`, `~/.aws`, browser profiles
  including the assistant's own,
  `.env` files, private keys and the like) are asked about every time, with a
  warning, whatever you have approved.
* Writing a file the system runs by itself (`~/.bashrc`, autostart entries,
  git hooks, system folders) also carries a warning every time.

These lists cover well-known locations and cannot be complete. Read the path
in every question.

### Attaching a file

In the web page, the paperclip beside the message box opens your computer's own
file chooser. Pick one or more files, ask your question, and the assistant can
read them in that conversation. It reads Word, Excel, PowerPoint, OpenDocument,
PDF and any plain text, up to 30 MB each.

* **It is not uploaded anywhere.** The page hands the file to private_ai on
  this computer, which keeps its text (not the file) in
  `~/.local/share/private_ai/attachments/`. With a cloud provider, what the
  assistant reads of it is then sent there, as with any file; the page says so
  beside the file before you send it, and you are not asked again.
* **It is the file as it was when you attached it.** After changing it, attach
  it again. The assistant cannot change your copy.
* **Only text is taken**: no pictures, charts or layout, so a photo or a scan
  is refused. A spreadsheet formula is seen as its last result.
* A document may be other people's writing, so once one has been read the same
  care is taken as after mail: you are asked before anything is remembered,
  scheduled or searched for.
* The text is deleted with the conversation. A file chosen but never sent is
  removed after a day, when private_ai next starts.

PDF files are read with what macOS has built in, or on Linux with `pdftotext`
(the `poppler-utils` package). Files from Pages, Numbers and Keynote, and
Office files from before 2007, have to be exported or saved in a newer format first.

### Projects

A project, such as "Finances", is a folder that several conversations share.
In the web page, press + beside Projects and give it a name. Its conversations
are then listed together, and each can read everything in the folder.

* The folder is made in `~/Private AI/` (`$PRIVATE_AI_PROJECTS` names another
  place), or you can use one you have. Documents was avoided because a Mac may
  copy it to iCloud.
* A file you attach in the project is saved in its folder, whole, and never
  over another of the same name. Files put there any other way count too.
* Files in the project are read without a question, and what is read goes to
  the provider in use. Changing one asks. The assistant can write text files
  such as notes and .csv, not Word or Excel files.
* "Project" above a conversation moves it into a project or out of one.
* Removing a project leaves its folder and its conversations. Deleting a
  conversation leaves the project's files.

In the folder is `private_ai_project.json`, which every conversation in the
project is told about, as it is at that moment:

    {
      "name": "Finances",
      "about": "Our household accounts. The tax year starts in April.",
      "include": [
        {"path": "/home/me/Documents/Taxes", "note": "old tax returns"},
        "/home/me/Desktop/mortgage.pdf"
      ],
      "local_only": false,
      "accountant": "Ann, ann@example.com"
    }

`include` lists files and folders kept elsewhere that belong to the project.
You can add any other keys; they are passed to the model as they are. Edit the
file by hand, under "Files and details" on the page, or by telling the
assistant, which asks you before every change to it.

**The file cannot give permission by itself**, since the assistant can propose
changes to it and a folder may come from someone else. A place added on the
page may be read at once. One that got into the file another way is marked ⚠
on the page, and reading it asks until you allow it there.

**Local models only** keeps a project from cloud providers. Its conversations
are not sent to one, and a conversation elsewhere that uses one cannot open its
files or the saved conversations, or find what was said in it. What is said
there cannot be moved out, and the assistant asks before remembering anything
from it. The file can turn this on; only the page can turn it off. It does not
reach commands you let a coding task run, or what you paste elsewhere yourself.

### Secrets

What looks like a password, key or token is withheld from the model. Text on
its way into a conversation (what you type, a file, a command's output, a web
page) is scanned, and each such value is replaced by a marker:

    db_password = "[REDACTED:assignment]"
    postgres://bob:[REDACTED:url-credentials]@db/shop

You are told each time ("withheld 1 secret value (assignment) from the
model"). The conversation is saved with the markers, so a secret cannot reach
a provider later either, whichever one the conversation is continued with.

* **A file of secrets** (`.env`, a key file and the like, the same names that
  carry a warning above) is read with every value withheld, whatever it looks
  like.
* **The assistant can still edit around a secret.** In an edit, a marker
  stands for the value the file has there, and the value is kept. A marker is
  never written into a file in place of a value.
* **Nothing that looks like a secret leaves in a search, a web address, a
  research topic or text typed into a web page.** A search query over 200
  characters is refused too: a query is a few words, not a piece of your work.
* **Conversations and memory from before** are scanned as well: a saved
  conversation when it is next continued, your memory and schedule each time
  they are sent.

This is done the same way for a cloud provider and a local model, with one
option for a model on this machine, in the config file:

    secrets_to_local_model = true       # the default is false

With it, a local model is shown the real values while it answers the message
in which they came up, for the rare case where it has to do something with
one ("log in to the test database with the password in settings.py"). They
are still saved as markers, so from your next message on the model sees
markers again, even if you have switched to a cloud provider by then. What
the model writes during that message is saved with those values replaced, and
it cannot put one in its memory, your schedule, a search or a web page. A
value shorter than six characters is never shown, since it could not be
recognised again reliably. A cloud provider is never shown a secret, whatever
this is set to.

The scan recognises the usual shapes: private keys, well-known token formats,
passwords in addresses and on command lines, and values assigned to names
such as `password`, `secret`, `api_key` or `auth_token`. It misses secrets that
look like nothing in particular, and now and then it withholds something
harmless. A command that is allowed to run can still read anything, though
its output is scanned like everything else.

### Seeing and undoing what was changed

    /diff [FILE]                       # what the assistant changed in this conversation
    /undo                              # put back the files your last request changed

`/diff` shows each file the assistant wrote or edited in the conversation, as
it was before the first change against what is there now. `/undo` puts back
the files changed by the last request that changed any. It shows what it will
restore and asks first. Typed again, it goes back one request further. In the
web page both are under "File changes", beside the conversation's title, which
appears once something has been changed.

* Only files changed with the assistant's own write and edit tools are on
  record. What a command changed is not: use `git diff` and `git checkout`.
* A file that has changed again since the assistant wrote it, by a command or
  in your editor, is left alone, and you are told.
* Undo restores file contents and nothing else a request did.
* The assistant is told which files went back, with your next message.
* The originals are kept in `~/.local/share/private_ai/changes/`, readable
  only by you, so undo still works after a restart. They are never sent to a
  model, and go when the conversation is deleted. A binary file, or one over
  500,000 characters, is listed without its original and cannot be put back.

## Coding

    cd your/project
    private-ai code                    # work on the code here, in the terminal
    private-ai code --resume           # carry on with the latest conversation
    private-ai code --read ~/code/mylib    # and let it read a library the project uses

In the terminal the project is the git repository around the current folder,
or the folder itself if there is none. In the web page, "New coding task"
asks for the code folder: it starts as the one `private-ai web` was started
in, and you can type any other, with folders you have used before offered as
you type. A task stays with the project it was started in.

A task can also be given folders it may read besides the project, such as a
library the code calls. Files in the project and in these folders are read
without a question, since naming a folder for the work is saying it may be
looked at. Nothing else changes: writing there still asks, `deny` and `ask`
rules still apply, and secrets still carry their warning. A search for files
with no folder given looks through all of them. Name them with `--read` (once for each
folder) or `/read FOLDER` in the terminal, or under "May also read" in the web
page, where they can be added and removed at any time. They are kept with the
conversation, not in the rules file.

A coding task has four more tools: edit part of a file, find files by name,
search file contents, and run a command. To test a program that asks questions, the assistant gives the answers along
with the command, and you see them in the approval question. An edit whose
text differs from the file only in spacing is applied to the place meant; the
change shown to you is the real one. A search gives up on a folder too
big to get through (200,000 files or 20 seconds) and says so, rather than
keeping you waiting. It can take up to 100 rounds of tool
use for one message. The conversation is saved after every round, so work that
is stopped, fails or is cut off keeps what was done up to then.

A model can get stuck, making the same failing call again and again. A call
identical to one that has just failed is not run again (so you are not asked
twice for what you refused), and after six calls in a row that failed or only
repeated an earlier one, the work stops and says so. This applies in every
conversation, not only coding.

### The sandbox

On Linux, a command runs in a sandbox. In it, a command can:

* **change files** in the project and in a temporary folder of its own
  (`$TMPDIR`), and nowhere else;
* **read** the system and your home folder, so that tools installed there
  work, except the places secrets are kept (`~/.ssh`, `~/.aws`, browser
  profiles and the rest of the list under Files) and this program's own
  config and data. Folders the task may read are readable; anything else
  outside your home folder is not there for it;
* **use no network** but its own 127.0.0.1. A test can start a server and
  talk to it, but nothing can be fetched or sent, and services running on
  this machine (a database, Docker, your SSH agent) cannot be reached.

Whatever the command starts is confined with it, and it cannot take the
confinement off. It needs nothing installed: it uses what the Linux kernel
gives every user (Landlock, a network namespace, seccomp). Where the kernel
does not let a user make a network of their own, a command gets no network at
all, not even 127.0.0.1, and the question says so.

**Running outside it.** A command that cannot work there, because it has to
install a package, fetch from a remote or reach a database on this machine, is
asked for by the assistant as one to run outside the sandbox, with its reason.
That is a different question, marked OUTSIDE, and outside the sandbox a
command can do anything you can. An approval for a command in the sandbox
does not cover it outside: "any command in this task" means in the sandbox,
and so does a saved `run` rule. To allow some commands outside without
asking, answer the question with a wider approval or write a rule with
`action = "outside"`. `ask` and `deny` rules for `run` apply outside as well.

What the sandbox does not do:

* A secrets file inside the project, such as `.env`, can be read by a command.
  Hiding it would stop commands making files beside it. What a command prints
  is still scanned for secrets.
* The project's files are the command's to change, among them ones that run
  later, such as a Makefile or a test. Two that git runs or obeys,
  `.git/hooks` and `.git/config`, are put back if a command in the sandbox
  changes them, and you are told.
* A folder that holds a hidden place, such as your home folder itself, cannot
  be listed by a command, though what is in it can be opened by name.
* Caches are not shared with your own: a command gets an empty cache folder
  for the task, so a build may be slower the first time.

Settings, under `[sandbox]` in the config file:

    enabled = false                     # run commands unconfined
    write = ["~/.cache/go-build"]       # more folders commands may change

On a Mac, or a Linux too old for Landlock (before 5.13), there is no sandbox:
`private-ai code` says so when it starts, and so does the page. There, and
with `enabled = false`, a command that is allowed to run can do anything you
can: read any file, use the network, delete things. Approving commands is then
the only control, so approve patterns with that in mind (`cat *` allows
reading any file and sending it to the model).

Wherever it runs, three things are done for a command: the API keys this
program uses are removed from its environment, nobody can type into it, and
it is stopped after a time limit (two minutes unless the model asks for more,
ten at most) along with everything it started. The status line shows the
limit while a command runs. The model itself may take as long as it needs,
provided it is never silent for ten minutes.

## Voice

    private-ai voice                   # serve the agent to a voice front end on this machine
    private-ai voice --port 8766 --provider fireworks --token-file /path/to/secret

This is the agent for a program that holds the microphone and the
loudspeaker. That program turns speech into text and text into speech;
private_ai neither hears nor speaks. It is sent what you said and returns the
reply as it is written, along with the model's reasoning, a short line for
each thing it does ("Searching the web.") and any question for you. The
protocol is described at the top of `voice.py`.

* **This machine only, and one secret.** It listens on 127.0.0.1, and every
  request needs the secret in the token file, which is made on first use
  (`voice.token` beside the config file unless you name another). To let a
  front end running as another user read it, give the file a group; a file
  that everyone can read is refused.
* **Fewer tools.** A voice conversation can remember and forget, keep your
  schedule, search your earlier conversations, search the web, read news and pages, and start and
  read research. It cannot touch files, run commands or use the browser,
  because an approval given by ear cannot show you what you are approving.
* **Questions are asked aloud.** A search query or a research topic is read
  to you before it is sent, and what you say next is the answer. Only a plain
  yes or no counts, within five minutes; a full sentence does too, if it plainly
  says to go ahead ("yes, I do want you to look at my mail"). "Yes to all" covers later searches
  in that conversation, where the question offers it. Wider approvals cannot
  be given by voice. A long topic is read only as far as its first words; say
  "details" to hear all of it. Anything else you say withdraws the question
  and is taken as a new message.
* **Research comes back by itself.** It runs in the background, and the
  model is told when the report is ready: with your next message, whichever
  conversation that is in, or at once if the front end asks.
* **What you interrupt is remembered as you heard it.** The front end says
  how much of a reply was played, and the rest is not kept, so the model does
  not later assume you heard it.

Voice conversations are saved with the others. Run it as a user of its own if
the machine does other things that matter: it reads web pages while holding
your memory.

## Approvals

Reading a file, changing a file, running a command, clicking or typing on a
web site in the browser, and reading your Google mail or calendar each need
approval. A question can be answered five
ways:

    y) yes, once
    s) yes, and the same for this session
    p) yes, always in this project
    g) yes, always, everywhere
    n) no

Instead of choosing, you can say what to do instead ("use the test database",
"put it in docs/"). That is a no, and the assistant is given your words, so it
does not have to guess why. In the web page there is a box for it under the
answers.

The wider answers cover more than the one request, and the question says what:
any file in a folder, commands of a kind, such as `git status *`, or clicks
on one site. A command
line joined with `&&`, `;` or `|` is allowed only when every part is. One that
writes its output to a file, runs in the background or uses another command's
output is asked about each time, and so are programs that run whatever they
are given, such as `sudo`, `bash -c` and `xargs`.

In a coding task a question about a command has one more answer: any command
in this task, without asking. It is for leaving a test-and-fix loop to run
while you are away, where every run is a different command line and no
pattern would cover them. It covers commands in the sandbox only, where there
is one. It lasts until the program stops, is never saved,
and in the web page is a checkbox at the top of the task that you can also
set or clear yourself. `ask` and `deny` rules still apply, and so do the
warnings about secrets. It allows exactly what the section on the sandbox
above describes, so use it where that is acceptable.

An approval given while a local model is in use does not carry over to a cloud
provider: it is saved for local models only.

"Always" answers are saved in `~/.config/private_ai/approvals.toml`, which you
can also write by hand. The assistant cannot read or change that file.

    [[rule]]
    decision = "allow"            # allow, ask or deny
    action = "run"                # read, write, run, outside, click or type
    match = "git status *"        # a command pattern, a path pattern, or a site
    project = "/home/me/code/x"   # optional: only in this project
    local_only = true             # optional: only with a local model

    [[rule]]                      # never without asking, whatever else is allowed
    decision = "ask"
    action = "run"
    match = "git push *"

    [[rule]]                      # never at all
    decision = "deny"
    action = "write"
    match = "/etc/*"

    [[rule]]                      # follow links and press buttons on this site unasked
    decision = "allow"
    action = "click"
    match = "en.wikipedia.org"

When rules disagree the strictest wins: deny, then ask, then allow. For paths,
a folder covers everything in it, `*` matches anything including `/`, and a
pattern that is not absolute is taken inside the project. For `click` and
`type` the match is a site: `example.org` covers it and every name under it,
such as `www.example.org`, and `*` covers every site.

    private-ai approvals               # the saved rules that apply in this project
    /rules                             # the same, in the terminal chat, with session approvals

The trust level sets the starting point, with `--trust` on `chat`, `code` and
`web`, or `trust = "..."` in the config file:

| Level | Allowed without asking |
|---|---|
| `ask` | Nothing, except that a coding task may read the folders it was given. This is the default. |
| `project` | Reading and changing files inside the project. Commands still ask. |
| `all` | Everything, including any command and the warnings above. |

`all` is for a machine where nothing matters, such as a throwaway virtual
machine. Deny rules still apply under it. On a machine that matters, stay with
`ask` and add `deny` and `ask` rules for what must never happen unseen.
