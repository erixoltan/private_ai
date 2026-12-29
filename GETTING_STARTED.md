# Getting started with private_ai

private_ai is a personal AI assistant that runs on your computer. Your
conversations, its memory of you, your schedule and your research reports are
plain files on your machine. The only thing that leaves it is what you send to
the model you choose, and you choose where that model runs.

This guide takes you from nothing to a first conversation. It takes about ten
minutes. The [README](README.md) describes every feature in full.

## 1. What you need

* Linux or a Mac, with Python 3.11 or later (`python3 --version`).
* One place to run a model. Pick whichever suits your computer:

| Provider | Name in private_ai | Where the model runs | What you need |
|---|---|---|---|
| Ollama, local | `ollama` | On your machine. Nothing leaves it. | A good GPU (or patience) and [Ollama](https://ollama.com/download) installed |
| Ollama cloud | `ollama_cloud` | Ollama's servers | An Ollama account and API key |
| Fireworks | `fireworks` | Fireworks' servers | A Fireworks account and API key |
| Baseten | `baseten` | Baseten's servers | A Baseten account and API key |
| Amazon Bedrock | `bedrock` | AWS | A Bedrock API key |

A computer without a GPU should use one of the cloud providers. You can set up
several and switch between them at any time.

## 2. Install

    git clone git@github.com:erixoltan/private_ai.git ~/git/private_ai
    cd ~/git/private_ai
    python3 -m venv .venv      # on Ubuntu or Debian, first: sudo apt install python3-venv
    .venv/bin/pip install -e .
    source .venv/bin/activate  # puts private-ai on your PATH in this shell

Run the `source` line again in each new terminal, or call
`~/git/private_ai/.venv/bin/private-ai` directly.

To try it without installing anything, run `PYTHONPATH=src python3 -m private_ai`
from the repository in place of `private-ai`.

## 3. Get a model

### Local Ollama (a machine with a GPU)

    ollama pull qwen3.8:latest   # or any model from https://ollama.com/library

No key and no configuration are needed. private_ai uses local Ollama unless
you tell it otherwise, so you can skip to step 5 if you only want to use your GPU.

### Ollama cloud

1. Sign in at [ollama.com](https://ollama.com) and create a key under
   Settings, Keys.
2. Put it in the config file as `OLLAMA_API_KEY` (step 4).

The same key also gives the assistant a web search service.

### Fireworks

1. Sign in at [fireworks.ai](https://fireworks.ai) and create a key under
   API Keys in your account settings. Keys start with `fw_`.
2. Put it in the config file as `FIREWORKS_API_KEY` (step 4).

### Baseten

1. Sign in at [baseten.co](https://www.baseten.co) and create a key under
   API keys in your account settings.
2. Put it in the config file as `BASETEN_API_KEY` (step 4).

This uses Baseten's Model APIs, listed at
[app.baseten.co/model-apis](https://app.baseten.co/model-apis). The built-in
model is `zai-org/GLM-5.4`. To use another, name it in the config file:

    [providers.baseten]
    model = "moonshotai/Kimi-K3.1-Pro"                # stronger and dearer
    # model = "deepseek-ai/DeepSeek-V4.1-Flash-1214"  # cheaper

## 4. Write the config file

Keys and settings live in one file, `~/.config/private_ai/config.toml`:

    mkdir -p ~/.config/private_ai
    nano ~/.config/private_ai/config.toml

A typical file for a machine without a GPU:

    default_provider = "ollama_cloud"   # what chat uses when you do not say; without this line, local ollama

    OLLAMA_API_KEY = "..."
    FIREWORKS_API_KEY = "fw_..."

    [providers.ollama_cloud]
    model = "glm-5.4"                   # optional: without it, the first model the provider lists

    [providers.fireworks]
    model = "accounts/fireworks/models/glm-5p3-flash"   # optional: this is the built-in default

Top-level lines such as `default_provider` and the keys must come before the
first `[section]`. Leave out any provider you do not use. You can also have
several connections to one provider, with different keys and privacy settings:
see "Several connections to one provider" in the README.

The file holds secrets, so make it readable by you alone:

    chmod 600 ~/.config/private_ai/config.toml

A key may instead be set as an environment variable of the same name, which
takes precedence over the file. Prefer the file: the desktop icon (step 7)
does not see what your shell sets.

## 5. Check that it works

    private-ai providers       # what is configured, and each provider's data policy
    private-ai check           # connect to each provider and ask its model to say "pong"
    private-ai check fireworks # or just one

A working provider looks like this:

    ollama_cloud (cloud) https://ollama.com/v1
      ok    reachable, 27 models available
      ok    chat with glm-5.4 in 0.9s: 'pong'

`SKIP no API key` means the key is not in the config file. A provider you do
not use will show SKIP or FAIL, and that is fine.

## 6. Your first conversation

    private-ai chat

The first lines say which provider and model you are talking to, whether it
is local or cloud, and what the provider says it does with your data. Then
type at the `you>` prompt.

    private-ai chat --provider fireworks        # a different provider for this conversation
    private-ai chat --model glm-5.3-flash       # a different model
    private-ai chat --resume                    # carry on with the latest conversation

Useful commands inside a conversation (`/help` lists them all):

    /provider fireworks      switch provider and keep the conversation
    /model NAME              switch model
    /new                     start a new conversation
    /list, /resume N         find and continue an earlier one
    /memory                  what the assistant remembers about you
    /quit                    leave (Ctrl-D also works)

Things to try:

    you> Remember that I prefer short answers.
    you> Remind me at 5 to call Bob.
    you> What's in the news about heat pumps?
    you> /research How do heat pumps perform below freezing?

When the assistant wants to search the web, read a file or run a command, it
asks first and shows you what would be sent or done. Answer `y` for once, `n`
for no; the question lists the wider answers.

## 7. The web page and the desktop app

    private-ai web             # the same assistant in a browser, until you press Ctrl-C
    private-ai app             # the same page in a window of its own
    private-ai app --install   # add a Private AI icon to your applications

`web` prints a link to open. The page is served only to this machine and loads
nothing from the internet. In the page you can pick the provider and model,
start research, see your schedule, and attach a document or spreadsheet with the
paperclip. Under Projects, conversations on one subject can share a folder of files.

## 8. More to explore

    cd your/project && private-ai code     # work on code, with your approval for each change
    private-ai research "a topic"          # a report with sources
    private-ai agenda                      # your schedule
    private-ai browser                     # sign the assistant's own browser in to sites it should read
    private-ai extension                   # a button for your own browser that sends it the page you are on

Each is described in the [README](README.md).

## What leaves your machine

* **With local Ollama, nothing** goes to a model provider.
* **With a cloud provider**, each message goes to that provider together with
  the conversation so far, what the assistant remembers about you and your
  open schedule. `private-ai providers` shows each provider's own statement
  about retention and training, with a link. private_ai cannot verify those
  statements, so read them.
* **A web search** goes to the search service, and a page you read is fetched
  from its site. You are shown each search query before it is sent.
* **Files and commands** are touched only with your approval, and the question
  says whether the contents would go to a cloud provider.

Everything the assistant keeps is in `~/.local/share/private_ai/`. Read, edit
or delete it whenever you like.

## If something goes wrong

* **"is a cloud model, but 'ollama' is the provider for models that run on
  this machine".** Ollama can hold "cloud" models (names ending in `:cloud`)
  that it relays to ollama.com. private_ai refuses to treat those as local.
  Use `--provider ollama_cloud` with the model's name without `:cloud`.
* **`ollama` shows "0 models available".** No local model has been pulled. Run
  `ollama pull MODEL`, or use a cloud provider.
* **"config.toml is readable by other users".** Run the `chmod 600` line from
  step 4.
* **The desktop icon cannot find a key that works in the terminal.** The key
  is only in your shell's environment. Put it in the config file.
* **A provider's default model is refused or missing.** List what your account
  can use with `private-ai check NAME`, then set `model = "..."` under
  `[providers.NAME]`, or pass `--model`.
* **After `git pull`**, the desktop app restarts itself within seconds, or when
  what it is doing has finished. If it seems to be the old version still, run
  `private-ai app --restart`.
