"""Command line: chat with the agent in the terminal or a local web page, list providers, run connectivity checks."""

from __future__ import annotations

import argparse
import sys
import time

from private_ai import approvals, research, search
from private_ai.client import ProviderError, chat, local_models, retention_line
from private_ai.providers import Provider, config_path, config_warnings, default_provider_name, load_providers

PING = [{"role": "user", "content": "Reply with the single word: pong"}]


def check(provider: Provider, model: str | None, timeout: float) -> bool:
    """Two-step check: list models (reachability + auth), then one tiny chat."""
    where = "local" if provider.is_local else "cloud"
    print(f"{provider.name} ({where}) {provider.base_url}")
    if provider.needs_key and not provider.api_key:
        print(f"  SKIP  no API key: set {provider.key_env} or api_key in {config_path()}")
        return False

    model = model or provider.model
    try:
        models = local_models(provider, timeout)
        print(f"  ok    reachable, {len(models)} models available")
        if not model and models:
            model = models[0]
    except ProviderError as e:
        # Some endpoints don't offer a model list; the chat below still decides.
        print(f"  warn  model list failed: {e}")
    if not model:
        print("  FAIL  no model to test with; pass --model or set one in the config")
        return False
    retention = retention_line(provider, model, timeout)
    if retention:
        print(f"  info  {retention}")

    try:
        start = time.monotonic()
        # Generous limit: reasoning models spend tokens before the visible reply.
        msg = chat(provider, PING, model=model, max_tokens=256, timeout=timeout)
        elapsed = time.monotonic() - start
    except ProviderError as e:
        print(f"  FAIL  chat with {model}: {e}")
        return False
    reply = (msg.get("content") or "").strip() or "(empty reply)"
    print(f"  ok    chat with {model} in {elapsed:.1f}s: {reply[:60]!r}")
    return True


def run_research(providers: dict[str, Provider], args) -> int:
    from private_ai.agent import pick_model, ready
    from private_ai.store import Store

    store = Store()
    jobs = store.list_research()
    chosen = args.show or args.plan or args.retry
    job = None
    if chosen:
        job = jobs[int(chosen) - 1] if chosen.isdigit() and 0 < int(chosen) <= len(jobs) else None
        job = job or next((j for j in jobs if j["id"] == chosen), None)
        if not job:
            print("error: no such research; see --list", file=sys.stderr)
            return 1
    if args.show:
        print(job["report"] or f"(no report: {job.get('error') or research.status(job, store)})")
        return 0
    if args.plan:
        print(job.get("outline") or "(no plan was written)")
        return 0
    if args.retry and (job["report"] or not job.get("gathered")):
        print("error: only research that finished reading but has no report can be retried", file=sys.stderr)
        return 1
    if args.retry and store.research_claimed(job["id"]):
        print("error: that research is still being worked on", file=sys.stderr)
        return 1
    if args.list or not (args.topic or job):
        print("\n".join(f"{n:>2}. {research.summary_line(j, store)}" for n, j in enumerate(jobs, 1)) or "No research yet.")
        return 0
    try:
        provider = ready(providers[args.provider or default_provider_name()])
        model = pick_model(provider, args.model)
        backend = search.current()
    except (KeyError, ValueError, ProviderError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(f"{provider.name} ({'local' if provider.is_local else 'cloud'}) · {model}")
    if not job:
        print(research.describe(backend, args.searches, args.pages) + "\n")
    runner = research.Research(
        provider, model, store, backend, lambda m: print(f"  [{m}]", file=sys.stderr), searches=args.searches, pages=args.pages
    )
    try:
        job = runner.run(job["topic"] if job else args.topic, job)
    except KeyboardInterrupt:
        print("\n(stopped; what was gathered is saved)", file=sys.stderr)
        return 130
    if job["status"] != "done":
        print(f"error: {job.get('error') or job['status']}", file=sys.stderr)
        return 1
    print("\n" + job["report"])
    print(f"\nSaved in {store.research / (job['id'] + '.json')}", file=sys.stderr)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="private-ai", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p_chat = sub.add_parser("chat", help="talk to the agent in this terminal")
    p_chat.add_argument("--provider", help="provider to use (default: default_provider in config, else local ollama)")
    p_chat.add_argument("--model", help="model to use (overrides config)")
    p_chat.add_argument(
        "--resume", nargs="?", const="latest", metavar="ID", help="continue the latest conversation, or the one with this id"
    )
    p_code = sub.add_parser("code", help="work on the code in the current project, in this terminal")
    p_code.add_argument("--provider", help="provider to use (default: default_provider in config, else local ollama)")
    p_code.add_argument("--model", help="model to use (overrides config)")
    p_code.add_argument(
        "--resume", nargs="?", const="latest", metavar="ID", help="continue the latest conversation, or the one with this id"
    )
    p_code.add_argument(
        "--read",
        action="append",
        default=[],
        metavar="FOLDER",
        help="a folder outside the project that may be read without asking, such as a library the project uses; "
        "give it again for each folder",
    )
    p_web = sub.add_parser("web", help="serve a web interface on this machine only, until you press Ctrl-C")
    p_web.add_argument("--port", type=int, default=8765, help="port on 127.0.0.1 (default: 8765)")
    p_web.add_argument(
        "--detached-timeout",
        type=float,
        default=0,
        metavar="SECONDS",
        help="stop a reply left running this long with no browser tab watching it (default: 0, no limit)",
    )
    p_app = sub.add_parser(
        "app",
        help="the web interface as a desktop application: open it in a window, with its server in the background",
    )
    p_app.add_argument("--port", type=int, help="port on 127.0.0.1 for the background server (default: 8767)")
    p_app.add_argument(
        "--window",
        choices=("auto", "app", "tab"),
        default="auto",
        help="app: a window of its own, which needs Chrome, Brave, Chromium or Edge; tab: a tab in your usual "
        "browser; auto (the default): app if it can",
    )
    p_app.add_argument(
        "--quit-when-closed",
        action="store_true",
        help="stop the server once no window has been open for a few minutes and nothing is running "
        "(default: it keeps running)",
    )
    p_app.add_argument("--restart", action="store_true", help="stop the server and start it again at once, whatever is running")
    p_app.add_argument("--stop", action="store_true", help="stop the server")
    p_app.add_argument("--status", action="store_true", help="say whether the server is running")
    p_app.add_argument("--serve", action="store_true", help="be the server, in this terminal (what the others start)")
    p_app.add_argument("--install", action="store_true", help="add an icon for this to your applications")
    p_app.add_argument("--login", action="store_true", help="with --install: also start the server when you log in")
    p_app.add_argument("--uninstall", action="store_true", help="remove what --install added")
    p_voice = sub.add_parser(
        "voice", help="serve the agent to a voice front end on this machine: words in, the reply out as events"
    )
    p_voice.add_argument("--port", type=int, default=8766, help="port on 127.0.0.1 (default: 8766)")
    p_voice.add_argument("--provider", help="provider to use (default: default_provider in config, else local ollama)")
    p_voice.add_argument("--model", help="model to use (overrides config)")
    p_voice.add_argument(
        "--token-file",
        metavar="PATH",
        help="file holding the secret the front end must send; made if missing (default: voice.token beside the config file)",
    )
    for p in (p_chat, p_code, p_web, p_app):
        p.add_argument(
            "--trust",
            choices=approvals.TRUST_LEVELS,
            help="what is allowed without asking: ask (nothing; the default), project (reading and changing files "
            "in the project), all (everything, including any command). Default: trust in the config file.",
        )
    sub.add_parser("approvals", help="show the approval rules in force in the current project")
    p_agenda = sub.add_parser("agenda", help="print your schedule: what is overdue, today and the days ahead")
    p_agenda.add_argument("--days", type=int, default=7, help="how many days ahead to show (default: 7)")
    p_agenda.add_argument("--done", metavar="N", help="instead, mark item N as done")
    p_topics = sub.add_parser("topics", help="list what is kept on the subjects of your life, or print one")
    p_topics.add_argument("title", nargs="?", help="the topic to print")
    p_topics.add_argument("--privacy", choices=("any", "local"), help="instead, say which models may see it")
    p_status = sub.add_parser("status", help="how private, safe, available and smart your setup is, and why")
    p_status.add_argument("--provider", help="provider to use (default: default_provider in config, else local ollama)")
    p_status.add_argument("--model", help="model to use (overrides config)")
    p_status.add_argument("--assess", action="store_true", help="first have a model read your notes in privacy.md")
    p_status.add_argument("--json", action="store_true", help="print it as JSON, for another program")
    sub.add_parser("providers", help="show configured providers and search services, and their data policies")
    p_research = sub.add_parser("research", help="research a topic on the web and save a report with sources")
    p_research.add_argument("topic", nargs="?", help="the question to research")
    p_research.add_argument("--list", action="store_true", help="list saved research")
    p_research.add_argument("--show", metavar="N", help="print report N from --list (or its id)")
    p_research.add_argument("--plan", metavar="N", help="print the plan (outline and reasoning) behind report N")
    p_research.add_argument("--retry", metavar="N", help="write the report again for research N whose reading was done")
    p_research.add_argument("--provider", help="provider to use (default: default_provider in config, else local ollama)")
    p_research.add_argument("--model", help="model to use (overrides config)")
    p_research.add_argument("--searches", type=int, default=research.DEFAULT_SEARCHES, help="most searches to send")
    p_research.add_argument("--pages", type=int, default=research.DEFAULT_PAGES, help="most pages to read")
    p_browser = sub.add_parser(
        "browser", help="open the assistant's own browser as a window, to sign in to sites it should be able to read"
    )
    p_browser.add_argument("url", nargs="?", help="a page to open")
    p_browser.add_argument("--read", action="store_true", help="instead, print the page as the assistant would read it")
    p_browser.add_argument(
        "--look", action="store_true", help="instead, print the page as the assistant sees it when using it, with numbers"
    )
    p_extension = sub.add_parser(
        "extension",
        help="set up the browser extension that sends the assistant a page you are looking at in your own browser",
    )
    p_extension.add_argument("--new-key", action="store_true", help="replace the key, so the old one stops working")
    p_extension.add_argument("--list", action="store_true", help="list the pages sent so far")
    p_google = sub.add_parser(
        "google", help="connect your Google account, so the assistant can read (never change) your mail and calendar"
    )
    p_google.add_argument("--disconnect", action="store_true", help="forget the sign-in and ask Google to cancel it")
    p_google.add_argument(
        "--paste", action="store_true", help="sign in with a browser on another computer, for a machine without one"
    )
    p_google.add_argument("--again", action="store_true", help="sign in again, for example with another account")
    p_search = sub.add_parser("search", help="run one web search and print the results (a test of a search service)")
    p_search.add_argument("query")
    p_search.add_argument("--with", dest="backend", metavar="NAME", help="search service to use (default: the one chat uses)")
    p_check = sub.add_parser("check", help="test connectivity to providers")
    p_check.add_argument("names", nargs="*", help="providers to check (default: all)")
    p_check.add_argument("--model", help="model to test with (overrides config)")
    p_check.add_argument("--timeout", type=float, default=60, help="seconds per request")
    args = parser.parse_args(argv)

    try:
        providers = load_providers()
    except (ValueError, OSError) as e:
        print(f"config error: {e}", file=sys.stderr)
        return 2
    for warning in config_warnings():
        print(f"warning: {warning}", file=sys.stderr)

    trust = getattr(args, "trust", None) or approvals.default_trust()
    if trust not in approvals.TRUST_LEVELS:
        print(f"config error: trust must be one of: {', '.join(approvals.TRUST_LEVELS)}", file=sys.stderr)
        return 2

    if args.command in ("chat", "code"):
        from private_ai.terminal import run_chat

        coding = args.command == "code"
        return run_chat(
            providers, args.provider or default_provider_name(), args.model, args.resume, coding, trust,
            getattr(args, "read", []),
        )

    if args.command == "web":
        from private_ai.web import run_web

        return run_web(providers, default_provider_name(), args.port, args.detached_timeout, trust)

    if args.command == "app":
        from private_ai import desktop

        return desktop.run(args, providers, default_provider_name(), trust)

    if args.command == "voice":
        from pathlib import Path

        from private_ai.voice import run_voice

        token_file = Path(args.token_file).expanduser() if args.token_file else None
        return run_voice(providers, args.provider or default_provider_name(), args.model, args.port, token_file)

    if args.command == "agenda":
        from private_ai import schedule
        from private_ai.store import Store

        store = Store()
        try:
            if args.done:
                item = store.schedule.done(args.done)
                print(("Done: " if item.get("done") else "Done. Next: ") + schedule.line(item))
            else:
                store.schedule.items()  # a file that cannot be read is an error here, not a line of the agenda
                print(schedule.agenda_text(store.schedule, days=max(args.days, 0)))
        except schedule.ScheduleError as e:
            print(f"error: {e}", file=sys.stderr)
            return 1
        return 0

    if args.command == "topics":
        from private_ai.store import Store

        notes = Store().notes
        if not args.title:
            for t in notes.all():
                print(f"{t.title}{' [local]' if t.local else ''}, {t.fields.get('updated', '')}: {t.summary}")
            print(f"The files are in {notes.topics}")
            return 0
        topic = notes.find(args.title)
        if not topic:
            print("error: there is no topic with that title", file=sys.stderr)
            return 1
        print(notes.set_privacy(topic.title, args.privacy).path if args.privacy else topic.path.read_text(encoding="utf-8"))
        return 0

    if args.command == "approvals":
        policy = approvals.Policy(approvals.find_project(), local=True, trust=trust)
        print(f"project: {policy.project}\ntrust:   {policy.trust}\nrules:   {policy.path}")
        print("\n".join(f"  {r.describe()}" for r in policy.rules() if r.source == "file") or "  (no saved rules)")
        if policy.problem:
            print(f"warning: {policy.problem}", file=sys.stderr)
        return 0

    if args.command == "status":
        import json

        from private_ai import assessment, assessor
        from private_ai.agent import pick_model, ready
        from private_ai.store import Store

        name = args.provider or default_provider_name()
        try:
            if name not in providers:
                raise ProviderError(f"unknown provider '{name}'; known: {', '.join(providers)}")
            provider = ready(providers[name])
            model = args.model or provider.model or pick_model(provider, None)
        except ProviderError as e:
            print(f"error: {e}", file=sys.stderr)
            return 1
        store = Store()
        if args.assess:
            if not assessor.notes_path(store).exists():
                assessor.write_notes(store, assessor.TEMPLATE)
            try:
                assessor.run_now(assessment.assess(provider, model, store, trust, with_ai=False), store, provider, model, providers)
            except (assessor.AssessorError, ValueError) as e:
                print(f"error: {e}", file=sys.stderr)
                return 1
        found = assessment.assess(provider, model, store, trust)
        print(json.dumps(found, indent=1, ensure_ascii=False) if args.json else assessment.report(found))
        return 0

    if args.command == "providers":
        for p in providers.values():
            key = "not needed" if not p.needs_key else ("set" if p.api_key else f"missing ({p.key_env})")
            kind = f"  ({p.type})" if p.type not in (None, p.name) else ""
            print(f"{p.name}{kind}\n  url:    {p.base_url}\n  key:    {key}\n  model:  {p.model or '(first listed)'}")
            if p.retention:
                print(f"  limit:  data retention '{p.retention}' at most; nothing is sent while AWS reports more")
            retention = retention_line(p) if p.api_key else ""
            if retention:
                print(f"  now:    {retention}")
            if p.policy_note:
                print(f"  policy: {p.policy_note}")
            if p.policy_url:
                print(f"          {p.policy_url}")
        using = search.default_backend_name()
        print("\nweb search")
        for s in search.load_backends().values():
            key = "not needed" if not s.key_env else ("set" if s.api_key else f"missing ({s.key_env})")
            print(f"{s.name}{'  (default)' if s.name == using else ''}\n  url:    {s.base_url}\n  key:    {key}")
            print(f"  policy: {s.policy_note}\n          {s.policy_url}")
        return 0

    if args.command == "research":
        return run_research(providers, args)

    if args.command == "browser":
        from private_ai import browser

        try:
            if args.read:
                if not args.url:
                    parser.error("--read needs the address of a page")
                final_url, title, text = browser.read_page(args.url)
                print(f"{title}\n{final_url}\n\n{text}")
                return 0
            if args.look:
                found = browser.shared()
                if not args.url or not found:
                    parser.error("--look needs the address of a page, and Firefox")
                view = found.open("look", args.url)
                print(f"{view.title}\n{view.url}\n\n{view.text}")
                return 0
            program = browser.firefox_program()
            print(f"Profile: {browser.profile_dir(program)}")
            print("Sign in to the sites the assistant should be able to read, then close the window.")
            print("It cannot read with this browser while the window is open.")
            return browser.open_window(args.url)
        except browser.FetchError as e:
            print(f"error: {e}", file=sys.stderr)
            return 1
    if args.command == "extension":
        from pathlib import Path

        from private_ai.store import Store

        store = Store()
        if args.list:
            for c in store.list_captures():
                print(f"{c['date']}  {c['chars']:>7}  {c['title'] or c['url'] or '(no title)'}\n{'':18}{c['path']}")
            return 0
        key = store.capture_key(create=True, new=args.new_key)
        folder = Path(__file__).with_name("extension")
        print(
            "The private_ai button for your own browser. It sends the assistant the page you are looking at,\n"
            "as text, when you press it and at no other time. It never clicks, types or posts.\n\n"
            f"1. Load the extension from this folder:\n     {folder}\n"
            "   Chrome or Chromium: open chrome://extensions, turn on Developer mode, press Load unpacked.\n"
            "   Firefox: open about:debugging#/runtime/this-firefox, press Load Temporary Add-on, choose\n"
            "   manifest.json. Firefox forgets it when it closes, so Chrome or Chromium is less trouble.\n"
            "2. Press its button (pin it from the puzzle-piece menu) and paste this key:\n"
            f"     {key}\n"
            "3. Keep private_ai running: `private-ai app` or `private-ai web`.\n\n"
            "Then, on any page: press the button, send the page or the text you selected, and ask the\n"
            "assistant about it.\n"
            f"Pages sent are kept as text files in {store.captures}"
        )
        return 0
    if args.command == "google":
        from private_ai import google

        try:
            if args.disconnect:
                print("Disconnected." if google.disconnect() else "No Google account was connected.")
                return 0
            connected = google.account()
            if connected and not args.again:
                print(f"Connected: {connected} (mail and calendar, reading only)")
                print("To sign in again: private-ai google --again. To stop: private-ai google --disconnect")
                return 0
            print(f"Connected: {google.connect(paste=input if args.paste else None)} (mail and calendar, reading only)")
            print("Start private-ai again for the assistant to have it.")
            return 0
        except ProviderError as e:
            print(f"error: {e}", file=sys.stderr)
            return 1
        except KeyboardInterrupt:
            print("\nNot connected.", file=sys.stderr)
            return 1
    if args.command == "search":
        try:
            backend = search.select(args.backend) if args.backend else search.current()
            results = search.search(backend, args.query)
        except (ValueError, ProviderError) as e:
            print(f"error: {e}", file=sys.stderr)
            return 1
        print(f"{backend.name}: {len(results)} results")
        for r in results:
            print(f"\n{r['title']}  {r['date']}\n  {r['url']}\n  {r['snippet'][:200]}")
        return 0

    unknown = [n for n in args.names if n not in providers]
    if unknown:
        print(f"unknown provider(s): {', '.join(unknown)}; known: {', '.join(providers)}", file=sys.stderr)
        return 2
    selected = args.names or list(providers)
    results = {name: check(providers[name], args.model, args.timeout) for name in selected}
    passed = sum(results.values())
    print(f"\n{passed}/{len(results)} providers passed")
    return 0 if passed == len(results) else 1
