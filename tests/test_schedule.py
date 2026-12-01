"""The schedule: its file, its tools, what the model is told, and the web page's part."""

import json
import tempfile
import threading
import unittest
from datetime import datetime
from http.server import HTTPServer
from pathlib import Path

from private_ai import schedule
from private_ai.agent import Agent
from private_ai.providers import Provider
from private_ai.schedule import Schedule, ScheduleError, agenda_text, line, parse_remind, parse_when
from private_ai.store import Store
from private_ai.tools import VOICE_TOOLS, Toolbox
from tests.test_agent import FakeModel, FakeUI
from tests.test_web import WebTest

NOW = datetime(2026, 12, 1, 10, 0)  # a Tuesday


class ScheduleTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "schedule.json"
        self.s = Schedule(self.path)

    def add(self, title, kind="task", when="", **more):
        return self.s.add(title, kind, when, now=NOW, **more)

    def titles(self, entries):
        return [e["item"]["title"] for e in entries]

    # ---- reading dates ----

    def test_dates_and_times_are_read_in_the_forms_a_model_writes(self):
        self.assertEqual(parse_when("2026-12-03", NOW), "2026-12-03")
        self.assertEqual(parse_when("2026-12-03 14:00", NOW), "2026-12-03T14:00")
        self.assertEqual(parse_when("2026-12-03T14:00:00", NOW), "2026-12-03T14:00")
        self.assertEqual(parse_when("2026-12-3, 2:30 pm", NOW), "2026-12-03T14:30")
        self.assertEqual(parse_when("today", NOW), "2026-12-01")
        self.assertEqual(parse_when("Tomorrow at 9am", NOW), "2026-12-02T09:00")
        self.assertEqual(parse_when("12am", NOW), "2026-12-01T00:00")
        self.assertEqual(parse_when("", NOW), "")
        self.assertEqual(parse_when("none", NOW), "")

    def test_a_date_that_cannot_be_read_is_refused_not_guessed(self):
        for bad in ("next thursday", "2026-13-01", "2026-12-03 25:00", "13pm", "soon"):
            with self.assertRaises(ScheduleError, msg=bad):
                parse_when(bad, NOW)

    def test_reminder_times(self):
        self.assertEqual(parse_remind("30 minutes"), 30)
        self.assertEqual(parse_remind("2 hours before"), 120)
        self.assertEqual(parse_remind("1 day"), 1440)
        self.assertEqual(parse_remind("0"), 0)
        self.assertIsNone(parse_remind("none"))
        with self.assertRaises(ScheduleError):
            parse_remind("a while")

    # ---- the file ----

    def test_items_are_kept_in_a_private_file_and_numbered(self):
        first, second = self.add("Buy milk"), self.add("Dentist", "event", "2026-12-03 14:00", end="15:00")
        self.assertEqual((first["id"], second["id"]), (1, 2))
        self.assertEqual(self.path.stat().st_mode & 0o777, 0o600)
        again = Schedule(self.path).get("#2")
        self.assertEqual((again["when"], again["end"], again["remind"]), ("2026-12-03T14:00", "2026-12-03T15:00", 15))
        self.s.remove(2)
        self.assertEqual(self.add("Later")["id"], 3)  # a number is never used twice

    def test_a_damaged_file_is_reported_and_left_alone(self):
        self.path.write_text("{not json")
        with self.assertRaises(ScheduleError):
            self.add("Buy milk")
        self.assertEqual(self.path.read_text(), "{not json")
        self.assertIn("cannot be read", agenda_text(self.s, NOW))

    def test_what_makes_no_sense_is_refused(self):
        for bad in (
            dict(title="Meeting", kind="event"),  # an event with no date
            dict(title="  ", kind="task"),
            dict(title="X", kind="party"),
            dict(title="X", kind="event", when="2026-12-03 14:00", end="2026-12-03 13:00"),
            dict(title="X", kind="event", when="2026-12-03", end="15:00"),
            dict(title="X", kind="task", repeat="weekly"),
            dict(title="X", kind="task", when="2026-12-03", repeat="fortnightly"),
        ):
            with self.assertRaises(ScheduleError, msg=bad):
                self.s.add(now=NOW, **bad)
        self.assertEqual(self.s.items(), [])
        with self.assertRaises(ScheduleError):
            self.s.done(7)

    # ---- the agenda ----

    def test_agenda_sorts_into_overdue_today_upcoming_and_undated(self):
        self.add("Renew passport", when="2026-11-28")
        self.add("Call Bob", when="2026-12-01 09:00")  # earlier today: overdue
        self.add("Water plants", when="today")
        self.add("Lunch", "event", "2026-12-01 12:30")
        self.add("Dentist", "event", "2026-12-03 14:00")
        self.add("Far off", "event", "2027-03-01")
        self.add("Buy milk")
        self.add("Last week", "event", "2026-11-24 10:00")
        found = self.s.agenda(NOW)
        self.assertEqual(self.titles(found["overdue"]), ["Renew passport", "Call Bob"])
        self.assertEqual(self.titles(found["today"]), ["Water plants", "Lunch"])
        self.assertEqual(self.titles(found["upcoming"]), ["Dentist"])
        self.assertEqual(self.titles(found["undated"]), ["Buy milk"])
        text = agenda_text(self.s, NOW)
        self.assertIn("Overdue:\n- #1 [task] Renew passport — Sat Nov 28", text)
        self.assertIn("Today, Tuesday December 1:", text)
        self.assertIn("#5 [event] Dentist — Thu Dec 3, 14:00", text)
        self.assertNotIn("Far off", text)
        self.assertEqual(agenda_text(Schedule(self.path.with_name("none.json")), NOW), "(nothing is scheduled)")

    def test_an_event_lasting_several_days_shows_while_it_is_going_on(self):
        self.add("Trip", "event", "2026-11-30", end="2026-12-02")
        self.assertEqual(self.titles(self.s.agenda(NOW)["today"]), ["Trip"])
        self.assertEqual(self.s.agenda(datetime(2026, 12, 3, 8, 0))["today"], [])

    def test_a_repeating_event_is_listed_once_for_today_and_once_after(self):
        self.add("Stand-up", "event", "2026-11-02 09:30", repeat="weekdays")
        found = self.s.agenda(NOW)
        self.assertEqual([e["at"] for e in found["today"]], ["2026-12-01T09:30"])
        self.assertEqual([e["at"] for e in found["upcoming"]], ["2026-12-02T09:30"])
        saturday = self.s.agenda(datetime(2026, 12, 5, 8, 0))
        self.assertEqual((saturday["today"], [e["at"] for e in saturday["upcoming"]]), ([], ["2026-12-07T09:30"]))

    def test_monthly_and_yearly_keep_their_day_where_the_month_has_it(self):
        self.add("Rent", "event", "2026-01-31", repeat="monthly")
        self.add("Leap day", "event", "2024-02-29", repeat="yearly")
        days = [e["at"] for e in self.s.find("2027-02-01", "2027-03-31", now=NOW)]
        self.assertEqual(days, ["2027-02-28", "2027-02-28", "2027-03-31"])

    # ---- done, changed, listed ----

    def test_done_closes_a_task_and_undo_opens_it(self):
        self.add("Buy milk")
        self.assertTrue(self.s.done(1, now=NOW)["done"])
        self.assertEqual(self.s.agenda(NOW)["undated"], [])
        self.assertEqual(self.titles(self.s.find(include_done=True, now=NOW)), ["Buy milk"])
        self.assertIsNone(self.s.done(1, undo=True)["done"])
        self.assertEqual(self.titles(self.s.agenda(NOW)["undated"]), ["Buy milk"])

    def test_done_moves_a_repeating_task_to_its_next_date(self):
        self.add("Water plants", when="2026-11-17", repeat="weekly")  # two weeks behind
        item = self.s.done(1, now=NOW)
        self.assertEqual((item["when"], item["done"]), ("2026-12-08", None))  # today's is the one done
        self.assertEqual(self.s.done(1, undo=True)["when"], "2026-11-17")
        self.add("Pills", when="2026-12-01 20:00", repeat="daily")
        self.assertEqual(self.s.done(2, now=NOW)["when"], "2026-12-02T20:00")  # done early: tonight's is done

    def test_change_moves_an_item_and_keeps_how_long_it_lasts(self):
        self.add("Dentist", "event", "2026-12-03 14:00", end="15:30", notes="Bring the form")
        item = self.s.change(1, when="2026-12-04 10:00", now=NOW)
        self.assertEqual((item["when"], item["end"], item["notes"]), ("2026-12-04T10:00", "2026-12-04T11:30", "Bring the form"))
        item = self.s.change(1, title="Dentist (Dr. Wu)", notes="none", remind="1 hour", end="", now=NOW)
        self.assertEqual((item["title"], item["notes"], item["remind"], item["end"]), ("Dentist (Dr. Wu)", "", 60, "2026-12-04T11:30"))
        with self.assertRaises(ScheduleError):
            self.s.change(1, when="none", now=NOW)  # an event must keep a date
        self.assertEqual(self.s.get(1)["when"], "2026-12-04T10:00")
        self.add("Call Bob", when="2026-12-02")
        self.assertEqual(self.s.change(2, when="none", now=NOW)["when"], "")

    def test_find_by_dates_words_and_everything_open(self):
        self.add("Dentist", "event", "2026-12-03 14:00")
        self.add("Call the dentist about the bill", when="2026-12-10")
        self.add("Old meeting", "event", "2026-11-20 10:00")
        self.add("Buy milk")
        self.assertEqual(self.titles(self.s.find(now=NOW)), ["Dentist", "Call the dentist about the bill", "Buy milk"])
        self.assertEqual(self.titles(self.s.find(text="dentist bill", now=NOW)), ["Call the dentist about the bill"])
        self.assertEqual(self.titles(self.s.find("2026-11-01", "2026-11-30", now=NOW)), ["Old meeting"])
        self.assertEqual(self.titles(self.s.find(end="2026-12-05", now=NOW)), ["Dentist"])

    # ---- reminders ----

    def test_a_reminder_comes_due_before_the_start_and_stays_until_acknowledged(self):
        self.add("Dentist", "event", "2026-12-01 14:00")
        self.add("Call Bob", when="2026-12-01 17:00", remind="0")
        self.add("Quiet", "event", "2026-12-01 14:00", remind="none")
        self.assertEqual(self.s.due_reminders(NOW), [])
        self.assertEqual(self.s.due_reminders(datetime(2026, 12, 1, 13, 44)), [])
        due = self.s.due_reminders(datetime(2026, 12, 1, 13, 45))
        self.assertEqual(self.titles(due), ["Dentist"])
        self.assertEqual(self.titles(self.s.due_reminders(datetime(2026, 12, 1, 13, 50))), ["Dentist"])
        self.s.acknowledge(1, due[0]["at"])
        self.assertEqual(self.s.due_reminders(datetime(2026, 12, 1, 13, 50)), [])
        self.assertEqual(self.titles(self.s.due_reminders(datetime(2026, 12, 1, 17, 0))), ["Call Bob"])

    def test_no_reminder_for_an_event_that_is_over_or_a_task_that_is_done(self):
        self.add("Dentist", "event", "2026-12-01 14:00")
        self.add("Call Bob", when="2026-12-01 17:00")
        self.assertEqual(self.titles(self.s.due_reminders(datetime(2026, 12, 2, 9, 0))), ["Call Bob"])  # still to do
        self.s.done(2)
        self.assertEqual(self.s.due_reminders(datetime(2026, 12, 2, 9, 0)), [])

    def test_no_reminder_for_what_the_user_has_only_just_said(self):
        self.add("Meeting in ten minutes", "event", "2026-12-01 10:10")
        self.add("Due today", when="2026-12-01")
        self.assertEqual(self.s.due_reminders(NOW), [])
        self.s.change(1, when="2026-12-01 16:00", now=NOW)  # moved: reminded again when the time comes
        self.assertEqual(self.titles(self.s.due_reminders(datetime(2026, 12, 1, 15, 50))), ["Meeting in ten minutes"])

    def test_each_time_a_repeating_event_comes_round_it_is_reminded_of(self):
        self.add("Stand-up", "event", "2026-11-02 09:30", repeat="weekdays")
        wednesday = self.s.due_reminders(datetime(2026, 12, 2, 9, 20))
        self.assertEqual([e["at"] for e in wednesday], ["2026-12-02T09:30"])
        self.s.acknowledge(1, wednesday[0]["at"])
        self.assertEqual(self.s.due_reminders(datetime(2026, 12, 2, 9, 25)), [])
        self.assertEqual([e["at"] for e in self.s.due_reminders(datetime(2026, 12, 3, 9, 20))], ["2026-12-03T09:30"])

    def test_a_line_says_what_an_item_is(self):
        item = self.add("Stand-up", "event", "2026-12-07 09:30", end="09:45", repeat="weekdays", notes="Room 4")
        self.assertEqual(line(item, NOW), "#1 [event] Stand-up — Mon Dec 7, 09:30–09:45 (repeats weekdays) · Room 4")
        later = {"item": item, "at": "2026-12-08T09:30"}
        self.assertEqual(line(later, NOW), "#1 [event] Stand-up — Tue Dec 8, 09:30–09:45 (repeats weekdays) · Room 4")
        self.assertIn("Fri Jan 1 2027", line(self.add("New year", "event", "2027-01-01"), NOW))
        self.assertTrue(schedule.calendar_line(NOW, 3).startswith("Tue Dec 1 (today), Wed Dec 2 (tomorrow), Thu Dec 3"))


class ScheduleToolTest(unittest.TestCase):
    """The tools as the model calls them."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.store = Store(Path(tmp.name) / "data")
        self.ui = FakeUI()
        self.box = Toolbox(self.store, self.ui, Provider(name="cloudy", base_url="https://example.invalid/v1"))

    def call(self, name, **args):
        return self.box.run(name, json.dumps(args))

    def test_add_list_change_done_and_remove_without_a_question(self):
        added = self.call("schedule_add", title="Dentist", kind="event", when="2031-05-06 14:00", end="15:00", notes="Dr. Wu")
        self.assertIn("Added: #1 [event] Dentist — Tue May 6 2031, 14:00–15:00 · Dr. Wu", added)
        self.call("schedule_add", title="Buy milk", kind="task")
        listed = self.call("schedule_list")
        self.assertIn("#1 [event] Dentist", listed)
        self.assertIn("#2 [task] Buy milk — no date", listed)
        self.assertIn("Wed May 7 2031, 10:00–11:00", self.call("schedule_change", id="1", when="2031-05-07 10:00"))
        self.assertIn("Marked done: #2", self.call("schedule_done", id="#2"))
        self.assertNotIn("Buy milk", self.call("schedule_list"))
        self.assertIn("Buy milk", self.call("schedule_list", done="yes"))
        self.assertIn("Open again", self.call("schedule_done", id="2", undo="yes"))
        self.assertIn("Removed: #1", self.call("schedule_remove", id=1))
        self.assertEqual([i["title"] for i in self.store.schedule.items()], ["Buy milk"])
        self.assertEqual(self.ui.questions, [])
        self.assertTrue(any(n.startswith("added to the schedule: #1") for n in self.ui.notices))
        self.assertTrue(any(n.startswith("removed from the schedule: #1") for n in self.ui.notices))

    def test_mistakes_go_back_to_the_model_as_errors(self):
        self.assertIn("Error: 'next friday' is not a date", self.call("schedule_add", title="X", kind="task", when="next friday"))
        self.assertIn("Error: there is no item 9", self.call("schedule_done", id="9"))
        self.assertIn("Error: an event needs a date", self.call("schedule_add", title="X", kind="event"))
        self.assertIn("Error: cannot change: colour", self.call("schedule_change", id="1", colour="red"))
        self.assertEqual(self.store.schedule.items(), [])

    def test_a_repeating_task_done_says_when_it_is_next(self):
        self.call("schedule_add", title="Water plants", kind="task", when="2031-05-06", repeat="weekly")
        self.assertIn("It repeats, so it is now: #1 [task] Water plants", self.call("schedule_done", id="1"))

    def test_the_schedule_file_cannot_be_written_with_the_file_tools(self):
        self.ui.answers = ["y"]
        result = self.call("write_file", path=str(self.store.schedule.path), content="{}")
        self.assertIn("cannot be written", result)

    def test_voice_conversations_have_the_schedule_tools(self):
        box = Toolbox(self.store, self.ui, Provider(name="cloudy", base_url="https://example.invalid/v1"), voice=True)
        names = {t["function"]["name"] for t in box.tools}
        self.assertLessEqual({"schedule_add", "schedule_list", "schedule_done", "schedule_change", "schedule_remove"}, names)
        self.assertEqual(names, set(VOICE_TOOLS))


class ScheduleAgentTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = HTTPServer(("127.0.0.1", 0), FakeModel)
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()
        cls.provider = Provider(name="fake", base_url=f"http://127.0.0.1:{cls.server.server_port}/v1")

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.store = Store(Path(tmp.name) / "data")
        FakeModel.script, FakeModel.requests = [], []
        FakeModel.side_replies, FakeModel.side_requests = [], []

    def test_the_model_adds_to_the_schedule_and_every_later_conversation_sees_it(self):
        FakeModel.script = [("schedule_add", {"title": "Dentist", "kind": "event", "when": "2031-05-06 14:00"}), "Added.", "ok", "ok", "ok"]
        Agent(self.provider, "m", self.store, FakeUI()).send("dentist on the 6th of May 2031 at 2")
        first = FakeModel.requests[0]["messages"][0]["content"]
        self.assertIn("The user's schedule:\n(nothing is scheduled)", first)
        self.assertIn("(today)", first)
        self.assertIn("schedule_add", {t["function"]["name"] for t in FakeModel.requests[0]["tools"]})
        self.store.schedule.add("Buy milk")
        for kind in ({}, {"coding": True}, {"voice": True}):
            Agent(self.provider, "m", self.store, FakeUI(), **kind).send("hello")
            prompt = FakeModel.requests[-1]["messages"][0]["content"]
            self.assertIn("To do, with no date:\n- #2 [task] Buy milk — no date", prompt, kind)
            self.assertEqual("never read\n  out an item's number" in prompt, bool(kind.get("voice")), kind)


class ScheduleWebTest(unittest.TestCase):
    # The web tests' server and helpers, without running their tests a second time.
    setUpClass = classmethod(WebTest.setUpClass.__func__)
    tearDownClass = classmethod(WebTest.tearDownClass.__func__)
    setUp, request, get_json = WebTest.setUp, WebTest.request, WebTest.get_json

    def test_the_page_shows_the_schedule_and_marks_things_done(self):
        self.store.schedule.add("Renew passport", "task", "2020-01-01")
        self.store.schedule.add("Buy milk")
        self.store.schedule.add("Dentist", "event", "2031-05-06 14:00")
        status, data = self.get_json("/api/schedule")
        self.assertEqual(status, 200)
        self.assertEqual([(s["key"], [i["title"] for i in s["items"]]) for s in data["sections"]],
                         [("overdue", ["Renew passport"]), ("undated", ["Buy milk"])])
        self.assertEqual(data["sections"][0]["items"][0]["when"], "Wed Jan 1 2020")
        status, data = self.get_json("/api/schedule/done", method="POST", body={"id": 2})
        self.assertEqual([s["key"] for s in data["sections"]], ["overdue"])
        status, data = self.get_json("/api/schedule/remove", method="POST", body={"id": 1})
        self.assertEqual(data["sections"], [])
        self.assertEqual([i["title"] for i in self.store.schedule.items()], ["Buy milk", "Dentist"])
        status, data = self.get_json("/api/schedule/done", method="POST", body={"id": 99})
        self.assertEqual(status, 400)
        self.assertEqual(self.request("/api/schedule", auth=False)[0], 403)

    def test_a_reminder_stays_on_the_page_until_it_is_dismissed(self):
        self.store.schedule.add("Call Bob", "task", "2020-01-01 17:00", now=datetime(2019, 12, 31, 9, 0))
        _, data = self.get_json("/api/schedule")
        self.assertEqual([(r["title"], r["at"]) for r in data["reminders"]], [("Call Bob", "2020-01-01T17:00")])
        _, again = self.get_json("/api/schedule")
        self.assertEqual(len(again["reminders"]), 1)
        _, data = self.get_json("/api/schedule/seen", method="POST", body={"id": 1, "at": "2020-01-01T17:00"})
        self.assertEqual(data["reminders"], [])
        self.assertEqual([s["key"] for s in data["sections"]], ["overdue"])  # dismissed, not done

    def test_a_schedule_file_that_cannot_be_read_is_said_so(self):
        self.store.schedule.path.write_text("[]")
        _, data = self.get_json("/api/schedule")
        self.assertIn("cannot be read", data["problem"])


del WebTest  # so that its own tests are not run a second time from this module


if __name__ == "__main__":
    unittest.main()
