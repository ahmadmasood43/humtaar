"""A stand-in for Claude that answers from scripts. Tests never call the real API."""

import re

from humtaar import llm


def window_of(prompt: str) -> tuple[int, int]:
    nums = [int(n) for n in re.findall(r"^\[u(\d+)\]", prompt, re.MULTILINE)]
    return min(nums), max(nums)


def title_of(prompt: str) -> str:
    return re.search(r'<item title="([^"]*)"', prompt).group(1)


def segment(first, last, topic="topic", project="", confidence="low", work=""):
    return {"first_unit": first, "last_unit": last, "topic": topic, "summary": f"About {topic}.",
            "project": project, "project_confidence": confidence, "work_name": work}


def claim(unit, quote, type_="decision", text=None, confidence="high", asserted_by="user", scope="project"):
    return {"type": type_, "scope": scope, "text": text or quote, "asserted_by": asserted_by,
            "unit": unit, "quote": quote, "confidence": confidence}


class FakeClaude:
    """scripts: title -> function(first, last, prompt) -> {"segments": [...], "claims": [...]}"""

    def __init__(self, scripts=None):
        self.scripts = scripts or {}
        self.prompts: list[str] = []
        self.batches: dict[str, list[llm.Request]] = {}
        self.ended: set[str] = set()

    def answer(self, request: llm.Request) -> llm.Result:
        self.prompts.append(request.prompt)
        first, last = window_of(request.prompt)
        script = self.scripts.get(title_of(request.prompt))
        data = script(first, last, request.prompt) if script else {"segments": [segment(first, last)], "claims": []}
        return llm.Result(request.custom_id, data, input_tokens=1000, output_tokens=100)

    def complete(self, request):
        return self.answer(request)

    def submit_batch(self, requests):
        batch_id = f"batch-{len(self.batches) + 1}"
        self.batches[batch_id] = requests
        return batch_id

    def batch_ended(self, batch_id):
        return batch_id in self.ended

    def batch_results(self, batch_id):
        for r in self.batches[batch_id]:
            yield self.answer(r)


def storage_chat(first, last, prompt):
    """Scripted answer for the demo Claude conversation "Trailhead: simplify storage"."""
    project = "Trailhead" if "- Trailhead" in prompt else ""
    return {
        "segments": [segment(first, last, "Trailhead storage", project, "high" if project else "low",
                             "Trailhead app")],
        "claims": [c for c in [
            claim(0, "I've decided to drop Postgres", text="Trailhead drops Postgres."),
            claim(0, "I’ll use SQLite with Litestream   backups", text="Trailhead uses SQLite with Litestream."),
            claim(2, "promised my friend Bilal a demo by November 30", "commitment",
                  "Demo for Bilal by 2026-11-30."),
            claim(1, "We will use MongoDB for everything", text="Uses MongoDB."),  # invented
            claim(0, "Two open questions stand out", "open_question",  # wrong unit number
                  "Offline maps and login method are undecided.", confidence="medium",
                  asserted_by="assistant_unconfirmed"),
        ] if first <= c["unit"] <= last or c["type"] == "open_question"],
    }


def backend_chat(first, last, prompt):
    return {"segments": [segment(first, last, "backend stack", work="Trailhead app")],
            "claims": [claim(first, "Should I use Postgres or SQLite", "open_question",
                             "Postgres or SQLite?", confidence="low")]}


DEMO_SCRIPTS = {"Trailhead: simplify storage": storage_chat, "Trailhead backend stack": backend_chat}
