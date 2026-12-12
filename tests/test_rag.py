"""Test the LLM client, the RAG pipeline, its metrics, the vault, the bible, consistency, tuning and the CLI."""

import contextlib
import http.server
import io
import json
import shutil
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

from minirag import consistency
from minirag import finetune
from minirag import vault
from minirag.bible import CharacterBible
from minirag.castmap import cluster
from minirag.castmap import project
from minirag.cli import main
from minirag.demo import benchmark as demo_benchmark
from minirag.demo import write_demo
from minirag.embedders import HashingEmbedder
from minirag.factory import make_embedder
from minirag.llm import LlmError
from minirag.llm import OpenAiChat
from minirag.llm import ScriptedChat
from minirag.rag import NO_ANSWER
from minirag.rag import Passage
from minirag.rag import RagPipeline
from minirag.rag import build_messages
from minirag.rag import extract_json
from minirag.rag import parse_citations
from minirag.ragmetrics import citation_validity
from minirag.ragmetrics import faithfulness
from minirag.ragmetrics import format_scores
from minirag.ragmetrics import score_answer
from minirag.tuning import best
from minirag.tuning import format_table
from minirag.tuning import sweep


class _Handler(http.server.BaseHTTPRequestHandler):
    """Play the part of ``mlx_lm.server``: answer chat requests with the question's length."""

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if body["model"] == "broken":
            payload = b'{"unexpected": true}'
        elif body["model"] == "thinking":
            message = {"content": None, "reasoning": "let me think"}
            payload = json.dumps({"choices": [{"message": message, "finish_reason": "length"}]}).encode()
        elif body["model"] == "switch":
            payload = json.dumps(
                {"choices": [{"message": {"content": json.dumps(body["chat_template_kwargs"])}}]}
            ).encode()
        elif body["model"] == "limit":
            payload = json.dumps({"choices": [{"message": {"content": str(body["max_tokens"])}}]}).encode()
        else:
            reply = f"seen {len(body['messages'])} messages; auth={self.headers.get('Authorization')}"
            payload = json.dumps({"choices": [{"message": {"content": reply}}]}).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        """Stay quiet."""


class _Server:
    def __enter__(self) -> str:
        self.server = http.server.HTTPServer(("127.0.0.1", 0), _Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        return f"http://127.0.0.1:{self.server.server_port}/v1"

    def __exit__(self, *_: object) -> None:
        self.server.shutdown()
        self.server.server_close()


class LlmTests(unittest.TestCase):
    def test_openai_chat_talks_to_a_real_http_server(self) -> None:
        with _Server() as url:
            reply = OpenAiChat(url, api_key="k").complete([{"role": "user", "content": "hi"}])
            assert reply == "seen 1 messages; auth=Bearer k"
            with self.assertRaises(LlmError):
                OpenAiChat(url, "broken").complete([{"role": "user", "content": "hi"}])

    def test_a_model_that_only_thinks_is_reported_not_returned_as_none(self) -> None:
        with _Server() as url, self.assertRaisesRegex(LlmError, "no answer.*finish_reason=length.*thinking"):
            OpenAiChat(url, "thinking").complete([{"role": "user", "content": "hi"}])

    def test_the_thinking_allowance_is_added_to_the_limit(self) -> None:
        with _Server() as url:
            messages = [{"role": "user", "content": "hi"}]
            assert OpenAiChat(url, "limit").complete(messages, max_tokens=100) == "4196"
            assert OpenAiChat(url, "limit", thinking_tokens=0).complete(messages, max_tokens=100) == "100"

    def test_thinking_is_switched_off_unless_asked_for(self) -> None:
        with _Server() as url:
            messages = [{"role": "user", "content": "hi"}]
            assert json.loads(OpenAiChat(url, "switch").complete(messages)) == {"enable_thinking": False}
            assert json.loads(OpenAiChat(url, "switch", think=True).complete(messages)) == {"enable_thinking": True}

    def test_unreachable_server_and_bad_url(self) -> None:
        with self.assertRaises(LlmError):
            OpenAiChat("http://127.0.0.1:9/v1", timeout=1).complete([])
        with self.assertRaises(ValueError):
            OpenAiChat("file:///etc/passwd")

    def test_scripted_chat(self) -> None:
        chat = ScriptedChat(["a"])
        assert chat.complete([]) == "a"
        with self.assertRaises(LlmError):
            chat.complete([])
        assert ScriptedChat(lambda m: str(len(m))).complete([{"role": "user", "content": "x"}]) == "1"


class _FixedRetriever:
    def __init__(self, passages: list[Passage]) -> None:
        self.passages = passages

    def retrieve(self, query: str, k: int) -> list[Passage]:
        return self.passages[:k]


PASSAGES = [
    Passage("a", "Ada · Goal", "Ada keeps the light."),
    Passage("m", "Marek · Goal", "Marek wants to sell the land."),
]


class RagTests(unittest.TestCase):
    def test_prompt_numbers_the_sources(self) -> None:
        text = build_messages("Who?", PASSAGES)[1]["content"]
        assert "[1] Ada · Goal" in text
        assert "[2] Marek · Goal" in text
        assert text.endswith("Question: Who?")

    def test_citations_are_split_into_valid_and_invalid(self) -> None:
        assert parse_citations("A [2]. B [1][2]. C [9]. D [0].", 3) == ((2, 1), (9, 0))

    def test_pipeline_answers_with_evidence(self) -> None:
        llm = ScriptedChat(["Ada keeps the light [1]. Marek wants the land [2] [7]."])
        answer = RagPipeline(_FixedRetriever(PASSAGES), llm, k=2).answer("Who wants what?")
        assert answer.cited == (1, 2)
        assert answer.invalid == (7,)
        assert [p.id for p in answer.cited_passages] == ["a", "m"]
        assert citation_validity(answer) == 2 / 3

    def test_no_passages_means_no_model_call(self) -> None:
        llm = ScriptedChat([])
        answer = RagPipeline(_FixedRetriever([]), llm).answer("Anything?")
        assert answer.text == NO_ANSWER
        assert llm.calls == []

    def test_extract_json_ignores_what_follows_the_object(self) -> None:
        assert extract_json('{"a": 1}\n\nNote: {"b": 2} was also considered.') == {"a": 1}
        assert extract_json('{see below} {"a": 3}') == {"a": 3}
        assert extract_json('{"a": 1} trailing }') == {"a": 1}

    def test_extract_json_from_chatty_replies(self) -> None:
        assert extract_json('Sure!\n```json\n{"a": [1, 2]}\n```\nDone.') == {"a": [1, 2]}
        for bad in ("no json here", "{broken"):
            with self.assertRaises(LlmError):
                extract_json(bad)


class RagMetricTests(unittest.TestCase):
    def _answer(self) -> object:
        llm = ScriptedChat(["Ada keeps the light [1]."])
        return RagPipeline(_FixedRetriever(PASSAGES), llm).answer("Who keeps the light?")

    def test_faithfulness_is_the_share_of_supported_claims(self) -> None:
        judge = ScriptedChat(['{"claims": [{"claim": "a", "supported": true}, {"claim": "b", "supported": false}]}'])
        assert faithfulness(judge, self._answer()) == 0.5  # type: ignore[arg-type]

    def test_faithfulness_skips_abstentions_and_odd_replies(self) -> None:
        abstained = RagPipeline(_FixedRetriever([]), ScriptedChat([])).answer("?")
        assert faithfulness(ScriptedChat([]), abstained) is None
        assert faithfulness(ScriptedChat(['{"claims": "no"}']), self._answer()) is None  # type: ignore[arg-type]
        assert faithfulness(ScriptedChat(['{"claims": []}']), self._answer()) is None  # type: ignore[arg-type]

    def test_score_answer_and_summary(self) -> None:
        answer = self._answer()
        embedder = HashingEmbedder()
        judge = ScriptedChat(['{"claims": [{"claim": "a", "supported": true}]}'])
        scores = score_answer(embedder, "Who keeps the light?", answer, judge)  # type: ignore[arg-type]
        assert scores.faithfulness == 1.0
        assert scores.citation_validity == 1.0
        assert scores.relevance > 0
        assert not scores.abstained
        assert "faithfulness=1.00" in format_scores([scores])
        bare = score_answer(embedder, "q", answer)  # type: ignore[arg-type]
        assert bare.faithfulness is None
        assert "faithfulness=n/a" in format_scores([bare])


class VaultTests(unittest.TestCase):
    def test_parse_reads_front_matter_and_sections(self) -> None:
        text = "---\nid: x1\nname: Ada\nrole: pilot\nimages: [a.png, b.png]\nmood: calm\n---\n# Ada\nIntro.\n## Goal\nFly.\n"
        parsed = vault.parse(text, "ada.md")
        c = parsed.character
        assert (c.id, c.name, c.role, c.images, c.extra) == ("x1", "Ada", "pilot", ["a.png", "b.png"], {"mood": "calm"})
        assert c.sections == {"Introduction": "Intro.", "Goal": "Fly."}
        assert parsed.problems == ()

    def test_render_then_parse_gives_the_same_character(self) -> None:
        original = vault.new_character("n.md", "Nell", "hero")
        original.sections["Goal"] = "Win."
        original.images = ["n.png"]
        original.extra = {"mood": "calm"}
        again = vault.parse(vault.render(original), "n.md").character
        assert again == original

    def test_broken_files_still_load_with_problems(self) -> None:
        unclosed = vault.parse("---\nname: Ada\n## Goal\nFly.", "ada.md")
        assert unclosed.problems
        assert unclosed.character.name == "Ada"
        odd = vault.parse("---\nname: Bo\nthis is not a key value\n---\n", "bo.md")
        assert len(odd.problems) == 1
        assert vault.parse("just text", "old-man_river.md").character.name == "Old Man River"
        assert vault.parse("﻿---\nname: Z\n---\n", "z.md").character.name == "Z"

    def test_yaml_style_lists_and_duplicate_headings(self) -> None:
        text = "---\nname: A\nimages:\n  - one.png\n  - two.png\n---\n## Notes\nx\n## Notes\ny\n"
        c = vault.parse(text, "a.md").character
        assert c.images == ["one.png", "two.png"]
        assert c.sections["Notes"] == "x\ny"

    def test_scan_skips_hidden_folders_and_hash_changes(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "a.md").write_text("a")
            (root / ".obsidian").mkdir()
            (root / ".obsidian" / "x.md").write_text("x")
            assert list(vault.scan(root)) == ["a.md"]
        assert vault.content_hash(b"a") != vault.content_hash(b"b")


class BibleTests(unittest.TestCase):
    def setUp(self) -> None:
        self.root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.root)
        self.vault = self.root / "vault"
        write_demo(self.vault)
        self.embedder = HashingEmbedder()

    def _bible(self, **kwargs: object) -> CharacterBible:
        return CharacterBible(self.vault, self.embedder, **kwargs)  # type: ignore[arg-type]

    def test_sync_adds_changes_and_removes(self) -> None:
        bible = self._bible()
        assert len(bible.sync().added) == 8
        assert bible.sync().unchanged
        (self.vault / "tobias-wren.md").write_text("---\nname: Tobias\n---\n## Goal\nFind a boat.\n")
        (self.vault / "old-bram.md").unlink()
        report = bible.sync()
        assert (report.changed, report.removed) == (["tobias-wren.md"], ["old-bram.md"])
        assert bible.search("boat", 1)[0].path == "tobias-wren.md"
        assert all(h.path != "old-bram.md" for h in bible.search("storyteller fisherman", 10))

    def test_hand_edited_broken_file_is_reported_not_rejected(self) -> None:
        (self.vault / "new.md").write_text("---\nname: Broken\nbad line\n---\n## Goal\nSurvive.\n")
        report = self._bible().sync()
        assert "new.md" in report.problems

    def test_auto_is_semantic_for_a_small_cast_with_a_real_embedder(self) -> None:
        bible = self._bible()
        bible.sync()
        query = "bribes lighthouse"
        assert bible.search(query, 5) == bible.search(query, 5, "hybrid")  # the hashing embedder needs keywords
        bible.embedder.name = "mlx-pretend"
        assert bible.search(query, 5) == bible.search(query, 5, "semantic")
        with mock.patch("minirag.bible.SMALL_CAST_CHUNKS", 1):
            assert bible.search(query, 5) == bible.search(query, 5, "hybrid")

    def test_search_modes(self) -> None:
        bible = self._bible()
        bible.sync()
        for mode in ("keyword", "hybrid"):
            assert bible.search("bribes", 3, mode)[0].path == "marek-holt.md"  # type: ignore[arg-type]
        assert bible.search("bribes", 3, "semantic")
        assert bible.paths("lighthouse", 3)[0] in {"ada-vale.md", "marek-holt.md"}
        assert bible.search("zzzz", 3, "keyword") == []

    def test_similar_duplicates_and_map(self) -> None:
        bible = self._bible()
        bible.sync()
        assert len(bible.similar("ada-vale.md", 3)) == 3
        assert bible.duplicates(0.99) == []
        assert bible.duplicates(-1.0)
        points = bible.cast_map(3)
        assert len(points) == 8
        assert {p.group for p in points} <= {0, 1, 2}
        with self.assertRaises(KeyError):
            bible.similar("nobody.md")

    def test_index_survives_a_restart_and_picks_up_edits(self) -> None:
        state = self.root / "state"
        first = self._bible(state_dir=state)
        first.sync()
        first.db.checkpoint()
        first.db.close()
        second = self._bible(state_dir=state)
        assert second.sync().unchanged
        assert second.search("bribes", 1)[0].path == "marek-holt.md"
        (self.vault / "ada-vale.md").write_text("---\nname: Ada\n---\n## Goal\nBake bread.\n")
        assert second.sync().changed == ["ada-vale.md"]

    def test_every_index_kind_agrees_on_the_best_match(self) -> None:
        results = set()
        for kind in ("hnsw", "flat", "none"):
            bible = self._bible(index_kind=kind)
            bible.sync()
            results.add(bible.search("brother drowned", 1, "semantic")[0].path)
        assert results == {"ada-vale.md"}

    def test_portrait_is_stored_as_a_blob(self) -> None:
        (self.vault / "ada-vale.md").write_text("---\nname: Ada\nimages: [ada.png]\n---\n## Goal\nLight.\n")
        (self.vault / "ada.png").write_bytes(b"\x89PNG fake")
        bible = self._bible()
        bible.sync()
        row = next(r for r in bible.db.select("characters") if r["path"] == "ada-vale.md")
        assert row["portrait"] == b"\x89PNG fake"

    def test_ask_cites_chunks_and_needs_a_model(self) -> None:
        with self.assertRaises(RuntimeError):
            self._bible().ask("who?")
        bible = self._bible(llm=ScriptedChat(["Marek takes bribes [1]."]))
        bible.sync()
        answer = bible.ask("who takes bribes?", k=3)
        assert answer.cited == (1,)
        assert answer.cited_passages[0].title.startswith("Marek Holt")


class ConsistencyTests(unittest.TestCase):
    def setUp(self) -> None:
        self.root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.root)
        write_demo(self.root)
        self.bible = CharacterBible(self.root, HashingEmbedder())
        self.bible.sync()

    def test_related_pairs_follow_name_mentions(self) -> None:
        pairs = consistency.related_pairs(self.bible)
        assert ("ada-vale.md", "marek-holt.md") in pairs
        assert ("ines-calloway.md", "marek-holt.md") in pairs
        assert ("father-anselm.md", "noor-farouk.md") not in pairs

    def test_issues_are_parsed_from_the_reply(self) -> None:
        reply = (
            '{"issues": [{"description": "alone vs market", "quotes": ["lives alone", "walks to the village"]}, {}]}'
        )
        issues = consistency.check_character(ScriptedChat([reply]), self.bible.character("ada-vale.md"))
        assert len(issues) == 1
        assert issues[0].characters == ("ada-vale.md",)
        assert issues[0].quotes == ("lives alone", "walks to the village")

    def test_pair_check_and_bad_shapes(self) -> None:
        a, b = self.bible.character("marek-holt.md"), self.bible.character("ines-calloway.md")
        reply = '{"issues": [{"description": "friends vs no friends", "quotes": []}]}'
        assert consistency.check_pair(ScriptedChat([reply]), a, b)[0].characters == (
            "marek-holt.md",
            "ines-calloway.md",
        )
        assert consistency.check_pair(ScriptedChat(['{"issues": "none"}']), a, b) == []

    def test_a_pair_issue_must_quote_both_characters(self) -> None:
        ada, marek = self.bible.character("ada-vale.md"), self.bible.character("marek-holt.md")
        inside_ada = '{"issues": [{"description": "x", "quotes": ["Ada lives alone and never leaves the island."]}]}'
        assert consistency.check_pair(ScriptedChat([inside_ada]), ada, marek) == []

    def test_check_all_reports_the_same_contradiction_once(self) -> None:
        reply = '{"issues": [{"description": "x", "quotes": ["Notes: Ada lives alone and never leaves the island."]}]}'
        again = '{"issues": [{"description": "y", "quotes": ["ada lives alone and never leaves the island"]}]}'
        llm = ScriptedChat(lambda messages: reply if "# Ada Vale" in messages[1]["content"][:12] else again)
        found = consistency.check_all(llm, self.bible)
        assert [i.description for i in found] == ["x"]

    def test_check_all_runs_every_check(self) -> None:
        llm = ScriptedChat(lambda _: '{"issues": []}')
        assert consistency.check_all(llm, self.bible) == []
        assert len(llm.calls) == 8 + len(consistency.related_pairs(self.bible))


class MapTests(unittest.TestCase):
    def test_project_keeps_distant_points_apart(self) -> None:
        points = project([(1.0, 0.0, 0.0), (0.9, 0.1, 0.0), (0.0, 0.0, 1.0), (0.0, 0.1, 0.9)])
        assert abs(points[0][0] - points[2][0]) > abs(points[0][0] - points[1][0])
        assert project([(1.0, 0.0)]) == [(0.0, 0.0)]

    def test_cluster_separates_two_groups(self) -> None:
        labels = cluster([(1.0, 0.0), (0.99, 0.1), (0.0, 1.0), (0.1, 0.99)], 2)
        assert labels[0] == labels[1] != labels[2]
        assert labels[2] == labels[3]
        assert cluster([], 2) == []
        assert cluster([(1.0, 0.0)], 5) == [0]
        with self.assertRaises(ValueError):
            cluster([(1.0, 0.0)], 0)


class TuningTests(unittest.TestCase):
    def test_sweep_tries_every_combination(self) -> None:
        root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, root)
        write_demo(root)
        bible = CharacterBible(root, HashingEmbedder())
        bible.sync()

        def build(mode: str, k: int) -> object:
            return lambda q, n: bible.paths(q, max(n, k), mode)  # type: ignore[arg-type]

        trials = sweep({"mode": ["keyword", "hybrid"], "k": [5, 10]}, build, demo_benchmark(), ks=(5,))  # type: ignore[arg-type]
        assert len(trials) == 4
        assert best(trials, "ndcg@5") in trials
        assert "mode=keyword, k=5" in format_table(trials, ["ndcg@5", "mrr"])
        with self.assertRaises(ValueError):
            best([], "mrr")


class FinetuneTests(unittest.TestCase):
    def test_pairs_and_command(self) -> None:
        root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, root)
        write_demo(root / "v")
        bible = CharacterBible(root / "v", HashingEmbedder())
        bible.sync()
        train, test = demo_benchmark().split(0.3)
        pairs = finetune.make_pairs(train, bible)
        assert pairs
        assert all(p.negative and p.negative != p.positive for p in pairs)
        assert all(p.negative is None for p in finetune.make_pairs(test, bible, hard_negatives=False))
        out = root / "data"
        out.mkdir()
        finetune.write_pairs(pairs, out / "train.jsonl")
        first = json.loads((out / "train.jsonl").read_text().splitlines()[0])
        assert set(first) == {"anchor", "positive", "negative"}
        command = finetune.train_command("some/model", out, out / "adapter", iters=10)
        assert command[command.index("--iters") + 1] == "10"
        assert "mlx_embeddings_lora.train" in command
        assert finetune.run(["python3", "-c", "raise SystemExit(3)"]) == 3


class AutoEmbedderTests(unittest.TestCase):
    def test_auto_uses_mlx_when_it_works(self) -> None:
        fake = HashingEmbedder(8)
        with mock.patch("minirag.factory._mlx_embedder", return_value=fake):
            assert make_embedder("auto") is fake

    def test_auto_falls_back_to_hashing_and_says_so(self) -> None:
        with (
            mock.patch("minirag.factory._mlx_embedder", side_effect=OSError("no network")),
            self.assertWarnsRegex(UserWarning, "hashing embedder.*no network|no network.*hashing embedder"),
        ):
            assert make_embedder("auto").name.startswith("hashing")

    def test_the_command_line_default_is_auto(self) -> None:
        with (
            mock.patch("minirag.factory._mlx_embedder", side_effect=ImportError("none")),
            self.assertWarns(UserWarning),
        ):
            assert main(["sync", self.make_vault()]) == 0

    def make_vault(self) -> str:
        folder = tempfile.mkdtemp()
        write_demo(Path(folder))
        return folder


class MlxHookTests(unittest.TestCase):
    def test_missing_mlx_libraries_say_where_it_runs(self) -> None:
        error = ModuleNotFoundError("No module named 'mlx_embeddings'", name="mlx_embeddings")
        with (
            mock.patch("minirag.mlx_backend.MlxEmbedder", side_effect=error),
            self.assertRaisesRegex(ImportError, "Apple Silicon"),
        ):
            make_embedder("mlx")

    def test_other_missing_modules_are_not_hidden(self) -> None:
        error = ModuleNotFoundError("No module named 'something'", name="something")
        with (
            mock.patch("minirag.mlx_backend.MlxEmbedder", side_effect=error),
            self.assertRaisesRegex(ModuleNotFoundError, "something"),
        ):
            make_embedder("mlx")

    def test_app_command_starts_the_window(self) -> None:
        with mock.patch("minirag.ui.app.run", return_value=0) as run:
            self.assertEqual(main(["app", self.make_vault(), "--embedder", "hashing"]), 0)
        run.assert_called_once()

    def make_vault(self) -> str:
        folder = tempfile.mkdtemp()
        write_demo(Path(folder))
        return folder


class CliTests(unittest.TestCase):
    def setUp(self) -> None:
        self.root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.root)
        self.vault = str(self.root / "v")
        self.run_cli("demo", self.vault)

    def run_cli(self, *argv: str) -> tuple[int, str, str]:
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            status = main([*argv, "--embedder", "hashing"] if argv and argv[0] not in {"demo", "app"} else argv)
        return status, out.getvalue(), err.getvalue()

    def test_the_index_is_kept_in_the_vault_unless_told_otherwise(self) -> None:
        kept = Path(self.vault) / ".minirag"
        assert "added 8" in self.run_cli("sync", self.vault)[1]
        assert kept.is_dir()
        assert "added 0" in self.run_cli("sync", self.vault)[1]
        elsewhere = Path(tempfile.mkdtemp())
        self.run_cli("sync", self.vault, "--state", str(elsewhere))
        assert any(elsewhere.iterdir())

    def test_no_state_keeps_nothing(self) -> None:
        vault = tempfile.mkdtemp()
        write_demo(Path(vault))
        assert "added 8" in self.run_cli("sync", vault, "--no-state")[1]
        assert not (Path(vault) / ".minirag").exists()

    def test_sync_search_similar_map_eval(self) -> None:
        assert "added 8" in self.run_cli("sync", self.vault)[1]
        assert "Marek Holt" in self.run_cli("search", self.vault, "bribes", "-k", "1")[1]
        assert "Old Bram" in self.run_cli("similar", self.vault, "ada-vale.md", "-k", "7")[1]
        assert "group" in self.run_cli("map", self.vault)[1]
        output = self.run_cli("eval", self.vault)[1]
        assert all(mode in output for mode in ("keyword", "semantic", "hybrid"))

    def test_errors_become_messages(self) -> None:
        status, _, err = self.run_cli("similar", self.vault, "nobody.md")
        assert status == 1
        assert "error" in err
        status, _, err = self.run_cli("ask", self.vault, "who?", "--llm-url", "http://127.0.0.1:9/v1")
        assert status == 1
        assert "cannot reach" in err

    def test_ask_and_check_with_a_local_server(self) -> None:
        with _Server() as url:
            status, out, _ = self.run_cli("ask", self.vault, "who?", "--llm-url", url)
            assert status == 0
            assert "seen 2 messages" in out
            assert self.run_cli("check", self.vault, "--llm-url", url)[0] == 1  # the stub does not answer in JSON

    def test_finetune_prepares_files_without_running(self) -> None:
        out = self.root / "ft"
        status, text, _ = self.run_cli("finetune", self.vault, "--out", str(out))
        assert status == 0
        assert (out / "train.jsonl").exists()
        assert (out / "valid.jsonl").exists()
        assert "mlx_embeddings_lora.train" in text

    def test_embedder_factory(self) -> None:
        assert make_embedder("hashing").dim == 256
        assert make_embedder("hashing:32").dim == 32
        with self.assertRaises(ValueError):
            make_embedder("nope")
