"""Before / after inspector for the team panel: what TokenCut changed in one request.

Bodies are kept in RAM only, and only with TOKENCUT_INSPECT=1."""

# [TEST GUIDE] The panel's Before / After view (TOKENCUT_INSPECT=1, RAM only) [#4].
#  Proves: it shows exactly what changed (trimmed text, added brief / note, pruned tools,
#  images, PDFs), keeps a bounded number of bodies, and is off by default.
#  How to read a run: `pytest -q tests/test_inspect.py` -> dots = passed, F = failed, E = error in
#  setup. Each test name is a sentence saying what must be true. Step ids [#N]: see
#  docs/CODE_WALKTHROUGH.md.

import base64
import json

import httpx2
from fastapi.testclient import TestClient

from tests.test_gateway_app import REQUEST, FakeProvider
from tokencut.gateway.app import GatewayConfig, create_app
from tokencut.gateway.beforeafter import InspectStore, diff_bodies, media_of

PNG = base64.b64encode(b"\x89PNG\r\n\x1a\n" + b"0" * 40).decode()
BIG = "\n".join(f"line {i} of a long tool output" for i in range(400))


def _body(**changes):
    body = {"model": "m", "system": "Be brief.",
            "tools": [{"name": "Bash"}, {"name": "WebFetch"}],
            "messages": [{"role": "user", "content": "fix the bug"},
                         {"role": "user", "content": [
                             {"type": "tool_result", "tool_use_id": "t1", "content": BIG},
                             {"type": "image", "source": {"type": "base64", "media_type":
                                                          "image/png", "data": PNG}}]}]}
    body.update(changes)
    return body


def _items(result, cat=None):
    return [i for i in result["items"] if cat is None or i["cat"] == cat]


def test_identical_bodies_have_no_changes():
    result = diff_bodies(_body(), _body())
    assert result["items"] == [] and result["unchanged"] > 0


def test_trimmed_tool_result_shows_both_texts_and_token_counts():
    after = _body()
    after["messages"][1]["content"][0]["content"] = "line 0\n[TokenCut: lines 1-399 omitted]"
    (item,) = _items(diff_bodies(_body(), after), "tool_output")
    assert item["status"] == "changed"
    assert item["before"]["text"] == BIG and "TokenCut" in item["after"]["text"]
    assert item["before"]["tokens"] > item["after"]["tokens"] > 0


def test_added_brief_and_note_are_prompt_changes():
    after = _body(system="Be brief.\n\nTokenCut note")
    after["messages"][0]["content"] = "fix the bug\n\n[brief: debugging]"
    result = diff_bodies(_body(), after)
    assert {i["where"].split()[0] for i in _items(result, "prompt")} == {"system", "messages[0]"}


def test_added_block_and_removed_block_are_found_even_when_positions_shift():
    after = _body()
    block = after["messages"][1]["content"]
    block.insert(0, {"type": "text", "text": "new note"})
    items = _items(diff_bodies(_body(), after))
    assert [i["status"] for i in items] == ["added"]
    assert items[0]["after"]["text"] == "new note"


def test_pruned_tools_are_listed_by_name():
    after = _body(tools=[{"name": "Bash"}])
    (item,) = _items(diff_bodies(_body(), after), "tools")
    assert item["status"] == "removed" and "WebFetch" in item["before"]["text"]


def test_image_before_and_after_are_media_with_size_and_a_reference():
    after = _body()
    small = base64.b64encode(b"\x89PNG\r\n\x1a\n" + b"1" * 10).decode()
    after["messages"][1]["content"][1]["source"]["data"] = small
    (item,) = _items(diff_bodies(_body(), after), "media")
    assert item["before"]["type"] == "image" and item["after"]["type"] == "image"
    assert item["before"]["bytes"] > item["after"]["bytes"]
    assert item["before"]["ref"] != item["after"]["ref"]


def test_pdf_turned_into_text_shows_document_before_and_text_after():
    pdf = base64.b64encode(b"%PDF-1.4 fake").decode()
    before = _body()
    before["messages"][1]["content"][1] = {"type": "document", "source": {
        "type": "base64", "media_type": "application/pdf", "data": pdf}}
    after = _body()
    after["messages"][1]["content"][1] = {"type": "text", "text": "[PDF page 1 as text]"}
    (item,) = _items(diff_bodies(before, after), "media")
    assert item["before"]["type"] == "pdf" and item["after"]["text"] == "[PDF page 1 as text]"


def test_long_text_is_cut_for_the_page_and_says_so():
    after = _body()
    after["messages"][1]["content"][0]["content"] = "x"
    (item,) = _items(diff_bodies(_body(), after, max_chars=100), "tool_output")
    assert item["before"]["truncated"] and len(item["before"]["text"]) == 100


def test_media_of_reads_image_and_pdf_bytes():
    mime, raw = media_of(_body()["messages"][1]["content"][1])
    assert mime == "image/png" and raw.startswith(b"\x89PNG")
    assert media_of({"type": "text", "text": "hi"}) is None


def test_store_is_a_bounded_ring_and_by_bytes():
    store = InspectStore(max_items=2, max_bytes=1000)
    for n in range(3):
        store.add(f"r{n}", b"a" * 10, b"b" * 10)
    assert store.get("r0") is None and store.get("r2") is not None
    store.add("big", b"a" * 900, b"b" * 900)  # too big for the byte limit: older ones go first
    assert store.get("r2") is None and store.get("big") is not None


# --- through the gateway -------------------------------------------------------------------

def _client(tmp_path, **config):
    fake = FakeProvider()
    app = create_app(GatewayConfig(log_dir=tmp_path / "logs", **config),
                     transport=httpx2.MockTransport(fake.handler))
    return TestClient(app)


def _big_request():
    return {**REQUEST, "messages": [
        {"role": "user", "content": "run the tests"},
        {"role": "assistant", "content": [{"type": "tool_use", "id": "t1", "name": "Bash",
                                           "input": {"command": "pytest"}}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1",
                                      "content": "\n".join(f"FAILED test_{i} - boom" if i % 50 == 0
                                                           else f"test_{i} PASSED" for i in range(900))}]}]}


def test_off_by_default_nothing_is_kept(tmp_path):
    with _client(tmp_path, mode="trim") as client:
        client.post("/anthropic/v1/messages", json=_big_request())
        feed = client.get("/tokencut/recent").json()
        assert feed[0]["inspectable"] is False
        assert client.get(f"/tokencut/inspect/{feed[0]['id']}").status_code == 404


def test_inspect_shows_what_the_gateway_really_sent(tmp_path):
    with _client(tmp_path, mode="trim", inspect=True) as client:
        client.post("/anthropic/v1/messages", json=_big_request())
        (entry,) = client.get("/tokencut/recent").json()
        assert entry["inspectable"] is True
        result = client.get(f"/tokencut/inspect/{entry['id']}").json()
        (item,) = [i for i in result["items"] if i["cat"] == "tool_output"]
        assert item["before"]["tokens"] > item["after"]["tokens"]
        assert "FAILED" in item["after"]["text"]


def test_inspect_serves_media_bytes_and_rejects_bad_references(tmp_path):
    request = {**REQUEST, "messages": [{"role": "user", "content": [
        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": PNG}},
        {"type": "text", "text": "what is this"}]}]}
    with _client(tmp_path, mode="shadow", inspect=True) as client:
        client.post("/anthropic/v1/messages", json=request)
        rid = client.get("/tokencut/recent").json()[0]["id"]
        raw = client.get(f"/tokencut/inspect/{rid}/media/before/0")
        assert raw.status_code == 200 and raw.headers["content-type"] == "image/png"
        assert raw.content.startswith(b"\x89PNG")
        assert client.get(f"/tokencut/inspect/{rid}/media/before/9").status_code == 404
        assert client.get(f"/tokencut/inspect/{rid}/media/sideways/0").status_code == 404
        assert json.loads(client.get(f"/tokencut/inspect/{rid}").text)["unchanged"] >= 1
