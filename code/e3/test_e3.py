"""Fast self-tests for the E3 CPU groundwork (no QwenPU needed):  python3 -I code/e3/test_e3.py"""

import json
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import harness as H  # noqa: E402
import mirror as M  # noqa: E402
import skillfile as SF  # noqa: E402
import worlds as WL  # noqa: E402

ROOT = HERE.parents[1]
WD = ROOT / "results" / "e3" / "worlds"


def test_generator_deterministic_and_saved_split_unchanged():
    saved = WL.load_split(WD / "test.jsonl")
    for i in (0, 17, 99):
        w = WL.generate(f"test-{i}", 1000 + i)
        assert WL.world_hash(w) == saved[i].to_json()["sha256"]


def test_splits_disjoint():
    hs = {}
    for s in ("test", "testb", "dev", "train"):
        for w in WL.load_split(WD / f"{s}.jsonl"):
            h = WL.world_hash(w)
            assert h not in hs, (w.wid, hs.get(h))
            hs[h] = w.wid


def test_mechanics_matter_and_solvable():
    for w in WL.load_split(WD / "test.jsonl"):
        p = WL.bfs(w)
        assert p is not None and len(p) == w.meta["opt_len"]
        for m in w.mechanics:
            alt = WL.bfs(WL.neutralize(w, m))
            assert alt is None or len(alt) != len(p), (w.wid, m)


def test_random_glyphs_same_dynamics():
    w = WL.load_split(WD / "test.jsonl")[3]
    g = WL.random_glyphs(w, "x")
    assert g.cells == w.cells and g.rows() != w.rows()
    assert WL.World.from_json(json.loads(json.dumps(g.to_json()))).cells == w.cells


def test_parse_tool_call_xml_and_json():
    xml = "hi <tool_call>\n<function=act>\n<parameter=move>\nup\n</parameter>\n</function>\n</tool_call>"
    js = '<tool_call>\n{"name": "start", "arguments": {"world_id": 1003}}\n</tool_call>'
    assert H.parse_tool_call(xml)[:2] == ("act", {"move": "up"})
    name, p, body = H.parse_tool_call(js)
    assert (name, p) == ("start", {"world_id": "1003"}) and "<function=start>" in body
    assert H.parse_tool_call("no call") is None


def test_explain_score():
    s = H.explain_score("The ':' tiles make you slide; '~' is lava and kills you.", ["ice", "lava"])
    assert s["recall"] == 1.0 and not s["false_mentions"]
    assert H.explain_score("no idea", ["teleport"])["recall"] == 0.0


def test_testb_forces_rare_mechanics():
    ws = WL.load_split(WD / "testb.jsonl")
    assert all("oneway" in w.mechanics for w in ws[:30]) and all("lava" in w.mechanics for w in ws[30:])


def test_pair_score_needs_symbol_and_mechanic():
    w = WL.load_split(WD / "test.random_glyphs.jsonl")[0]  # teleport only
    g = H.world_glyphs(w)["teleport"][0]
    assert H.pair_score(f"Stepping on '{g}' teleports you to the other '{g}'.", w)["recall"] == 1.0
    assert H.pair_score("Some cells teleport you.", w)["recall"] == 0.0
    assert H.pair_score("'Z' teleports you.", w)["recall"] == 0.0 or g == "Z"
    assert H.pair_score(" '1' jumped 5x, e.g. right from (2,0) to (6,3)", w)["copied_firmware_text"]


def test_practice_text_blocks_skill_moves():
    ep = H.Episode(1000, "practice_text", "t", "x", 800, 3)
    tc = H.parse_tool_call(H.call_text("act", move="skill"))
    assert tc is not None
    assert "not available" in H._respond(ep, None, "practice_text", tc)  # type: ignore[arg-type]


def test_text_exp_counts_experience_moves():
    ep = H.finish_costs(H.Episode(1000, "text_exp", "t", "x", 800, 3, act_calls=9), 800, None, 0.5)
    assert ep.real_interactions == 809 and ep.experience_moves == 800


def test_episode_ends_after_last_attempt():
    """A model that keeps calling tools after its last attempt (retry job 1, world 1031) must be
    stopped at once, not at a turn cap."""
    bank = WL.load_split(WD / "test.random_glyphs.jsonl")
    w = bank[31]
    be = H.MirrorBackend(bank, {"build_id": "0x0", "bank_hash": "0x0"})
    run = H.EpisodeRun("t", len, be, w, "alone", 800, 1)
    run.feed(H.call_text("start", world_id=w.wid))
    turns = 1
    while not run.explaining and turns < 200:
        run.feed(H.call_text("act", move="up"))  # bumps the edge until out of moves
        turns += 1
    assert run.explaining and run.ep.error is None, (turns, run.ep.error)
    assert turns <= M.ATTEMPT_CAP + 1


def _practiced(wid=1003):
    bank = WL.load_split(WD / "test.jsonl") + WL.load_split(WD / "dev.jsonl")
    build = {"build_id": "0x12345678", "bank_hash": "0x0badf00d", "sha256": "e" * 64}
    fw = M.Firmware(bank, 0x12345678, 0x0BADF00D)
    fw.call(M.tool_call_text("practice", world_id=wid, budget=300))
    fw.call(M.tool_call_text("save_skill", name="s"))
    return fw, build, fw.bank[wid]


def test_skill_file_roundtrip_and_refusals():
    fw, build, w = _practiced()
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "s.skill"
        SF.save(p, fw.A.to_bytes(), "s", w, build)
        assert SF.load(p, "s", w, build) == fw.A.to_bytes()
        for args in (("t", w, build), ("s", fw.bank[1004], build),
                     ("s", w, dict(build, build_id="0x0"))):
            try:
                SF.load(p, *args)
                raise AssertionError("accepted a mismatch")
            except SF.SkillMismatch:
                pass


def test_firmware_refuses_wrong_world_in_mirror():
    fw, _, _ = _practiced()
    fw2 = M.Firmware(list(fw.bank.values()), 0x12345678, 0x0BADF00D)
    fw2.B = M.Skill.from_bytes(fw.A.to_bytes())
    r = fw2.call(M.tool_call_text("load_skill", name="s", world_id=1004))
    assert r.startswith("refused: skill 's' is for world 1003")
    assert fw2.call(M.tool_call_text("load_skill", name="s", world_id=1003)).startswith("loaded")


def test_experience_log_covers_budget():
    fw, _, w = _practiced()
    log = H.experience_log(w, fw.log)
    assert sum(line.count(" -> ") + len([t for t in line.split() if t in WL.MOVES])
               for line in log.splitlines()) >= 300


if __name__ == "__main__":
    fns = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for f in fns:
        f()
        print("ok", f.__name__)
    print(f"{len(fns)} tests passed")
