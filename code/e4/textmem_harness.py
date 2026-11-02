"""E4 baseline harness: Qwen with a free-text "user preferences" note (designed, NOT run).

The brief's key E4 baseline: instead of the RV32 bandit, Qwen keeps a free-text note about the
user's style preferences, picks a style for each request by reading the note, and rewrites the
note after the user's accept / reject. It faces the *same* simulated user as pref.c: SimUser
below is an exact port of pref.c's U_* functions (same RNG stream, same hidden table, same drift,
same acceptance draws), verified against the RV32 / native outputs with `--selftest`.

The output is the same per-interaction code line pref.c prints, so analyze_e4.py scores both
with identical code: results/e4/runs/textmem_<backend><tag>.json.

Backends:
  hf      transformers, Qwen3.5-4B (or any chat model id), greedy decoding. Needs a GPU in practice.
  openai  any OpenAI-compatible server (e.g. vLLM serving Qwen) at --base-url.
  mock    a deterministic keyword stand-in, ONLY to test the plumbing. Never a result.

  python3 -I code/e4/textmem_harness.py --selftest
  python3 -I code/e4/textmem_harness.py --backend mock --seeds 1-3        # plumbing test
  python  code/e4/textmem_harness.py --backend hf --model Qwen/Qwen3.5-4B --seeds 1-50   # GPU stage

Fairness rules (so a skeptic cannot say either side got more information):
  - Same signal as the bandit: only accept / reject of the chosen style (no edits). The GPU
    stage adds edits as style signals to *both* arms.
  - The note is capped (--note-words, default 120 words) so the memory is bounded, like the
    bandit's 512-byte count table.
  - Qwen is told the style space (2x2x2) and the situation space (4 recipients x 2 urgency),
    exactly what the bandit is given by construction.
  - The note starts empty; nothing about the hidden table appears in any prompt.
  - A reply that does not parse to a valid style counts as a random style and is logged.
"""
import argparse
import json
import random
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
M32 = 0xFFFFFFFF
NS, NA = 8, 8
FREQ = [15, 5, 25, 10, 15, 5, 20, 5]
P_PREF, P_OTHER = 3482, 819
RECIP = ["manager", "teammate", "client", "friend"]
URG = ["normal", "urgent"]


def style_name(k: int) -> str:
    return (("casual" if k & 4 else "formal") + " " + ("long" if k & 2 else "short") + " "
            + ("prose" if k & 1 else "bullets"))


def style_code(formality: str, length: str, fmt: str) -> int | None:
    try:
        return (["formal", "casual"].index(formality) << 2 | ["short", "long"].index(length) << 1
                | ["bullets", "prose"].index(fmt))
    except ValueError:
        return None


class XorShift:
    def __init__(self, state: int):
        self.s = state & M32 or 1

    def __call__(self) -> int:
        s = self.s
        s ^= (s << 13) & M32
        s ^= s >> 17
        s ^= (s << 5) & M32
        self.s = s
        return s


class SimUser:
    """Exact port of pref.c's U_init / U_situation / U_accept (DRIFT_SIT = 2, N = 1000)."""

    def __init__(self, seed: int, n: int = 1000, drift_sit: int = 2):
        self.rng = XorShift((seed * 2654435761) & M32 ^ 0x9E3779B9)
        for _ in range(4):
            self.rng()
        base = self.rng() % NA
        self.pref = []
        for _ in range(NS):
            r = self.rng()
            self.pref.append(base if (r >> 16) & 1 else (base + 1 + r % 7) % NA)
        self.drift_sit, self.n = drift_sit, n
        self.drift_to = (self.pref[drift_sit] + 1 + self.rng() % 7) % NA
        self.t = 0

    def situation(self) -> int:
        if self.t == self.n // 2:
            self.pref[self.drift_sit] = self.drift_to
        r, c = (self.rng() >> 8) % 100, 0
        for s in range(NS):
            c += FREQ[s]
            if r < c:
                return s
        return NS - 1

    def accept(self, s: int, k: int) -> tuple[int, int]:
        """(accepted, correct); advances the clock."""
        p = P_PREF if k == self.pref[s] else P_OTHER
        self.t += 1
        return int((self.rng() >> 20) < p), int(k == self.pref[s])


# ---------------- prompts ----------------
SYSTEM = ("You draft emails for one user and learn how they like them written. Each request "
          "names the recipient (manager, teammate, client or friend) and the urgency (normal or "
          "urgent). A style is three choices: formality (formal or casual), length (short or "
          "long) and format (bullets or prose). The user accepts or rejects each draft. Their "
          "preferences can differ between situations and can change over time. You remember "
          "only what is in your preference note.")


def choose_prompt(note: str, s: int) -> str:
    return (f"Preference note:\n{note or '(empty)'}\n\nNew request: an email to the user's "
            f"{RECIP[s >> 1]}, urgency {URG[s & 1]}.\nPick the style the user is most likely to "
            "accept. Reply with JSON only: {\"formality\": \"formal|casual\", \"length\": "
            "\"short|long\", \"format\": \"bullets|prose\"}")


def update_prompt(note: str, s: int, k: int, accepted: int, words: int) -> str:
    verdict = "ACCEPTED" if accepted else "REJECTED"
    return (f"Preference note:\n{note or '(empty)'}\n\nThe user {verdict} a {style_name(k)} "
            f"draft to their {RECIP[s >> 1]} (urgency {URG[s & 1]}).\nRewrite the preference "
            f"note so it best predicts what this user will accept. At most {words} words. "
            "Reply with the note only.")


def parse_style(reply: str) -> int | None:
    m = re.search(r"\{.*?\}", reply, re.S)
    if not m:
        return None
    try:
        d = json.loads(m.group(0))
        return style_code(str(d.get("formality", "")).lower(), str(d.get("length", "")).lower(),
                          str(d.get("format", "")).lower())
    except (json.JSONDecodeError, AttributeError):
        return None


def clip_words(text: str, words: int) -> str:
    return " ".join(text.split()[:words])


# ---------------- backends ----------------
class Mock:
    """Plumbing stand-in: remembers the last accepted style per situation in the note. NOT Qwen."""

    name = "mock"

    def chat(self, system: str, user: str) -> tuple[str, int, int]:
        if user.startswith("Preference note:") and "New request" in user:
            m = re.search(r"to the user's (\w+), urgency (\w+)", user)
            key = f"{m.group(1)}/{m.group(2)}"
            hit = re.search(re.escape(key) + r": (\w+) (\w+) (\w+)", user)
            f, ln, fm = hit.groups() if hit else ("formal", "short", "bullets")
            return json.dumps({"formality": f, "length": ln, "format": fm}), len(user) // 4, 20
        note = user.split("\n\n")[0].removeprefix("Preference note:\n")
        note = "" if note == "(empty)" else note
        m = re.search(r"user (\w+) a (\w+ \w+ \w+) draft to their (\w+) \(urgency (\w+)\)", user)
        verdict, style, rec, urg = m.groups()
        key = f"{rec}/{urg}"
        lines = [x for x in note.split("; ") if x and not x.startswith(key + ":")]
        if verdict == "ACCEPTED":
            lines.append(f"{key}: {style}")
        return "; ".join(lines), len(user) // 4, 30


class HF:
    name = "hf"

    def __init__(self, model: str):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(model)
        self.model = AutoModelForCausalLM.from_pretrained(model, torch_dtype=torch.bfloat16,
                                                          device_map="auto")

    def chat(self, system: str, user: str) -> tuple[str, int, int]:
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        ids = self.tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt",
                                           enable_thinking=False).to(self.model.device)
        with self.torch.no_grad():
            out = self.model.generate(ids, max_new_tokens=256, do_sample=False)
        gen = out[0, ids.shape[1]:]
        return self.tok.decode(gen, skip_special_tokens=True), ids.shape[1], len(gen)


class OpenAICompat:
    name = "openai"

    def __init__(self, model: str, base_url: str):
        import urllib.request
        self.req, self.model, self.url = urllib.request, model, base_url.rstrip("/")

    def chat(self, system: str, user: str) -> tuple[str, int, int]:
        body = json.dumps({"model": self.model, "temperature": 0, "max_tokens": 256,
                           "messages": [{"role": "system", "content": system},
                                        {"role": "user", "content": user}]}).encode()
        r = self.req.Request(self.url + "/v1/chat/completions", body,
                             {"Content-Type": "application/json"})
        d = json.loads(self.req.urlopen(r).read())
        u = d.get("usage", {})
        return (d["choices"][0]["message"]["content"], u.get("prompt_tokens", 0),
                u.get("completion_tokens", 0))


# ---------------- the episode ----------------
def run_seed(backend, seed: int, n: int, words: int) -> dict:
    user = SimUser(seed, n)
    fallback = random.Random(seed)  # only for unparseable replies; logged
    note, codes, bad, t_in, t_out = "", [], 0, 0, 0
    t0 = time.time()
    for _ in range(n):
        s = user.situation()
        reply, a, b = backend.chat(SYSTEM, choose_prompt(note, s))
        t_in, t_out = t_in + a, t_out + b
        k = parse_style(reply)
        if k is None:
            bad, k = bad + 1, fallback.randrange(NA)
        acc, cor = user.accept(s, k)
        codes.append(chr(ord("a") + (cor | acc << 1 | (s == user.drift_sit) << 2)))
        reply, a, b = backend.chat(SYSTEM, update_prompt(note, s, k, acc, words))
        t_in, t_out = t_in + a, t_out + b
        note = clip_words(reply.strip(), words)
    return {"seed": seed, "out": "".join(codes) + "\n", "final_note": note, "unparsed": bad,
            "text_tokens_in": t_in, "text_tokens_out": t_out, "seconds": time.time() - t0,
            "tokens": 0, "instructions": 0, "tokens_by_group": {}, "native_match": True,
            "halted": True, "exit": 0}


def selftest() -> None:
    """The Python SimUser must reproduce pref.c exactly: oracle, fixed and random builds."""
    b = ROOT / "code" / "e4" / "bin"
    for seed in [1, 2, 3, 17, 123, 1001]:
        for name in ["oracle", "fixed", "random"]:
            want = subprocess.run([str(b / f"{name}.native"), str(seed)], capture_output=True,
                                  text=True, check=True).stdout.split("\n")[0]
            user = SimUser(seed)
            ls = XorShift((seed * 0x85EBCA6B) & M32 ^ 0xC2B2AE35)
            for _ in range(4):
                ls()
            w = [0] * NA
            for s in range(NS):
                w[user.pref[s]] += FREQ[s]
            fixed = max(range(NA), key=lambda k: (w[k], -k))
            got = []
            for _ in range(user.n):
                s = user.situation()
                k = {"oracle": user.pref[s], "fixed": fixed, "random": ls() % NA}[name]
                acc, cor = user.accept(s, k)
                got.append(chr(ord("a") + (cor | acc << 1 | (s == user.drift_sit) << 2)))
            assert "".join(got) == want, (name, seed)
    print("selftest: Python SimUser == pref.c (oracle, fixed, random; 6 seeds)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--backend", choices=["mock", "hf", "openai"], default="mock")
    ap.add_argument("--model", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--base-url", default="http://localhost:8000")
    ap.add_argument("--seeds", default="1-3")
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--note-words", type=int, default=120)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    if args.selftest:
        selftest()
        return
    lo, hi = map(int, args.seeds.split("-"))
    backend = {"mock": lambda: Mock(), "hf": lambda: HF(args.model),
               "openai": lambda: OpenAICompat(args.model, args.base_url)}[args.backend]()
    runs = []
    for seed in range(lo, hi + 1):
        runs.append(run_seed(backend, seed, args.n, args.note_words))
        r = runs[-1]
        print(f"seed {seed}: accepted {sum((ord(c) - 97) >> 1 & 1 for c in r['out'][:-1])}/"
              f"{args.n}, unparsed {r['unparsed']}, {r['seconds']:.0f}s", flush=True)
    name = f"textmem_{args.backend}{args.tag}"
    meta = {"config": name, "flags": [f"--backend {args.backend}", f"--model {args.model}",
                                      f"--note-words {args.note_words}"],
            "seeds": [lo, hi], "command": " ".join(sys.argv), "mismatch_or_fault_seeds": []}
    dst = ROOT / "results" / "e4" / "runs" / f"{name}.json"
    dst.write_text(json.dumps({"meta": meta, "runs": runs}))
    print("wrote", dst)


if __name__ == "__main__":
    main()
