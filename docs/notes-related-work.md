# Notes from the organizer (2026-11-01), for later stages

Context passed in mid-run; not yet acted on. Applies to E3/E5 planning, not to E1.

- Don't call skill files "cartridges": Hazy Research's *Cartridges* (ICLR 2026, trained KV caches
  loaded at inference) owns the term.
- Nearest prior work to compare against: Cartridges; Doc-to-LoRA / Text-to-LoRA (Sakana);
  Titans / TTT layers; compiled modules wired into LLMs (Neural Comprehension, Tracr-injection);
  in-context RL.
- Possible extra E5 baseline: turn the same practice experience into text, then into an adapter
  or trained KV cache (Doc-to-LoRA- or Cartridges-style), and compare at equal cost.
- Possible extra experiments the organizer floated, *not yet in the brief* and needing sign-off
  before they are added: exhaustive verification of a skill table before loading, predictable
  hand edits of one table entry, portability of skill tables across model sizes, and Qwen
  deciding on its own to practice.

## Literature check (2026-11-02, Exa web search; ~11 queries, not a systematic review)

**Gap that looks open:** no paper found that tests whether a pretrained LLM can *use the state of an
exact computer compiled into its own weights*, against the same information as text.
- QwenPU / Qwenputer (Divyansh Agrawal, Oct 2026; divagr.com/blog/qwenputer.md): Qwen uses the CPU
  for exact arithmetic through the tool-call format, with no post-training. Author's full write-up
  is not out yet. Nobody found building learning or skills on top of it.
- Percepta, "Can LLMs Be Computers?" (Mar 2026) and transformer-vm: a standalone WebAssembly
  executor; names "combine with an LLM so it learns to invoke the execution pathway" as next step.
- Tracr (NeurIPS 2023); looped transformers as computers (Giannou et al. 2023); Tracr-injection
  (ACL Findings 2025, distils RASP algorithms into a pretrained LM's residual stream, no text
  baseline); Neural Comprehension (2023); neurally compiled libraries (Saldyt & Kambhampati 2024).

**Latent injection vs text (E5's comparison) is a contested, active question:**
- Latent wins or ties: SITE, soft injection of task embeddings, +10–14% over 10-shot ICL
  (arXiv 2507.20906); Cartridges match ICL (ICLR 2026); activation-vector prompt compression
  within 2% (arXiv 2607.08399); Doc-to-LoRA (arXiv 2602.15902).
- Text wins on fine detail: soft prompt compression loses numbers, dates and multi-hop facts
  (Łajewska et al., EMNLP Findings 2025, arXiv 2503.19114). E5 fits this side.
- Format alone matters at equal information: HyperWorld (arXiv 2609.00002) shows
  information-equivalent serialisations differ, so a reviewer may ask about E5's text format.

**Token-cap truncation as a confound (E3) is already well documented, so it is not a novel
contribution; cite it and present E3 as an instance:** "The Coupling Tax" (arXiv 2605.07686);
"Mind the Cap" (arXiv 2608.04160, pre-registered, gap swings up to 57 pts with the cap);
budget-dependent rankings (arXiv 2608.12150, three-tier truncation analysis); EMNLP 2025 strict
output-length study.

**Practice vs experience-as-text (E3):** no direct match. Nearest: in-context RL / Algorithm
Distillation and "Yes, Q-learning helps offline ICRL" (RLJ 2026); PARL (arXiv 2510.21306);
Cogito ergo ludo (arXiv 2509.25052); In-context Training (arXiv 2605.20477).
