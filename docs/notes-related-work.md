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
