---
name: lip-reading
description: Read lips from a video on the user's own computer, for silent, muted or noisy English footage where a face is visible. Use when the user asks to read lips, lip read, "what are they saying" in a video with no usable sound, or to guess the words in a silent clip. If the sound is clear, use normal transcription instead.
---

# Lip reading

Runs Auto-AVSR (Imperial College London researchers) on the user's own computer. The script uploads nothing and never uses the sound.

## Rules

- **Non-commercial only.** The licence allows personal and research use. If the job is for a business, client or anything that earns money, say so and stop.
- **A best guess, never proof.** Do not present the result as a confirmed quote or use it to accuse anyone. In testing it turned "wouldn't trade places" into "would trade places", so meaning can flip.
- **Not for spying.** Do not use it on private conversations of people who have not agreed to it.
- Raw output first. Do not quietly fix words so they make sense. If you suggest a correction, label it as your guess.
- Looking at a check picture sends that picture to Claude. Keep it to the check pictures.

## First time only

1. It needs `uv` (https://docs.astral.sh/uv/). If `uv` is missing, ask before installing it.
2. Tell the user what setup does and get a yes: about 1.2 GB of model files into `~/.lip-reading`, plus a few GB for PyTorch on the first run.
3. Run `uv run "${CLAUDE_SKILL_DIR}/scripts/setup.py"`. If the connection drops, run it again and it carries on.

## Steps

1. Ask which part of the video matters if it is long. Reading takes about 2 seconds per second of video on an RTX 4060 laptop card, and much longer without an NVIDIA card.
2. Run it (put `--out` in the session's scratch folder):

```bash
uv run "${CLAUDE_SKILL_DIR}/scripts/lipread.py" "VIDEO" --start 10 --end 30 --out "OUT"
```

   - `--crop-only` finds the faces fast without reading. Use it first when several people are in shot.
   - `--face 2` picks a person, counted from the left. The default is the biggest face.
   - `--no-helper` reads without the language model. If the two versions disagree on a word, treat that word as unsure.
   - Lines starting `W0000` or `INFO` are harmless.
3. Look at `OUT\check_*.jpg`. The green box must be on the right person, and the strip at the bottom must show a clear mouth. If not, do not report the words.
4. Long clips are read in pieces of up to 12 seconds, and a word can go missing at a join. If a join matters, run again with a range that covers it.

## What to tell the user

Give the words with their times, then how much to trust them: face size, angle, blur, any skipped parts, and words that did not match between runs. Sound-alike shapes such as pat, bat and mat cannot be told apart by sight.

It struggles with side-on faces, covered mouths, small faces (under 40 px between the eyes) and low frame rates. It reads English only.

## If it breaks

- "Not set up yet" or "model is missing": run `setup.py` again.
- Out of graphics memory: use shorter ranges and close games or render jobs.
- Keep PyTorch at 2.6 or newer. Older versions have a security hole when opening model files.
