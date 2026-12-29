# Lip reading skill for Claude Code

Give Claude a video with no sound and ask it to read the person's lips. The lip reading runs on your own computer: the script does not upload your video, and it never uses the sound.

> **Non-commercial use only.** The lip reading model and code come from university researchers who allow personal and research use, not commercial use. That applies to anything you do with this skill.

## What it does

- Finds the faces, follows one person's mouth and writes down the words with times
- Lets you pick who to read when several people are in shot
- Saves a check picture, so you can see it read the right person

## How good is it?

A best guess, never proof. Results from two public clips:

| Clip | Result |
|---|---|
| 46 seconds of a 2011 Obama address | 9 mistakes in 137 words, about 7% wrong |
| 22 seconds of an Australian ambassador | Noticeably rougher, no transcript to score it against |

Both were clear, front-on speeches, and the model may have seen Obama footage in training. Expect worse on normal video. The researchers report about 19% of words wrong on their own English test set.

It can also flip the meaning. In the first clip, "wouldn't trade places with us" came out as "would trade places with us". Do not use it to accuse anyone or to prove what someone said, and do not use it on private conversations.

English only. It struggles with side-on faces, covered mouths, small faces and blur.

## What you need

- [Claude Code](https://code.claude.com/docs)
- [uv](https://docs.astral.sh/uv/getting-started/installation/), which handles Python for you
- About 7 GB of free space
- An NVIDIA graphics card is strongly recommended. It should run without one, but slowly

Tested on Windows 11 with an RTX 4060 laptop card (8 GB). Mac and Linux are untested.

## Install

1. Download this repository (green **Code** button, then **Download ZIP**) and unzip it.
2. Copy the `skills/lip-reading` folder into the `.claude/skills` folder in your home folder.
3. Open Claude Code and say: **"Set up the lip reading skill."**

Claude will ask before downloading about 1.2 GB of model files. The first reading also installs PyTorch, which is a few GB.

Then try: **"Read the lips in this video from 10 to 30 seconds."**

### Without Claude

```bash
uv run skills/lip-reading/scripts/setup.py
uv run skills/lip-reading/scripts/lipread.py video.mp4 --start 10 --end 30
```

## Where the files come from

Nothing from the researchers is stored in this repository except a copy of their licence. Setup downloads:

| What | From |
|---|---|
| Lip reading code | The researchers' [GitHub page](https://github.com/mpc001/Visual_Speech_Recognition_for_Multiple_Languages), fixed to one version |
| English model and language model | Re-uploads on Hugging Face: [LRS3_V_WER19.1](https://huggingface.co/willwade/LRS3_V_WER19.1) and [lm_en_subword](https://huggingface.co/willwade/lm_en_subword) |
| Face finder | Google's [MediaPipe](https://ai.google.dev/edge/mediapipe/solutions/vision/face_detector) |

The Hugging Face files are **not** the researchers' own uploads. Their Google Drive links were over the download limit when this was made. A second person's upload of each file was identical, but they have not been compared with the originals. Setup checks every model file's SHA-256 fingerprint, and the script loads them as plain data on a PyTorch version with the known loading hole fixed.

To remove everything, delete the skill folder and `.lip-reading` in your home folder.

## Credits

The hard part is all theirs: Pingchuan Ma, Alexandros Haliassos, Adriana Fernandez-Lopez, Honglie Chen, Stavros Petridis and Maja Pantic.

- [Visual Speech Recognition for Multiple Languages](https://arxiv.org/abs/2202.13084)
- [Auto-AVSR](https://github.com/mpc001/auto_avsr)

```bibtex
@inproceedings{ma2023auto,
  author={Ma, Pingchuan and Haliassos, Alexandros and Fernandez-Lopez, Adriana and Chen, Honglie and Petridis, Stavros and Pantic, Maja},
  booktitle={IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP)},
  title={Auto-AVSR: Audio-Visual Speech Recognition with Automatic Labels},
  year={2023},
  pages={1-5},
  doi={10.1109/ICASSP49357.2023.10096889}
}
```

This is an unofficial project. The researchers and Imperial College London have not endorsed it.

## Licence

- **This repository's own files** (the skill, scripts and guide): MIT, see [LICENSE](LICENSE).
- **The researchers' code and models**: their own terms, non-commercial, see [their licence](licenses/researchers-code-LICENSE.txt) and the licence section of their GitHub page.

The skill does nothing without the researchers' work, so in practice treat the whole thing as non-commercial.
