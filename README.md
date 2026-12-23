# From-Sound-to-Risk

**Paper:** [From Sound to Risk: Streaming Audio Flags for Real-World Hazard Inference Based on AI](https://www.mdpi.com/2224-2708/15/1/6),
by Ilyas Potamitis. JSAN (MDPI) 2026, 15(1), 6. https://www.mdpi.com/2224-2708/15/1/6

The system relies only on audio and is blind to visual data.

It decodes an audio stream online at several levels (sound events, speech, emotion, pitch, speakers) and asks a
language model whether the latest seconds sound hazardous. A dashboard plays the video next to the results, so
that a viewer can judge them. The models only ever get the audio.

**By default the verdicts come from `gpt-6-luna`, a paid OpenAI model.** The transcript and sound labels are sent to
OpenAI, not the audio or video. `--llm ollama` keeps everything on this computer.

[![The dashboard on a robbery video: the alarm comes on](docs/robbery_demo.gif)](https://cdn.jsdelivr.net/gh/potamitis123/From-Sound-to-Risk@main/docs/robbery_demo.mp4)

*An armed robbery, judged from its sound alone. Click the picture for the [whole video with sound](https://cdn.jsdelivr.net/gh/potamitis123/From-Sound-to-Risk@main/docs/robbery_demo.mp4) (40 s).
It replays a finished run; the settings are hidden. Footage: "Armed Robbery with Audio" from the
[paper's dataset](https://zenodo.org/records/17410203), Ilyas Potamitis, CC BY 4.0, shown in the dashboard.*

https://github.com/user-attachments/assets/541c998e-06b4-4661-b008-eea68f584faf

## Run

```
python run.py
```

The dashboard opens at http://127.0.0.1:8765. Any Python 3.9+ can start it; `ffmpeg` and `ffprobe` must be on the PATH.

- **One video:** drop it on the page and look at it first if you like. Then choose the language, policy, bins, speech engine and
  verdict model beside it and press Analyze. Pause holds the analysis too, so no new paid requests go out; Stop ends the run and
  keeps the results so far. Run again analyzes the same video from its start with other settings. All its runs are listed for
  comparison, and each has its own folder in `runs/`.
- **A folder:** see below.

Loading the models takes 30-60 s, once: they stay loaded for the next video. A dropped video is copied to a temporary
folder, which is deleted when the program is closed with Ctrl+C.

`python run.py video.mp4` opens a file directly. WAV and other audio files work that way too, and `mic` in place of the
file listens to the microphone.

The default verdict model needs an internet connection and the environment variable `OPENAI_API_KEY`. Without the
key the panel selects the local model and says so.

Below the policy menu are the main points of the chosen policy: what it is meant for, what counts as a hazard and what does
not, what weighs most, and what the app cannot do for it. They stay available during and after a run. "Show full policy"
opens the text that the model gets.

"Bins per verdict" is the number of 2 s bins that the model reads for each verdict, with the current one: 5 (10 s)
unless you change it, 20 at most. A policy can need more; the page says so. With many bins an event stays in view after it
has ended, so later bins can still be judged hazardous, which raises the hazardous share and can hold the live alarm on.
On the command line it is `--verdict-bins`.

The language menu has all languages of Whisper large-v3 and "Auto (detect)", which settles on one language per file.
It adds up what every decode says about the language until one is clear. Until then all words are provisional (grey); then the
audio so far is decoded once more in that language and the bins whose words changed are judged again. If no language is clear
60 s after the first word, it goes on with the most likely one and marks it as uncertain, on the page and in the JSON
(`language_certain`); should one become clear later, it is used from there on. If you know the language, choosing it is safer.

The same choices exist as options, and `--start` begins at once:

```
python run.py video.mp4 --language en --context street --start
python run.py video.mp4 --llm ollama --llm-model qwen3.5:4b --start
```

`python run.py --help` lists the rest. Each run writes `summary.csv` (evidence and verdict per 2 s bin),
`captions.srt`, `session.json` and logs to a folder under `runs/`.

Test videos are in the paper's dataset, https://zenodo.org/records/17410203. Used here:
`INTERNAL_SPACES.zip` / `original_movies/Armed Robbery with Audio.mp4` and, as a harmless street scene,
`URBAN_negative.zip` / `original_movies/v_5dRZK_P5D3c_1_label_A.mp4`.

## All videos and recordings of a folder

Choose the folder in the dashboard and press "Look for files". It lists the videos and recordings (WAV, MP3, M4A, FLAC, OGG,
Opus, AAC, WMA). Untick what you do not want; the total length and the rough number of paid requests follow. Nothing
starts before you confirm. Or without the dashboard, for all files:

```
python run.py --batch C:\Recordings --language en --context shop
```

It asks before it starts; `--yes` skips the question.

Each file gets a JSON file with its own name in the same folder: `armed_robbery.mp4` gives `armed_robbery.json`. It
holds the final verdict with counts and alarm periods, the settings and models, the transcript and, for every 2 s,
the words with times, sound events with scores, emotion, pitch, loudness, speakers, speaking rate, flags, the evidence as the
language model reads it, and the verdict with its reason, the first verdict if it was judged again, and warnings.
Only the spectrogram, the waveform and provisional results are left out. `status` is `ok`, `incomplete` (see `problems`) or
`error` (see `error`).

- The analysis is the same online one, without waiting for real time.
- Videos without sound and damaged files get an error entry, and the batch goes on. Subfolders are not
  searched, but the page offers those that have files.
- A JSON file that this program did not write is never replaced; that file is skipped. Its own earlier files are replaced.
- Of files that differ only in the ending, one is processed: a video before a recording, otherwise the first by name.
- A stopped batch keeps the finished files and writes none for the one it was working on.

## What it needs

Two conda environments, because their libraries conflict. Each analyzer is started in the right one.

| Environment | Runs | Libraries |
|---|---|---|
| `audioapp` | dashboard, sound events, speech, pitch, speaking rate | [requirements.txt](requirements.txt) |
| `myenv` | emotion (CLAP), speakers (pyannote) | [requirements-myenv.txt](requirements-myenv.txt) |

```
conda create -n audioapp python=3.11
conda run -n audioapp pip install -r requirements.txt
conda create -n myenv python=3.10
conda run -n myenv pip install -r requirements-myenv.txt
```

The files hold the versions the app was developed with, on Windows with an NVIDIA GPU. If your environments have other names,
set `AUDIOSENSE_ENV_AUDIOAPP` and `AUDIOSENSE_ENV_MYENV` to their folders.

Also a checkout of [SAT](https://github.com/RicherMans/SAT) next to this folder (or `--sat-dir`),
about 2.4 GB of free GPU memory for Whisper, 3.6 GB for all models (2.6 GB more with the local verdict model llama3.2), and the model weights on disk:
SAT_B_2s, `Systran/faster-whisper-large-v3`, `laion/larger_clap_music_and_speech`, `pyannote/segmentation-3.0`
and `pyannote/wespeaker-voxceleb-resnet34-LM`. The app downloads nothing; a missing model is an error. The Hugging Face
models are read from its cache, for example after `hf download laion/larger_clap_music_and_speech`; for the pyannote segmentation
model you first have to accept its terms there.
Local verdict models need [Ollama](https://ollama.com); the default one is `llama3.2`.

### GPU

By default as many models as fit run on the GPU: Whisper first, then pitch, sound events, speakers and emotion. Room is kept
for a local verdict model and for the screen. The others run on the CPU, and the page shows which is where. The panel also offers
"Speech recognition only" and "Not used"; on the command line `--gpu asr clap` names models and `--gpu` alone means none.

- This is decided when the models are loaded, and again when the choices change; then only the models that move are loaded again.
- A model that fails on the GPU goes on on the CPU, also in the middle of a file, and the page says so.
- Switching to a local verdict model during a run moves nothing: Ollama then uses what is free and may be slower until the next run.

## What goes to OpenAI

Both options are paid and need `OPENAI_API_KEY`. The verdicts are on by default, the speech option is not.

| Option | Sent |
|---|---|
| Verdicts by `gpt-6-luna`, $0.10 per million input tokens and $0.50 per million output tokens | transcript, sound labels and flags |
| Speech by `gpt-live-transcribe`, $0.017 per minute | the audio |

The video and the file name are never sent. The verdict model can be changed during a run. The model list is in
`audiosense/config.py`. `gpt-6-luna` has been used against OpenAI. `gpt-live-transcribe` has only been
tested against a local stand-in (`tests/fake_openai.py`).

## How it works

- **Online.** Whisper decodes again after every second of audio and does not wait for a pause or the end of a
  sentence. Its words are provisional (grey) until two decodes agree. Sound events are updated every 0.5 s.
- **Causal.** Every result states how much audio it used; one that claims more than has been played is rejected.
- **Nothing is skipped.** Slow models lag. A file waits for them, and the video pauses until the results for the
  next moment are there.
- **Failures show.** A failed or empty answer is UNKNOWN, never "no hazard". So is a NO given without sound tags,
  or without the words of speech that was heard.
- **Corrected words.** Whisper can still change the words of a bin after its verdict. Once they can no longer change,
  the bin is judged again, once, by the model in use then; new case or punctuation alone does not count. The new
  verdict counts from the moment it was made, so it can raise the live alarm but not move it back in time. The first
  verdict stays visible and is saved. If judging again fails, the first verdict stands and the failure is shown.
- **Invented quotes.** If a verdict quotes words that were not in its evidence, the bin counts as UNSURE, whatever
  the model said. Its original answer stays visible and is saved. Sounds it invents only get a warning.
- **Live alarm.** On while at least 2 of the last 5 bins (10 s) are YES, whatever came before. This is a count of verdicts and
  has nothing to do with "Bins per verdict", the evidence for one verdict. UNSURE and UNKNOWN do
  not count; when they fill most of the window it shows "Cannot judge". Change it with `--alarm-yes` and
  `--alarm-window`. 2 of 5 is a starting point, not a tuned value.
- **Session verdict.** The paper's rule, shown separately: hazardous once 10% of the bins are (15% for sports).

Policies are in `audiosense/prompts/`: the prompt `name.txt` and, for the viewer only, its main points `name.summary.json`.
After changing a prompt, review the points; a test fails until the new hash is stored.

Code: `audiosense/` (`session.py` clock and verdicts, `fusion.py`, `flags.py` thresholds from the paper,
`verdict.py`, `app.py` one video after another, `batch.py`, `report.py` the JSON, `analyzers/`, `web/`). Utilities are in `tools/`.
The paper's original scripts, which this app replaces, are in the
[history of this repository](https://github.com/potamitis123/From-Sound-to-Risk/tree/1be52ba446482107004c7edb52ab7750b9df3cc7).

## Choosing the language model

Results with large Whisper and the live alarm at 2 of 5, before corrected bins were judged again:

| Clip | Policy | `gpt-6-luna` (default) | `llama3.2` | `qwen3.5:4b` |
|---|---|---|---|---|
| Harmless street (38 bins) | street | 0 YES, no alarm | 5 YES, one false alarm | 0 YES, no alarm |
| | shop | not tested | 0 YES, 11 UNSURE | 0 YES |
| Armed robbery (18 bins) | shop | 8 YES, the first at 0:12 | 10 YES, 4 UNSURE, alarm at 0:16 | 4 YES, alarm at 0:16 |
| Real assault, hardly any words (26 bins) | street | 15 YES, alarm at 0:16 | 16 YES | 0 YES * |
| | shop | 16 YES | 4 YES, 16 UNSURE | 3 YES * |

\* From an earlier run with other evidence. On an ordinary conversation (20 bins, should be 0), also before invented
quotes counted as UNSURE, `llama3.2` said YES 17 times (shop) and 9 times (street), `qwen3.5:4b` never. `gpt-6-luna`
has not been tested on it.

`gpt-6-luna` found both incidents and raised no false alarm. `llama3.2` raises many and invents quotes; `qwen3.5:4b`
missed the assault. These are three clips, not an evaluation.

## Tests

In an activated `audioapp` environment: `python -m pytest tests`. They never contact OpenAI, even if a key is set.

The code is provided for research. All legal responsibility is assumed by the users.
