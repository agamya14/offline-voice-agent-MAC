# Offline Voice Agent for macOS

A voice assistant that runs entirely on your Mac. Say "Hey Jarvis" or press **⌥ Space**, speak in
English or Hinglish, and it controls Spotify, apps, files, timers and your screen. No cloud, no API keys;
your voice never leaves the machine.

```
Hotkey / "Hey Jarvis" → Silero VAD → Whisper small (MLX) → rules → Laya → Qwen3 → AppleScript / open
```

Work in progress.

## What you can say

| | English | Hinglish |
|---|---|---|
| Play | "Play Kesariya by Arijit Singh", "Play some Arijit" | "Kesariya bajao", "Kuch Arijit bajao" |
| Control | "Pause the music", "Next song" | "Gaana band karo", "Agla gaana chalao" |
| Volume | "Set volume to 40", "Turn the volume up" | "Volume 50 kar do", "Awaaz badhao" |
| Info | "What song is this?" | "Ye kaunsa gaana hai" |
| Apps | "Open Notes", "Close Chrome" | "Spotify kholo", "Chrome band karo" |
| Folders | "Open downloads folder", "Open codi in VS Code" | "Downloads folder kholo" |
| Files | "Find my resume", "Open my resume" | "Mera resume kholo" |
| Timers | "Set a 10 minute timer", "Remind me to call mom in 20 minutes" | "5 minute ka timer lagao", "Timer band karo" |
| Screen | "Take a screenshot", "Turn on dark mode", "Lock the screen" | "Brightness kam karo" |
| Quick info | "What time is it?", "How much battery is left?" | "Kitne baje hain", "Battery kitni hai" |
| Two steps | "Open Spotify and play some Arijit" | "Spotify kholo aur Kesariya bajao" |

## Requirements

- Apple Silicon Mac (built and tested on an M2 with 8 GB RAM, macOS 14.5)
- Python 3.13, Xcode Command Line Tools, and the Spotify desktop app
- About 4 GB of disk space, including the models
- About 1 GB of memory while running. Laya and Qwen3 load only when a command needs them (a few seconds)
  and are freed after two minutes

## Setup

```bash
git clone https://github.com/agamya14/offline-voice-agent-MAC.git
cd offline-voice-agent-MAC
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python download_models.py
.venv/bin/python app.py
```

`download_models.py` fetches the wake word, Whisper, Laya and Qwen3 once (about 2 GB). After that it works offline.
Spotify itself still needs internet to stream songs that aren't downloaded.

To start it at login as its own app (after `download_models.py`, because the login app never downloads anything):

```bash
./scripts/install_autostart.sh      # builds Voice Agent.app and registers it
./scripts/uninstall_autostart.sh    # undo
```

macOS asks once for the microphone and for controlling Spotify, and may ask for access to Desktop,
Documents and Downloads. The separate `.app` exists because macOS silently gives a muted microphone
to a bare Python process started at login.

The menu bar icon has Listen, Wake word, Speak replies and Quit. The wake word is off by default.
Log: `~/Library/Logs/offline-voice-agent.log`.

## Wake word

openWakeWord alone missed Indian-accented voices and woke up for lectures playing in the room. So it
now runs at a low threshold, and Whisper checks the last two seconds for "Jarvis" before the app reacts.
In a quiet room the detector doesn't run at all.

On clips from 6 macOS voices (`bench/bench_wake.py`): woke for 11 of 12 real calls, and for 1 of 12
recordings full of sound-alikes such as "Hey, Travis" and "Hey Marvin". Not yet measured on real speakers.

## How it decides what to do

Three tiers, cheapest first (`agent/decide.py`). Results on 44 commands, about half of them Hinglish:

| Approach | Correct | Latency |
|---|---|---|
| Laya multilingual, Hinglish hints | 34/44 | ~50 ms |
| Qwen3-0.6B | 27/44 | ~460 ms |
| Qwen3-1.7B | 31/44 | ~1150 ms |
| **rules → Laya → Qwen3-1.7B** | **44/44** | ~0 ms typical |

Small models don't know Hinglish command words, but that vocabulary is small, so `agent/rules.py`
covers it directly. Laya and Qwen handle phrasings the rules miss, and anything out of scope is refused.
Long speech that doesn't start like a command is ignored, and no model may close an app unless you said so.

**Read these numbers with care:** the rules and the test sets were written by the same author, and the
rules were written after seeing the 44 commands. The combined system also passes a 28-command set
written before the rules, but by that same author. Expect gaps with real users.

## Songs and folders

**Songs.** Spotify can't play from a text search through AppleScript, but it can play an exact track ID.
The agent looks in two places: songs you've played before (`data/song_index.json`), then an offline list
of about 46,000 popular songs, with extra Hindi and Punjabi ones (`data/catalog.tsv.gz`, 1.7 MB). Names are
compared by sound, so a misheard "goomer" still finds Ghoomar. Anything else opens Spotify's search page.
Neither file is in this repo, so on a fresh install unknown songs open the search page.

**Folders.** `agent/folders.py` scans folder names, not file contents, up to 3 levels below your home
folder. It only opens folders; closing or deleting them by voice is refused on purpose.

**Files.** Searched by name with Spotlight; the newest match wins. Only documents, images, audio and video
are opened, never apps, scripts or installers.

**Timers.** Kept in `data/timers.json`, so they survive a restart. They ring only while the app is running,
and a timer that runs out while the Mac sleeps rings when it wakes. Clock alarms ("7 AM") aren't supported.

**Screen.** Brightness, dark mode and locking use private macOS libraries, so a macOS update could break
them. Screenshots need the Screen Recording permission, which macOS asks for the first time.

## Project layout

| Path | What it is |
|---|---|
| `app.py` | Menu bar app: hotkey, wake word, popup |
| `agent/` | Listening, speech-to-text, decisions, actions |
| `bench/` | Test clips, command sets and benchmarks |
| `training/` | Synthetic data and fine-tuning for Laya (experimental) |
| `scripts/` | App bundle and start-at-login |
| `run_once.py`, `listen_once.py`, `try_action.py` | Try the pipeline, the microphone or one action |

```bash
.venv/bin/python run_once.py --dry-run --file bench/clips/hing_next.wav   # decide, don't act
.venv/bin/python -m bench.bench_decide                                    # full decider
.venv/bin/python -m bench.bench_stt                                       # Whisper sizes
.venv/bin/python -m bench.bench_wake                                      # wake word
```

## Known limits

- Song names are still sometimes misheard, and a similar-sounding song may play instead.
- "Hey Jarvis" is missed more often over loud music or speech.
- It can open your Liked Songs but not start them.
- Fine-tuning only Laya's head gave no gain (72% before and after). Training its encoder is unfinished.
- PyTorch's Mac GPU backend crashed on macOS 14 during fine-tuning, so training runs on the CPU.

## License

[MIT](LICENSE). The models and libraries it downloads have their own licenses.

## Built with

[Whisper](https://github.com/openai/whisper) · [MLX](https://github.com/ml-explore/mlx) ·
[Laya](https://github.com/NandhaKishorM/laya) · [Qwen3](https://github.com/QwenLM/Qwen3) ·
[Silero VAD](https://github.com/snakers4/silero-vad) · [openWakeWord](https://github.com/dscripka/openWakeWord)
