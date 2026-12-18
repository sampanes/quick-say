#!/usr/bin/env python
"""say.py: read text aloud on the GPU (Kokoro-82M).

Client and server in one file. The first `say` starts a warm server that
loads the model onto CUDA once (about 30 s); every later `say` talks to it
over 127.0.0.1 and starts speaking within about a second. The server exits
on its own after SAY_IDLE_MIN minutes without a request (default 60). Knobs come
from the environment or from say.conf beside this file (see say.conf.example).

    say.py words...           speak, return at once (a new say interrupts the old)
    cmd | say.py              speak stdin; Markdown is cleaned first
    say.py -f FILE            speak a file: Markdown, HTML (read as the page shows) or text
    say.py --print -f FILE    show what would be spoken, without speaking
    say.py -w ...             block until the audio ends
    say.py -o out.wav ...     render to a WAV instead of playing
    say.py --stop             silence (what the shh alias calls)
    say.py --pause            pause, or resume a paused reading
    say.py --no-popup ...     speak without the control popup
    say.py --status           is the server up, what is it doing
    say.py --quit             shut the server down (frees the GPU)
    say.py --serve            run the server in the foreground (normally spawned)

While it speaks, the server shows an always-on-top popup: back a sentence, pause,
skip a sentence, stop, and an RSVP display that flashes each word as it is spoken.
While a table is read, the table itself shows above it, the current cell highlighted.
"""
import argparse
import bisect
import json
import math
import os
import queue
import re
import signal
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUN = HERE / ".run"
PIDFILE = RUN / "server.pid"
LOGFILE = RUN / "server.log"
CONF = HERE / "say.conf"


def _load_conf():
    """KEY=VALUE lines from say.conf beside this file become defaults under the real
    environment, so the knobs hold however say is launched (a terminal, a button, a broker)."""
    try:
        lines = CONF.read_text(encoding="utf-8").splitlines()
    except OSError:
        return
    for line in lines:
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip())


_load_conf()
PORT = int(os.environ.get("SAY_PORT", "47337"))
# Holding the model costs about 600 MB of VRAM; `say --quit` frees it. Longer keeps reads
# instant: a cold start after hours away costs about 40 s (the 4.6 GB venv falls out of
# the file cache and is re-read and re-scanned), against about 8 s right after another.
IDLE_MIN = float(os.environ.get("SAY_IDLE_MIN", "60"))
# Optional: the URL of a long-lived local process that starts the server when it is down,
# for terminals that kill everything a tab started when the tab closes. POST to it must
# run `<venv python> say.py --start` and answer {"ok": true}. Empty (the default): say
# starts the server itself.
BROKER = os.environ.get("SAY_BROKER", "")
# SAY_POPUP=0 runs the server without the control popup.
POPUP = os.environ.get("SAY_POPUP", "1") != "0"
# SAY_TABLES=0: no table panel above the popup while a table is read.
TABLES = os.environ.get("SAY_TABLES", "1") != "0"
SR = 24000
REPO = "hexgrad/Kokoro-82M"
DEFAULT_VOICE = "af_heart"
VOICE = os.environ.get("SAY_VOICE", DEFAULT_VOICE)   # what -v and -r default to
RATE = float(os.environ.get("SAY_RATE", "1.0"))
# A hand-picked subset of the model's voices. Prefix: a=American b=British, f/m=gender.
VOICES = {
    "af_heart": "American, warm",
    "af_bella": "American, bright",
    "af_nicole": "American, soft, close-mic",
    "af_sarah": "American, neutral",
    "am_adam": "American, deep",
    "am_michael": "American, neutral",
    "am_fenrir": "American, gravelly",
    "bf_emma": "British, calm",
    "bf_isabella": "British, crisp",
    "bm_george": "British, measured",
    "bm_lewis": "British, light",
}


# ---------- text ----------

def clean_markdown(text: str, tables=None) -> str:
    """Markdown -> speakable text. Pass a list as `tables` to also get each table's grid
    (see _tables), which the popup shows while that table is read."""
    def fence(m):
        n = m.group(1).count("\n")
        return f"\nCode block, {n} lines, skipped.\n"
    text = text.replace("\r\n", "\n").replace("\r", "\n")   # Windows line ends would hide every table
    text = re.sub(r"```[^\n]*\n(.*?)```", fence, text, flags=re.S)
    text = re.sub(r"`([^`\n]+)`", r"\1", text)                              # inline code keeps its words
    text = re.sub(r"^\s{0,3}#{1,6}\s+", "", text, flags=re.M)               # headers
    text = re.sub(r"\*\*([^*\n]+)\*\*", r"\1", text)                        # bold
    text = re.sub(r"(?<!\w)[*_]([^*_\n]+)[*_](?!\w)", r"\1", text)           # italic
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)                     # links keep their label
    text = re.sub(r"https?://\S+", "a link", text)
    text = re.sub(r"^\s*[-*+]\s+", "", text, flags=re.M)                    # bullets
    text = re.sub(r"^\s*\d+[.)]\s+", "", text, flags=re.M)                  # numbered lists
    text = _tables(text, tables)                                             # last change to a row's words
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


_TABLE_RULE = re.compile(r"[ \t]*\|?[ \t]*:?-{2,}:?[ \t]*(\|[ \t]*:?-{2,}:?[ \t]*)*\|?[ \t]*")
_TABLE_ROW = re.compile(r"[ \t]*\|(.+)\|[ \t]*")


def row_speech(cells):
    """How a table row is read: its non-empty cells as one comma list."""
    return ", ".join(c for c in cells if c) + "."


def _tables(text, tables=None):
    """Table rows become comma lists and rule lines go. With a list, every table of two or
    more rows is added to it as {"rows": [[cell, ...], ...], "head": 1 if row 0 is a header}.
    Empty cells stay in the grid (columns line up) but are not read."""
    out, rows, head = [], [], 0

    def close():
        nonlocal rows, head
        if tables is not None and len(rows) >= 2:
            tables.append({"rows": rows, "head": head})
        rows, head = [], 0

    for line in text.split("\n"):
        if _TABLE_RULE.fullmatch(line):
            head = 1 if len(rows) == 1 else head
            continue
        m = _TABLE_ROW.fullmatch(line)
        if m:
            cells = [" ".join(c.split()) for c in m.group(1).split("|")]
            rows.append(cells)
            out.append(row_speech(cells))
            continue
        close()
        out.append(line)
    close()
    return "\n".join(out)


class _HTMLText:
    """Readable text from an HTML page, in the shape clean_markdown already speaks well:
    every block (heading, paragraph, list item) on its own line, <pre> as a fenced block
    ("Code block, N lines, skipped") and table rows as `| a | b |` (read as comma lists).
    Scripts, styles, the title, navigation, form controls and anything hidden are dropped."""

    SKIP = {"script", "style", "noscript", "template", "svg", "title", "nav", "button", "select", "textarea"}
    VOID = {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "source", "track", "wbr"}
    BLOCK = {"address", "article", "aside", "blockquote", "body", "br", "caption", "dd", "details", "dl", "dt",
             "div", "figcaption", "figure", "footer", "form", "h1", "h2", "h3", "h4", "h5", "h6", "header",
             "hr", "li", "main", "ol", "p", "section", "summary", "table", "ul"}
    GAP = {"span", "label", "mark", "small", "sup", "sub", "time", "kbd"}  # edges get a space between letters

    def __init__(self):
        import html.parser
        self.lines, self.cur = [], []
        self.skip_tag, self.skip_depth = None, 0
        self.gap = False              # just crossed a GAP element's edge
        self.pre = None               # text pieces while inside <pre>
        self.row = self.cell = None   # table row cells / current cell's text pieces
        self.row_head, self.trows = False, 0  # this row is all <th> / rows so far in this table
        parser = html.parser.HTMLParser(convert_charrefs=True)
        parser.handle_starttag = self.start
        parser.handle_endtag = self.end
        parser.handle_data = self.data
        self.parser = parser

    def text(self, page):
        self.parser.feed(page)
        self.parser.close()
        self.flush()
        return "\n".join(self.lines)

    def flush(self):
        line = " ".join("".join(self.cur).split())
        if line:
            self.lines.append(line)
        self.cur = []

    def start(self, tag, attrs):
        if self.skip_tag:
            self.skip_depth += tag == self.skip_tag
            return
        a = dict(attrs)
        self.gap = self.gap or tag in self.GAP
        if tag not in self.VOID and (tag in self.SKIP or "hidden" in a or a.get("aria-hidden") == "true"):
            self.skip_tag, self.skip_depth = tag, 1
        elif tag == "pre":
            self.flush()
            self.pre = []
        elif tag == "tr":
            self.flush()
            self.row, self.row_head = [], True
        elif tag in ("td", "th") and self.row is not None:
            self.cell = []
            self.row_head = self.row_head and tag == "th"
        elif tag in self.BLOCK:
            if tag == "table":
                self.trows = 0
            if self.cell is not None:
                self.cell.append(" ")
            elif self.pre is None:
                self.flush()

    def end(self, tag):
        if self.skip_tag:
            if tag == self.skip_tag:
                self.skip_depth -= 1
                if not self.skip_depth:
                    self.skip_tag = None
            return
        self.gap = self.gap or tag in self.GAP
        if tag == "pre" and self.pre is not None:
            self.lines.append("```\n" + "".join(self.pre).strip("\n") + "\n```")
            self.pre = None
        elif tag in ("td", "th") and self.cell is not None:
            self.row.append(" ".join("".join(self.cell).split()))
            self.cell = None
        elif tag == "tr" and self.row is not None:
            if any(self.row):
                self.lines.append("| " + " | ".join(c.replace("|", "/") for c in self.row) + " |")
                if self.row_head and self.trows == 0:
                    self.lines.append("|---|")  # an all-<th> first row is the header, as in Markdown
                self.trows += 1
            self.row = None
        elif tag == "table" and self.cell is None:
            self.flush()
            self.lines.append("")  # ends the table, even when another follows at once
        elif tag in self.BLOCK and self.cell is None and self.pre is None:
            self.flush()

    def data(self, d):
        if self.skip_tag:
            return
        if self.pre is not None:
            self.pre.append(d)
            return
        buf = self.cell if self.cell is not None else self.cur
        if self.gap and buf and buf[-1][-1:].isalnum() and d[:1].isalnum():
            d = " " + d  # a badge or superscript the page separates with CSS: "solved Fast", "x 2"
        self.gap = False
        buf.append(d)


def looks_like_html(text, name=""):
    if name.lower().endswith((".html", ".htm", ".xhtml")):
        return True
    head = text.lstrip("﻿ \t\r\n")[:100].lower()
    return head.startswith(("<!doctype html", "<html"))


def html_to_text(page):
    return _HTMLText().text(page)


def read_input(args) -> str:
    if args.file:
        text = Path(args.file).read_bytes().decode("utf-8", "replace")
        if text.strip():
            return text
    if args.text:
        return " ".join(args.text)
    if not sys.stdin.isatty():
        # Empty under scripts and agents whose stdin is /dev/null: that is fine.
        return sys.stdin.buffer.read().decode("utf-8", "replace")
    return ""


# ---------- server ----------

_SENTENCE_END = re.compile(r"[.!?…][\"'”’)\]]*$")


def timed_words(tokens, offset):
    """Kokoro's tokens for one segment -> ([start sample, display word], sentence starts).

    Punctuation rides on its neighbor ("there," and "(big)"), so a flash is a word as
    written, not a token. A segment's first word, and every word after one that ends a
    sentence, is a sentence start: where back and skip land."""
    words, marks = [], []
    pending, glue = "", False   # glue: the last token joined a word and had no space after it
    for t in tokens or []:
        txt = (t.text or "").replace("`", "")
        joined = False
        if txt:
            if glue and words:
                words[-1][1] += txt
                joined = True
            elif not re.search(r"\w", txt):
                pending += txt          # opening punctuation waits for its word
            elif t.start_ts is None and words:
                words[-1][1] += " " + pending + txt
                pending, joined = "", True
            else:
                start = offset + int((t.start_ts or 0.0) * SR)
                if not words or _SENTENCE_END.search(words[-1][1]):
                    marks.append(start)
                words.append([start, pending + txt])
                pending, joined = "", True
        glue = joined and not t.whitespace
    return words, marks


class Job:
    def __init__(self, text, voice, rate, out=None, popup=True, tables=None):
        self.text, self.voice, self.rate, self.out, self.popup = text, voice, rate, out, popup
        self.tables = tables or []           # grids from clean_markdown, shown while their rows are read
        self.row_at = self._locate_rows()    # Kokoro text_index -> (table, row)
        self.cells = []                      # per word: (table, row, column), or None outside a table
        self.row_cursor = (None, 0)          # (text_index, character) while one row's words are matched
        self.lang = "b" if voice.startswith("b") else "a"
        self.cancel = threading.Event()
        self.done = threading.Event()
        self.wake = threading.Event()   # nudges the player: new audio, pause, seek, stop
        self.error = None
        self.seconds = 0.0
        # The whole reading as one timeline, filled as segments are synthesized. Every
        # position is a sample index from the start of the text, so the player, pause,
        # back/skip and the RSVP word all share one coordinate.
        self.segs, self.offsets = [], []
        self.total = 0                       # samples synthesized so far
        self.synth_done = False
        self.words, self.word_starts = [], []
        self.marks = []                      # sentence starts
        self.cursor = 0                      # next sample the player writes
        self.run = None                      # (first sample, monotonic time it is heard) while the stream plays
        self.paused = False
        self.seek_to = None

    def _locate_rows(self):
        """Find each table row's line in the text, split exactly as Kokoro splits it."""
        lines = [" ".join(s.split()) for s in re.split(r"\n+", self.text.strip())]
        at, i = {}, 0
        for t, table in enumerate(self.tables):
            for r, cells in enumerate(table.get("rows", [])):
                want = " ".join(row_speech(cells).split())
                j = next((j for j in range(i, len(lines)) if lines[j] == want), None)
                if j is not None:
                    at[j], i = (t, r), j + 1
        return at

    def _cells_of(self, words, line):
        """Which column each word of a table row is in: the row is spoken as its cells joined
        by ", ", so each word is found in that line, left to right, and its place names the cell."""
        if line not in self.row_at:
            return [None] * len(words)
        t, r = self.row_at[line]
        cells = self.tables[t]["rows"][r]
        spoken, starts, cols, pos = row_speech(cells), [], [], 0
        for c, cell in enumerate(cells):
            if cell:
                starts.append(pos)
                cols.append(c)
                pos += len(cell) + 2
        if not cols:
            return [None] * len(words)
        cur = self.row_cursor[1] if self.row_cursor[0] == line else 0   # a long row comes in several chunks
        out = []
        for _, w in words:
            core = re.search(r"\w(?:.*\w)?", w)
            k = spoken.find(core.group(), cur) if core else -1
            if k >= 0:
                cur = k + len(core.group())
            out.append((t, r, cols[max(0, bisect.bisect_right(starts, k if k >= 0 else cur) - 1)]))
        self.row_cursor = (line, cur)
        return out

    def add(self, audio, tokens, line=None):
        import numpy as np
        off = self.total
        words, marks = timed_words(tokens, off)
        # 16-bit, not float32: a long page is held whole for back and skip, and this halves
        # it (100 minutes of audio, about 290 MB) with no audible difference.
        self.segs.append((np.clip(audio, -1.0, 1.0) * 32767).astype(np.int16))
        self.offsets.append(off)
        self.cells.extend(self._cells_of(words, line))
        self.words.extend(words)             # before word_starts: an index the UI finds always exists
        self.word_starts.extend(w[0] for w in words)
        self.marks.extend(marks)
        self.total = off + len(audio)
        self.wake.set()

    def slice(self, pos, n):
        """Up to n samples from pos, never crossing a segment; None past what is synthesized."""
        if pos >= self.total:
            return None
        k = bisect.bisect_right(self.offsets, pos) - 1
        i = pos - self.offsets[k]
        return self.segs[k][i:i + n]

    def heard(self):
        """The sample the listener hears now. A stream starts with its buffer primed with
        silence (0.18 s on MME), so its first sample is heard one output latency after start."""
        run = self.run
        if run is None:
            return self.cursor
        origin, t = run
        return max(origin, min(origin + int((time.monotonic() - t) * SR), self.cursor))

    def word_index(self, pos):
        return bisect.bisect_right(self.word_starts, pos) - 1

    def word_start(self, pos):
        i = self.word_index(pos)
        return self.word_starts[i] if i >= 0 else pos

    def toggle_pause(self):
        self.paused = not self.paused
        self.wake.set()
        return self.paused

    def seek(self, step):
        """Back: to the start of this sentence, or the one before if this one began under
        1.5 s ago. Skip: to the next sentence; past the last one, the reading ends.
        Presses chain, so three quick backs go three sentences back."""
        here = self.seek_to if self.seek_to is not None else self.heard()
        if step < 0:
            k = bisect.bisect_right(self.marks, here - int(1.5 * SR)) - 1
            target = self.marks[max(k, 0)] if self.marks else 0
        else:
            k = bisect.bisect_right(self.marks, here + int(0.3 * SR))
            if k < len(self.marks):
                target = self.marks[k]
            elif self.synth_done:
                target = self.total
            else:
                return
        self.seek_to = target
        self.wake.set()

    def take_seek(self):
        target, self.seek_to = self.seek_to, None
        return target


class Speaker:
    """Owns the GPU pipelines and the audio output. One job at a time; a new job cancels the old."""

    def __init__(self, force_cpu=False):
        import torch
        self.device = "cpu" if force_cpu or not torch.cuda.is_available() else "cuda"
        self.pipelines = {}
        self.jobs = queue.Queue()
        self.current = None
        self.pipeline("a")
        # Warm up: the first synthesis compiles kernels and loads the voice (about 5 s).
        for _ in self._synth(Job("Warm up.", DEFAULT_VOICE, 1.0, popup=False)):
            pass
        threading.Thread(target=self._loop, daemon=True).start()

    def pipeline(self, lang):
        if lang not in self.pipelines:
            from kokoro import KPipeline
            self.pipelines[lang] = KPipeline(lang_code=lang, repo_id=REPO, device=self.device)
        return self.pipelines[lang]

    def busy(self):
        return self.current is not None or not self.jobs.empty()

    def submit(self, job):
        self.stop()
        self.jobs.put(job)

    def stop(self):
        while True:
            try:
                j = self.jobs.get_nowait()
            except queue.Empty:
                break
            j.cancel.set()
            j.done.set()
        cur = self.current
        if cur is not None:
            cur.cancel.set()
            cur.wake.set()
            return True
        return False

    def toggle_pause(self):
        """True = now paused, False = now playing, None = nothing to pause."""
        cur = self.current
        return None if cur is None else cur.toggle_pause()

    def seek(self, step):
        cur = self.current
        if cur is not None:
            cur.seek(step)

    def _synth(self, job):
        """Yield (float32 audio at 24 kHz, Kokoro tokens with word timings, the index of the
        text line it came from), one per segment."""
        import numpy as np
        pad = np.zeros(int(SR * 0.12), dtype=np.float32)
        pipe = self.pipeline(job.lang)
        for result in pipe(job.text, voice=job.voice, speed=job.rate, split_pattern=r"\n+"):
            if job.cancel.is_set():
                return
            audio = result.audio
            if audio is None:
                continue
            audio = np.concatenate([audio.detach().cpu().numpy().astype(np.float32), pad])
            yield audio, result.tokens, getattr(result, "text_index", None)

    def _loop(self):
        while True:
            job = self.jobs.get()
            if job.cancel.is_set():
                job.done.set()
                continue
            self.current = job
            try:
                self._speak(job)
            except Exception as e:  # noqa: BLE001
                job.error = f"{type(e).__name__}: {e}"
                log(f"error: {job.error}")
            finally:
                self.current = None
                job.done.set()

    def _speak(self, job):
        import numpy as np

        def produce():
            # The whole text is synthesized ahead (about 25x realtime, about 3 MB of audio a
            # minute), so back and skip can land anywhere already rendered.
            try:
                for audio, tokens, line in self._synth(job):
                    job.add(audio, tokens, line)
            except Exception as e:  # noqa: BLE001
                job.error = f"{type(e).__name__}: {e}"
            finally:
                job.synth_done = True
                job.wake.set()

        producer = threading.Thread(target=produce, daemon=True)
        producer.start()
        try:
            if job.out:
                producer.join()
                if job.segs and not job.cancel.is_set():
                    import soundfile as sf
                    audio = np.concatenate(job.segs)
                    sf.write(job.out, audio, SR)
                    job.seconds = len(audio) / SR
                return
            self._play(job)
        finally:
            # One synthesis at a time: the pipelines are not shared across threads.
            producer.join()

    def _play(self, job):
        import sounddevice as sd
        # PortAudio snapshots the device list at init: re-scan so headphones that
        # came on after the server started, or a changed default device, are used.
        try:
            sd._terminate()
            sd._initialize()
        except Exception:  # noqa: BLE001
            pass
        log(f"output device: {sd.query_devices(kind='output')['name']}")
        step = SR // 20  # 50 ms slices so pause and stop land fast
        stream = sd.OutputStream(samplerate=SR, channels=1, dtype="int16")
        latency = float(stream.latency)

        def halt(drain=False):
            """Stop the stream: drain plays what is queued, otherwise it is dropped at once."""
            if job.run is not None:
                (stream.stop if drain else stream.abort)()
                job.run = None

        try:
            while not job.cancel.is_set():
                target = job.take_seek()
                if target is not None:
                    halt()
                    job.cursor = target
                    continue
                if job.paused:
                    if job.run is not None:
                        heard = job.heard()
                        halt()
                        job.cursor = job.word_start(heard)  # resume on the word that was cut off
                    job.wake.wait(0.25)
                    job.wake.clear()
                    continue
                chunk = job.slice(job.cursor, step)
                if chunk is None:
                    if job.synth_done:
                        break
                    halt(drain=True)  # synthesis is behind: restart with a fresh clock on new audio
                    job.wake.wait(0.05)
                    job.wake.clear()
                    continue
                if job.run is None:
                    stream.start()
                    job.run = (job.cursor, time.monotonic() + latency)
                stream.write(chunk)
                job.cursor += len(chunk)
            halt(drain=not job.cancel.is_set())
        finally:
            job.seconds = job.cursor / SR
            try:
                halt()
            finally:
                stream.close()


def _mmss(samples):
    s = int(samples / SR)
    return f"{s // 60}:{s % 60:02d}"


class Popup:
    """The control popup: back a sentence, pause, skip a sentence, stop, and an RSVP word
    display that follows the audio. It runs on its own Tk thread inside the server, which
    outlives the terminal that asked for the reading. It stays
    on top and never takes keyboard focus. Click the word to pause; drag anywhere that is
    not a button to move it. Position and the word display's on/off live in .run/popup.json."""

    BG, FG, DIM, HOVER, EDGE = "#18181c", "#ececf0", "#70707a", "#2d2d36", "#3a3a44"
    PIVOT, ACCENT, TRACK = "#ff5f56", "#4ea1ff", "#2a2a31"
    PREFS = RUN / "popup.json"
    LINGER = 1.5  # seconds the popup stays after a reading ends, so back-to-back reads do not flicker
    PLAY, PAUSE, BACK, SKIP, CLOSE = "", "", "", "", ""  # Segoe MDL2 Assets

    def __init__(self, speaker):
        self.sp = speaker
        self.job = self.dismissed = self.drawn = self.hint = None
        self.shown = False
        self.last_live = 0.0
        self.grab = None
        self.clock_text = self.pause_glyph = None
        self.warned = False
        threading.Thread(target=self._main, name="popup", daemon=True).start()

    # ----- setup -----

    def _main(self):
        try:
            self._build()
        except Exception as e:  # noqa: BLE001 -- no desktop, no popup; the voice still works
            log(f"popup unavailable: {type(e).__name__}: {e}")
            return
        log("popup ready")
        self.root.after(200, self._tick)
        self.root.mainloop()

    def _build(self):
        import tkinter as tk
        import tkinter.font as tkfont
        if os.name == "nt":
            import ctypes
            try:
                ctypes.windll.shcore.SetProcessDpiAwareness(1)  # crisp text; Tk then scales points by the DPI
            except (AttributeError, OSError):
                pass
        self.prefs = self._load_prefs()
        r = self.root = tk.Tk()
        r.withdraw()
        r.title("say")
        r.overrideredirect(True)
        r.attributes("-topmost", True)
        r.configure(bg=self.BG, highlightthickness=1, highlightbackground=self.EDGE, highlightcolor=self.EDGE)
        s = self.scale = r.winfo_fpixels("1i") / 96
        self.W, self.H = int(420 * s), int(84 * s)
        families = set(r.tk.call("font", "families"))
        if "Segoe UI Semibold" in families:
            self.font = lambda size, bold=False: tkfont.Font(
                root=r, family="Segoe UI Semibold" if bold else "Segoe UI", size=size)
        else:  # off Windows: Tk maps Helvetica to the system sans
            self.font = lambda size, bold=False: tkfont.Font(
                root=r, family="Helvetica", size=size, weight="bold" if bold else "normal")
        self.f_word, self.f_word_small, self.f_ui = self.font(26, True), self.font(17, True), self.font(9)
        if "Segoe MDL2 Assets" in families:
            self.f_icon = tkfont.Font(root=r, family="Segoe MDL2 Assets", size=11)
        else:  # its icons are private-use code points: use plain Unicode media symbols
            self.PLAY, self.PAUSE, self.BACK, self.SKIP, self.CLOSE = "▶", "⏸", "⏮", "⏭", "✕"
            self.f_icon = tkfont.Font(root=r, size=12)

        self.word = tk.Canvas(r, width=self.W, height=self.H, bg=self.BG, highlightthickness=0)
        self.bar = tk.Canvas(r, width=self.W, height=max(2, round(3 * s)), bg=self.TRACK, highlightthickness=0)
        self.fill = self.bar.create_rectangle(0, 0, 0, 100, fill=self.ACCENT, width=0)
        row = tk.Frame(r, bg=self.BG)
        self.b_back = self._button(row, self.BACK, lambda: self.sp.seek(-1), "Back a sentence")
        self.b_pause = self._button(row, self.PAUSE, self.sp.toggle_pause, "Pause / resume (or click the word)")
        self.b_skip = self._button(row, self.SKIP, lambda: self.sp.seek(+1), "Skip a sentence")
        self._button(row, self.CLOSE, self._dismiss, "Stop and close", side="right")
        self._button(row, "Aa", self._toggle_words, "Word display on / off", side="right", font=self.f_ui)
        self.clock = tk.Label(row, text="", font=self.f_ui, fg=self.DIM, bg=self.BG, anchor="w", padx=int(8 * s))
        self.clock.pack(side="left", fill="x", expand=True)
        if self.prefs.get("words", True):
            self.word.pack(side="top")
        self.bar.pack(side="top", fill="x")
        row.pack(side="top", fill="x")
        self.row = row
        self.panel = TablePanel(self)
        for w in (self.word, self.bar, row, self.clock, self.panel.c):
            w.bind("<ButtonPress-1>", self._press)
            w.bind("<B1-Motion>", self._drag)
            w.bind("<ButtonRelease-1>", self._release)
        self._draw_guides()

    def _button(self, parent, glyph, action, hint, fg=None, side="left", font=None):
        import tkinter as tk
        b = tk.Label(parent, text=glyph, font=font or self.f_icon, fg=fg or self.FG, bg=self.BG,
                     width=4, pady=int(6 * self.scale))

        def release(e):
            if 0 <= e.x < b.winfo_width() and 0 <= e.y < b.winfo_height():
                action()
        b.bind("<Enter>", lambda e: (b.configure(bg=self.HOVER), self._set_hint(hint)))
        b.bind("<Leave>", lambda e: (b.configure(bg=self.BG), self._set_hint(None)))
        b.bind("<ButtonRelease-1>", release)
        b.pack(side=side)
        return b

    def _draw_guides(self):
        """Spritz-style rails: two faint lines with a notch over the focus letter."""
        c, s = self.word, self.scale
        x = self.W * 0.38
        for y, notch in ((self.H * 0.16, 1), (self.H * 0.84, -1)):
            c.create_line(self.W * 0.06, y, self.W * 0.94, y, fill=self.TRACK, width=max(1, round(s)))
            c.create_line(x, y, x, y + notch * 7 * s, fill=self.DIM, width=max(1, round(s)))

    # ----- the loop -----

    def _tick(self):
        try:
            self._update()
        except Exception as e:  # noqa: BLE001
            if not self.warned:
                log(f"popup error: {type(e).__name__}: {e}")
                self.warned = True
        # 16 ms while the table panel is up, so its highlight glides; 30 ms is plenty for words.
        self.root.after(16 if self.panel.shown else 30 if self.shown else 150, self._tick)

    def _update(self):
        job = self.sp.current
        now = time.monotonic()
        if job is not None and job.popup and not job.out and job is not self.dismissed:
            self.last_live = now
            if job is not self.job:
                self.job, self.drawn = job, None
            if not self.shown:
                self._show()
            self._render(job)
        elif self.shown and now - self.last_live > self.LINGER:
            self._hide()

    def _render(self, job):
        heard = job.heard()
        i = job.word_index(heard)
        text = job.words[i][1] if i >= 0 else ("" if job.words else "…")
        key = (id(job), i, text, job.paused)
        if key != self.drawn:
            self._draw_word(text, job.paused, waiting=not job.words)
            self.drawn = key
        self.panel.update(job, job.cells[i] if 0 <= i < len(job.cells) else None)
        total = job.total
        self.bar.coords(self.fill, 0, 0, int(self.bar.winfo_width() * (heard / total if total else 0)), 100)
        glyph = self.PLAY if job.paused else self.PAUSE
        if glyph != self.pause_glyph:
            self.b_pause.configure(text=glyph)
            self.pause_glyph = glyph
        clock = f"{_mmss(heard)} / {_mmss(total)}" + ("" if job.synth_done else "+")
        if job.paused:
            clock += "   paused"
        self._set_clock(clock)

    def _draw_word(self, text, paused, waiting=False):
        """One word, its focus letter red and fixed under the notch (the optimal
        recognition point: about a third in), so the eye never has to move."""
        c, s = self.word, self.scale
        c.delete("w")
        if not text:
            return
        core = re.search(r"\w(?:.*\w)?", text)
        lead, n = (core.start(), len(core.group())) if core else (0, len(text))
        k = min(len(text) - 1, lead + (0 if n <= 1 else 1 if n <= 5 else 2 if n <= 9 else 3 if n <= 13 else 4))
        left, piv, right = text[:k], text[k], text[k + 1:]
        x, y, pad = self.W * 0.38, self.H / 2, 10 * s
        for font in (self.f_word, self.f_word_small):
            half = font.measure(piv) / 2
            if font.measure(left) + half <= x - pad and font.measure(right) + half <= self.W - x - pad:
                break
        fg = self.DIM if paused or waiting else self.FG
        c.create_text(x - half, y, text=left, anchor="e", font=font, fill=fg, tags="w")
        c.create_text(x, y, text=piv, anchor="center", font=font, fill=fg if waiting else self.PIVOT, tags="w")
        c.create_text(x + half, y, text=right, anchor="w", font=font, fill=fg, tags="w")

    def _set_clock(self, text):
        self.clock_text = text
        if self.hint is None and self.clock.cget("text") != text:
            self.clock.configure(text=text)

    def _set_hint(self, hint):
        self.hint = hint
        self.clock.configure(text=hint if hint is not None else (self.clock_text or ""))

    # ----- show, hide, move -----

    def _show(self):
        r = self.root
        x, y = self._place()
        r.geometry(f"+{x}+{y}")
        r.deiconify()
        r.attributes("-topmost", True)
        self._win32_style()
        self.shown = True

    def _hide(self):
        self.panel.hide()
        self.root.withdraw()
        self.shown = False

    def _dismiss(self):
        """The X: silence and close at once. Closing the only control surface while the voice
        keeps going leaves nothing to press, so the X never does that."""
        self.dismissed = self.sp.current  # the job lives a few ms after stop: do not re-show for it
        self.sp.stop()
        self._hide()

    def _toggle_words(self):
        self.prefs["words"] = not self.prefs.get("words", True)
        if self.prefs["words"]:
            self.word.pack(side="top", before=self.bar)
            self.drawn = None
        else:
            self.word.pack_forget()
        self._save_prefs()

    def _press(self, e):
        self.grab = (e.x_root, e.y_root, self.root.winfo_x(), self.root.winfo_y(), e.widget, False)

    def _drag(self, e):
        if not self.grab:
            return
        x0, y0, wx, wy, widget, moved = self.grab
        dx, dy = e.x_root - x0, e.y_root - y0
        if moved or abs(dx) + abs(dy) > 4 * self.scale:
            self.grab = (x0, y0, wx, wy, widget, True)
            self.root.geometry(f"+{wx + dx}+{wy + dy}")
            self.panel.place(wx + dx, wy + dy)

    def _release(self, e):
        grab, self.grab = self.grab, None
        if not grab:
            return
        if grab[5]:
            self.prefs["x"], self.prefs["y"] = self.root.winfo_x(), self.root.winfo_y()
            self._save_prefs()
        elif grab[4] in (self.word, self.panel.c):
            self.sp.toggle_pause()

    def _place(self):
        """The saved spot if it is still on a monitor (docks come and go), else bottom center."""
        r = self.root
        r.update_idletasks()
        w, h = r.winfo_reqwidth(), r.winfo_reqheight()
        x, y = self.prefs.get("x"), self.prefs.get("y")
        if isinstance(x, int) and isinstance(y, int) and self._on_screen(x + w // 2, y + h // 2):
            return x, y
        left, top, right, bottom = self._work_area()
        return left + (right - left - w) // 2, bottom - h - int(56 * self.scale)

    # ----- Windows -----

    def _win32_style(self, win=None, layered=False):
        """No activation (clicks never steal keyboard focus), no taskbar button, round corners.
        layered: also WS_EX_LAYERED, for a window that fades. Returns the HWND (None off Windows)."""
        if os.name != "nt":
            return None
        import ctypes
        import ctypes.wintypes as wt
        u = ctypes.windll.user32
        u.GetAncestor.restype = wt.HWND
        u.GetAncestor.argtypes = [wt.HWND, ctypes.c_uint]
        u.GetWindowLongPtrW.restype = ctypes.c_ssize_t
        u.GetWindowLongPtrW.argtypes = [wt.HWND, ctypes.c_int]
        u.SetWindowLongPtrW.argtypes = [wt.HWND, ctypes.c_int, ctypes.c_ssize_t]
        hwnd = u.GetAncestor((win or self.root).winfo_id(), 2)  # GA_ROOT: Tk's wrapper window
        if not hwnd:
            return None
        ex = u.GetWindowLongPtrW(hwnd, -20)  # GWL_EXSTYLE
        want = ex | 0x08000000 | 0x80 | (0x80000 if layered else 0)  # NOACTIVATE | TOOLWINDOW | LAYERED
        if want != ex:
            u.SetWindowLongPtrW(hwnd, -20, want)
        try:
            pref = ctypes.c_int(2)  # DWMWA_WINDOW_CORNER_PREFERENCE = DWMWCP_ROUND (Windows 11)
            ctypes.windll.dwmapi.DwmSetWindowAttribute(wt.HWND(hwnd), 33, ctypes.byref(pref), 4)
        except (AttributeError, OSError):
            pass
        return hwnd

    def _monitor_area(self, x, y):
        """The work area (screen minus taskbar) of the monitor nearest x, y."""
        if os.name == "nt":
            import ctypes
            import ctypes.wintypes as wt

            class MONITORINFO(ctypes.Structure):
                _fields_ = [("cbSize", wt.DWORD), ("rcMonitor", wt.RECT), ("rcWork", wt.RECT), ("dwFlags", wt.DWORD)]
            u = ctypes.windll.user32
            u.MonitorFromPoint.restype = ctypes.c_void_p
            u.MonitorFromPoint.argtypes = [wt.POINT, wt.DWORD]
            u.GetMonitorInfoW.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
            mi = MONITORINFO(cbSize=ctypes.sizeof(MONITORINFO))
            mon = u.MonitorFromPoint(wt.POINT(int(x), int(y)), 2)  # MONITOR_DEFAULTTONEAREST
            if mon and u.GetMonitorInfoW(mon, ctypes.byref(mi)):
                return mi.rcWork.left, mi.rcWork.top, mi.rcWork.right, mi.rcWork.bottom
        return self._work_area()

    def _on_screen(self, x, y):
        if os.name != "nt":
            return 0 <= x < self.root.winfo_screenwidth() and 0 <= y < self.root.winfo_screenheight()
        import ctypes
        import ctypes.wintypes as wt
        u = ctypes.windll.user32
        u.MonitorFromPoint.restype = ctypes.c_void_p
        u.MonitorFromPoint.argtypes = [wt.POINT, wt.DWORD]
        return bool(u.MonitorFromPoint(wt.POINT(x, y), 0))  # MONITOR_DEFAULTTONULL

    def _work_area(self):
        if os.name == "nt":
            import ctypes
            import ctypes.wintypes as wt
            rc = wt.RECT()
            if ctypes.windll.user32.SystemParametersInfoW(0x30, 0, ctypes.byref(rc), 0):  # SPI_GETWORKAREA
                return rc.left, rc.top, rc.right, rc.bottom
        return 0, 0, self.root.winfo_screenwidth(), self.root.winfo_screenheight()

    def _load_prefs(self):
        try:
            return json.loads(self.PREFS.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}

    def _save_prefs(self):
        try:
            RUN.mkdir(exist_ok=True)
            self.PREFS.write_text(json.dumps(self.prefs), encoding="utf-8")
        except OSError:
            pass


def _mix(a, b, t):
    """Color a moved toward color b by t (0 to 1); both '#rrggbb'."""
    a, b = int(a[1:], 16), int(b[1:], 16)
    return "#" + "".join(f"{round(((a >> s) & 255) * (1 - t) + ((b >> s) & 255) * t):02x}" for s in (16, 8, 0))


def _rounded(x1, y1, x2, y2, r):
    """A smoothed canvas polygon's points for a rectangle with round corners (doubled
    points keep the straight edges straight)."""
    r = max(0.0, min(r, (x2 - x1) / 2, (y2 - y1) / 2))
    return (x1 + r, y1, x1 + r, y1, x2 - r, y1, x2 - r, y1, x2, y1, x2, y1 + r, x2, y1 + r,
            x2, y2 - r, x2, y2 - r, x2, y2, x2 - r, y2, x2 - r, y2, x1 + r, y2, x1 + r, y2,
            x1, y2, x1, y2 - r, x1, y2 - r, x1, y1 + r, x1, y1 + r, x1, y1)


class TablePanel:
    """The table being read, in its own small window just above the popup. Speech flattens
    a table into comma lists and loses the columns; this puts the grid back for as long as
    it is read. It is a still map, not a second thing to follow: the RSVP word stays the
    focus, and a soft highlight glides to the cell the voice is in. It fades in on the
    table's first word and out shortly after its last. Long tables scroll to keep the
    current row in view; long cells wrap to two lines and then trail off."""

    ROWS = 6                        # body rows in view before the table scrolls
    LINGER = 0.9                    # seconds after the table's last word before it fades
    FADE_IN, FADE_OUT = 0.16, 0.3   # seconds
    GLIDE = 0.05                    # easing time constant of the highlight and the scroll, seconds
    OPACITY = 0.97

    def __init__(self, popup):
        import tkinter as tk
        P = Popup
        self.p, self.s = popup, popup.scale
        self.win = w = tk.Toplevel(popup.root)
        w.withdraw()
        w.overrideredirect(True)
        w.attributes("-topmost", True)
        w.configure(bg=P.BG, highlightthickness=1, highlightbackground=P.EDGE, highlightcolor=P.EDGE)
        self.c = tk.Canvas(w, bg=P.BG, highlightthickness=0, width=1, height=1)
        self.c.pack()
        self.f_cell, self.f_head = popup.font(10), popup.font(9, True)
        self.c_rest = _mix(P.FG, P.BG, 0.45)    # rows not being read
        self.c_row = _mix(P.FG, P.BG, 0.22)     # the row being read
        self.c_band = _mix(P.BG, P.FG, 0.05)    # its background
        self.c_pill = _mix(P.BG, P.ACCENT, 0.22)  # the cell being read
        self.shown, self.hwnd = False, None
        self.key = self.at = self.geo = None
        self.alpha = self.want = 0.0
        self.last_in = self.t_prev = 0.0
        self.size, self.head = (1, 1), 0
        self.scroll = self.scroll_to = 0.0
        self.hl = None                  # [band rect, pill rect] now, body coordinates
        self.hl_to = None               # where they are gliding
        self.mcache, self.made, self.texts = {}, set(), {}
        self._prime()

    # ----- per tick -----

    def update(self, job, ref):
        """ref: (table, row, column) of the word being heard, or None outside a table."""
        now = time.monotonic()
        dt, self.t_prev = min(0.1, now - self.t_prev), now
        if ref is not None:
            t, r, col = ref
            if self.key != (id(job), t):
                self._build(job.tables[t])
                self.key = (id(job), t)
            self.last_in, self.want = now, 1.0
            if (r, col) != self.at:
                self._focus(r, col)
        elif now - self.last_in > self.LINGER:
            self.want = 0.0
        if self.want and not self.shown:
            self._show()
        if not self.shown:
            return
        self._glide(dt)
        a = self.alpha
        if self.want > a:
            a = min(self.want, a + dt / self.FADE_IN)
        elif self.want < a:
            a = max(self.want, a - dt / self.FADE_OUT)
        if a != self.alpha:
            self.alpha = a
            self._opacity(a * a * (3 - 2 * a) * self.OPACITY)   # smoothstep
        if a == 0.0 and not self.want:
            self.hide()
        else:
            self.place()

    def hide(self):
        if self.shown:
            self.win.withdraw()
        self.shown, self.alpha, self.want = False, 0.0, 0.0

    def _prime(self):
        """Map it once off-screen to give it its window styles and zero opacity, so even
        the first fade-in starts from nothing instead of flashing in at full strength."""
        self.win.geometry("+-32000+-32000")
        self.win.deiconify()
        self.win.update_idletasks()
        self.hwnd = self.p._win32_style(self.win, layered=True)
        self._opacity(0.0)
        self.win.withdraw()

    def _show(self):
        self.alpha = 0.0
        self._opacity(0.0)
        self.geo = None
        self.place()
        self.win.deiconify()
        self.hwnd = self.p._win32_style(self.win, layered=True)
        self._opacity(0.0)
        self.shown = True

    def _opacity(self, a):
        if self.hwnd:
            import ctypes
            import ctypes.wintypes as wt
            f = ctypes.windll.user32.SetLayeredWindowAttributes
            f.argtypes = [wt.HWND, wt.DWORD, ctypes.c_ubyte, wt.DWORD]
            f(self.hwnd, 0, int(round(a * 255)), 2)  # LWA_ALPHA
        elif os.name != "nt":
            try:
                self.win.attributes("-alpha", a)
            except Exception:  # noqa: BLE001 -- no compositor: it just appears
                pass

    def place(self, rx=None, ry=None):
        """Centered just above the popup, or below it when there is no room above."""
        root = self.p.root
        rx = root.winfo_x() if rx is None else rx
        ry = root.winfo_y() if ry is None else ry
        rw, rh = root.winfo_width(), root.winfo_height()
        w, h = self.size
        if (rx, ry, rw, rh, w, h) == self.geo:
            return
        self.geo = (rx, ry, rw, rh, w, h)
        left, top, right, bottom = self.p._monitor_area(rx + rw // 2, ry + rh // 2)
        x = max(left, min(rx + (rw - w) // 2, right - w))
        gap = int(8 * self.s)
        y = ry - gap - h if ry - gap - h >= top else ry + rh + gap
        self.win.geometry(f"+{x}+{y}")

    # ----- layout -----

    def _m(self, font, text):
        """The width of text: its characters' widths added up, each measured once. Tk's
        own measure is a Tcl round trip per call, and wrapping a big table makes thousands."""
        widths = self.mcache.setdefault(str(font), {})
        w = 0
        for ch in text:
            x = widths.get(ch)
            if x is None:
                x = widths[ch] = font.measure(ch)
            w += x
        return w

    def _wrap(self, text, font, width, lines=2):
        """Greedy word wrap to at most `lines` lines; whatever does not fit trails off in an ellipsis."""
        if self._m(font, text) <= width:
            return [text]
        out = []
        for word in text.split():
            if out and self._m(font, out[-1] + " " + word) <= width:
                out[-1] += " " + word
            else:
                out.append(word)
        if len(out) > lines:
            out = out[:lines - 1] + [" ".join(out[lines - 1:])]
        return [self._clip(s, font, width) for s in out] or [""]

    def _clip(self, text, font, width):
        if self._m(font, text) <= width:
            return text
        lo, hi = 0, len(text)
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if self._m(font, text[:mid].rstrip() + "…") <= width:
                lo = mid
            else:
                hi = mid - 1
        return text[:lo].rstrip() + "…"

    @staticmethod
    def _fit(want, room):
        """Column widths: each its natural width, the widest trimmed to a common cap when
        they do not all fit in `room`."""
        if sum(want) <= room:
            return list(want)
        lo, hi = 0.0, max(want)
        for _ in range(30):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if sum(min(w, mid) for w in want) <= room else (lo, mid)
        return [min(w, lo) for w in want]

    def _build(self, table):
        """Lay the table out: column widths, every row's wrapped text and height. Canvas
        items are made only for rows near the view (_ensure), so a 300-row table costs
        about what a 20-row one does when it appears."""
        P, c, s = Popup, self.c, self.s
        c.delete("all")
        rows = [list(r) for r in table["rows"]]
        ncol = max(len(r) for r in rows)
        rows = [r + [""] * (ncol - len(r)) for r in rows]
        head = self.head = 1 if table.get("head") else 0
        pad, gap, self.vpad = 14 * s, 18 * s, 4 * s

        def font(r):
            return self.f_head if r < head else self.f_cell
        want = [max(28 * s, max(min(self._m(font(r), row[k]), 240 * s) for r, row in enumerate(rows)))
                for k in range(ncol)]
        left, _, right, _ = self.p._monitor_area(self.p.root.winfo_x(), self.p.root.winfo_y())
        room = min(1000 * s, (right - left) * 0.8) - 2 * pad - gap * (ncol - 1)
        widths = self._fit(want, max(room, 28 * s * ncol))
        inner = sum(widths) + gap * (ncol - 1)
        W = max(self.p.W, inner + 2 * pad)
        stretch = (W - 2 * pad - gap * (ncol - 1)) / sum(widths)   # a narrow table fills the popup's width
        widths = [w * stretch for w in widths]
        xs = [pad + sum(widths[:k]) + gap * k for k in range(ncol)]
        self.cols = list(zip(xs, widths))
        line = {str(f): f.metrics("linespace") for f in (self.f_head, self.f_cell)}
        self.texts = {}
        for r, row in enumerate(rows):
            self.texts[r] = [self._wrap(row[k], font(r), widths[k]) for k in range(ncol)]

        def height(r):
            return max(len(t) for t in self.texts[r]) * line[str(font(r))] + 2 * self.vpad

        # Stacking, bottom to top: highlight, body rows, masks (clip the scrolled body), header.
        self.band = c.create_polygon(0, 0, 0, 0, smooth=True, fill=self.c_band, outline="", state="hidden")
        self.pill = c.create_polygon(0, 0, 0, 0, smooth=True, fill=self.c_pill, outline="", state="hidden")
        top = 8 * s
        self.body_top = body_top = top + (height(0) + 3 * s if head else 0)
        self.row_y, y = {}, 0.0
        for r in range(head, len(rows)):
            self.row_y[r] = (y, y + height(r))
            y = self.row_y[r][1]
        self.body_h = y
        self.tops = [self.row_y[r][0] for r in range(head, len(rows))]
        self.bottoms = [self.row_y[r][1] for r in range(head, len(rows))]
        self.view_h = min(y, self.ROWS * (line[str(self.f_cell)] + 2 * self.vpad))
        H = body_top + self.view_h + 8 * s
        self.top_mask = c.create_rectangle(0, 0, W, body_top, fill=P.BG, width=0, tags="mask")
        # The bottom mask's top edge follows the scroll so a row is shown whole or not at all.
        self.foot = c.create_rectangle(0, body_top + self.view_h, W, H + 2, fill=P.BG, width=0, tags="mask")
        if head:
            self._make(0, top, ("head",))
            c.create_line(pad - 4 * s, body_top - 2 * s, W - pad + 4 * s, body_top - 2 * s,
                          fill=P.TRACK, width=max(1, round(s)), tags="head")
        self.thumb = None
        if self.body_h > self.view_h + 1:   # a slim scroll position mark at the right edge
            x = W - 3 * s
            c.create_line(x, body_top, x, body_top + self.view_h, fill=P.TRACK, width=max(2, round(2 * s)))
            self.thumb = c.create_line(x, 0, x, 0, fill=P.DIM, width=max(2, round(2 * s)))
        c.configure(width=int(W), height=int(H))
        self.size = (int(W) + 2, int(H) + 2)   # plus the 1 px border
        self.scroll = self.scroll_to = 0.0
        self.hl = self.hl_to = None
        self.at, self.geo = None, None
        self.made = set()
        self._ensure(0.0, 2 * self.view_h)
        self._edges()

    def _make(self, r, y, tags):
        f, fill = (self.f_head, Popup.DIM) if r < self.head else (self.f_cell, self.c_rest)
        for k, (x, _) in enumerate(self.cols):
            self.c.create_text(x, y + self.vpad, text="\n".join(self.texts[r][k]), anchor="nw", font=f,
                               fill=fill, tags=tags + (f"r{r}", f"c{r}_{k}"))

    def _ensure(self, a, b):
        """Make the canvas items of the body rows that meet [a, b] (body coordinates)."""
        for i in range(bisect.bisect_right(self.bottoms, a), bisect.bisect_left(self.tops, b)):
            r = i + self.head
            if r not in self.made:
                self.made.add(r)
                self._make(r, self.body_top + self.tops[i] - self.scroll, ("body",))
                self.c.tag_lower(f"r{r}", self.top_mask)   # under the masks and the header

    # ----- highlight and scroll -----

    def _focus(self, r, col):
        P, c, s = Popup, self.c, self.s
        body = r >= self.head
        stop = 0.0
        if body:
            # Keep the row about a third of the way down the view, the rows to come below
            # it, and a whole row at the top (the scroll stops on a row's top edge).
            top, bot = self.row_y[r]
            ideal = max(0.0, min(top - (self.view_h - (bot - top)) * 0.35, self.body_h - self.view_h))
            stop = self.tops[max(0, bisect.bisect_right(self.tops, ideal + 0.5) - 1)]
            if bot - stop > self.view_h + 0.5:      # that would push this row out the bottom
                stop = self.tops[bisect.bisect_left(self.tops, bot - self.view_h - 0.5)]
        # Appearing, or a long jump (back or skip across many rows): cut, do not scroll a blur.
        jump = self.alpha == 0.0 or abs(stop - self.scroll) > 2 * self.view_h
        if jump:
            self._move_body(stop)
        self.scroll_to = stop
        self._ensure(min(self.scroll, stop) - self.view_h, max(self.scroll, stop) + 2 * self.view_h)
        if self.at is not None:
            pr = self.at[0]
            c.itemconfigure(f"r{pr}", fill=P.DIM if pr < self.head else self.c_rest)
        c.itemconfigure(f"r{r}", fill=P.DIM if not body else self.c_row)
        c.itemconfigure(f"c{r}_{col}", fill=P.FG)
        self.at = (r, col)
        if not body:                 # the header is read: brighten its cell, no highlight
            c.itemconfigure(self.band, state="hidden")
            c.itemconfigure(self.pill, state="hidden")
            self.hl = self.hl_to = None
            return
        x, w = self.cols[col]
        W = self.size[0] - 2
        self.hl_to = [[5 * s, top, W - 5 * s, bot],
                      [x - 7 * s, top + 1.5 * s, x + w + 7 * s, bot - 1.5 * s]]
        if self.hl is None or jump:  # first highlight or a jump: appear in place, no glide
            self.hl = [list(b) for b in self.hl_to]
            c.itemconfigure(self.band, state="normal")
            c.itemconfigure(self.pill, state="normal")
            self._draw_hl()

    def _glide(self, dt):
        """One frame of easing: every moving edge covers the same share of its remaining way."""
        k = 1 - math.exp(-dt / self.GLIDE)
        moved = self.scroll != self.scroll_to
        if moved:
            d = self.scroll_to - self.scroll
            self._move_body(self.scroll_to if abs(d) < 0.5 else self.scroll + d * k)
        if self.hl is not None and self.hl_to is not None and self.hl != self.hl_to:
            for now, to in zip(self.hl, self.hl_to):
                for i in range(4):
                    d = to[i] - now[i]
                    now[i] = to[i] if abs(d) < 0.5 else now[i] + d * k
            moved = True
        if moved:
            self._draw_hl()

    def _move_body(self, y):
        self.c.move("body", 0, -(y - self.scroll))
        self.scroll = y
        self._edges()

    def _draw_hl(self):
        if self.hl is None:
            return
        dy = self.body_top - self.scroll
        (bx1, by1, bx2, by2), (px1, py1, px2, py2) = self.hl
        s = self.s
        self.c.coords(self.band, *_rounded(bx1, by1 + dy, bx2, by2 + dy, 6 * s))
        self.c.coords(self.pill, *_rounded(px1, py1 + dy, px2, py2 + dy, 5 * s))

    def _edges(self):
        """After a scroll: hide the row cut by the bottom edge, move the position mark."""
        W, H = self.size[0] - 2, self.size[1] - 2
        k = bisect.bisect_right(self.bottoms, self.scroll + self.view_h + 0.5) - 1
        cut = self.bottoms[k] - self.scroll if k >= 0 else self.view_h
        self.c.coords(self.foot, 0, self.body_top + min(cut, self.view_h), W, H + 2)
        if self.thumb is not None:
            y1 = self.body_top + self.scroll / self.body_h * self.view_h
            x = W - 3 * self.s
            self.c.coords(self.thumb, x, y1, x, y1 + self.view_h / self.body_h * self.view_h)


def log(msg):
    line = f"{time.strftime('%H:%M:%S')} {msg}"
    print(line, flush=True)


def handle(conn, speaker, state):
    try:
        conn.settimeout(30)
        buf = b""
        while not buf.endswith(b"\n"):
            chunk = conn.recv(1 << 16)
            if not chunk:
                break
            buf += chunk
        req = json.loads(buf.decode("utf-8", "replace") or "{}")
        cmd = req.get("cmd")
        conn.settimeout(None)
        if cmd == "ping":
            reply = {"ok": True}
        elif cmd == "status":
            cur = speaker.current
            reply = {"ok": True, "device": speaker.device, "speaking": speaker.busy(),
                     "paused": bool(cur and cur.paused),
                     "voices_loaded": sorted(speaker.pipelines), "pid": os.getpid(),
                     "up_min": round((time.time() - state["t0"]) / 60, 1), "idle_min": IDLE_MIN}
        elif cmd == "stop":
            reply = {"ok": True, "stopped": speaker.stop()}
        elif cmd == "pause":
            reply = {"ok": True, "paused": speaker.toggle_pause()}
        elif cmd == "quit":
            speaker.stop()
            state["quit"] = True
            reply = {"ok": True}
            conn.sendall((json.dumps(reply) + "\n").encode())
            conn.close()
            state["srv"].close()  # makes the accept loop raise and exit at once
            return
        elif cmd == "say":
            job = Job(req["text"], req.get("voice", DEFAULT_VOICE), float(req.get("rate", 1.0)), req.get("out"),
                      popup=req.get("popup", True), tables=req.get("tables") if TABLES else None)
            words = len(job.text.split())
            log(f"say {words} words, {job.voice}, rate {job.rate}" + (f", out {job.out}" if job.out else ""))
            speaker.submit(job)
            if req.get("wait") or job.out:
                job.done.wait()
                reply = {"ok": job.error is None, "error": job.error, "words": words,
                         "seconds": round(job.seconds, 1), "cancelled": job.cancel.is_set()}
            else:
                reply = {"ok": True, "words": words}
        else:
            reply = {"ok": False, "error": f"unknown cmd {cmd!r}"}
        conn.sendall((json.dumps(reply) + "\n").encode())
    except Exception as e:  # noqa: BLE001
        log(f"handler error: {type(e).__name__}: {e}")
    finally:
        conn.close()


def serve(force_cpu=False):
    import logging
    import warnings
    warnings.filterwarnings("ignore")
    logging.getLogger("torch.distributed.elastic.multiprocessing.redirects").setLevel(logging.ERROR)
    RUN.mkdir(exist_ok=True)
    PIDFILE.write_text(str(os.getpid()))
    t0 = time.time()
    log(f"loading Kokoro on {'cpu' if force_cpu else 'cuda if available'} (pid {os.getpid()})")
    speaker = Speaker(force_cpu)
    if POPUP:
        Popup(speaker)
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    if os.name != "nt":
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", PORT))
    srv.listen(8)
    srv.settimeout(2.0)
    log(f"ready on 127.0.0.1:{PORT}, device {speaker.device}, load {time.time() - t0:.1f}s, idle exit {IDLE_MIN:g} min")
    state = {"t0": t0, "quit": False, "srv": srv}
    last = time.time()
    try:
        while not state["quit"]:
            try:
                conn, _ = srv.accept()
            except socket.timeout:
                if not speaker.busy() and time.time() - last > IDLE_MIN * 60:
                    log("idle, exiting")
                    break
                continue
            except OSError:
                break  # listening socket closed by --quit
            last = time.time()
            threading.Thread(target=handle, args=(conn, speaker, state), daemon=True).start()
    except KeyboardInterrupt:
        pass
    finally:
        srv.close()
        try:
            if PIDFILE.read_text().strip() == str(os.getpid()):
                PIDFILE.unlink()
        except OSError:
            pass
        log("bye")
        os._exit(0)


# ---------- client ----------

def request(msg, connect_timeout=2.0):
    s = socket.create_connection(("127.0.0.1", PORT), timeout=connect_timeout)
    try:
        s.sendall((json.dumps(msg) + "\n").encode())
        s.settimeout(None)
        buf = b""
        while not buf.endswith(b"\n"):
            chunk = s.recv(1 << 16)
            if not chunk:
                break
            buf += chunk
        return json.loads(buf.decode("utf-8", "replace") or "{}")
    finally:
        s.close()


def server_alive():
    try:
        return request({"cmd": "ping"}).get("ok", False)
    except OSError:
        return False


def _pid_is_our_python(pid: int) -> bool:
    """True only if PID is our server (guards against PID reuse): on Windows this venv's
    python.exe, on Linux a process whose command line runs say.py --serve, elsewhere never."""
    if os.name != "nt":
        try:
            cmd = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
        except OSError:
            return False
        return b"--serve" in cmd and any(c.endswith(b"say.py") for c in cmd)
    import ctypes
    import ctypes.wintypes as wt
    k32 = ctypes.windll.kernel32
    h = k32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
    if not h:
        return False
    try:
        buf = ctypes.create_unicode_buffer(1024)
        size = wt.DWORD(1024)
        if not k32.QueryFullProcessImageNameW(h, 0, buf, ctypes.byref(size)):
            return False
        return Path(buf.value).resolve() == Path(sys.executable).resolve()
    finally:
        k32.CloseHandle(h)


def kill_stale_server():
    try:
        pid = int(PIDFILE.read_text().strip())
    except (OSError, ValueError):
        return False
    if pid != os.getpid() and _pid_is_our_python(pid):
        try:
            os.kill(pid, signal.SIGTERM)
            return True
        except OSError:
            pass
    return False


def broker_start(quiet=False):
    """Ask SAY_BROKER to start the server, so its parent is a process that outlives any
    terminal. Some terminals (Orca) kill everything a tab started when the tab closes and
    refuse to let a child break away, which killed the warm server whenever a Read aloud
    button closed its tab. True once the server answers."""
    import urllib.request
    if not BROKER:
        return False
    try:
        req = urllib.request.Request(BROKER, data=b"", method="POST")
        with urllib.request.urlopen(req, timeout=3) as r:
            if not json.loads(r.read().decode("utf-8", "replace") or "{}").get("ok"):
                return False
    except (OSError, ValueError):
        return False
    if not quiet:
        print("say: starting the GPU server via SAY_BROKER (first use, about 10-40 s)...", file=sys.stderr, flush=True)
    deadline = time.time() + 180
    while time.time() < deadline:
        time.sleep(0.5)
        if server_alive():
            return True
    return False


def ensure_server(force_cpu=False, quiet=False, use_broker=True):
    if server_alive():
        return
    if use_broker and not force_cpu and broker_start(quiet):
        return
    RUN.mkdir(exist_ok=True)
    kill_stale_server()
    if not quiet:
        print("say: starting the GPU server (first use, about 10-40 s)...", file=sys.stderr, flush=True)
    # Every say.conf line is already in os.environ, so the server inherits the knobs and
    # anything else put there (a process label a dashboard reads, say).
    env = {**os.environ, "PYTHONUNBUFFERED": "1"}
    flags = 0
    if os.name == "nt":
        # Why: a hidden console, not DETACHED_PROCESS. The venv's python.exe is a stub that
        # runs the real interpreter as a console child; with no console to inherit, Windows
        # opened a new one for it, a visible Windows Terminal window, and closing that
        # window aborted the server mid-sentence (torch's Fortran runtime exits on a
        # console close event).
        flags = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW
    with open(LOGFILE, "w", encoding="utf-8") as logf:
        proc = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "--serve"] + (["--cpu"] if force_cpu else []),
                                stdin=subprocess.DEVNULL, stdout=logf, stderr=subprocess.STDOUT,
                                env=env, creationflags=flags, close_fds=True,
                                start_new_session=os.name != "nt")  # POSIX: survive the terminal's hangup
    deadline = time.time() + 180
    while time.time() < deadline:
        time.sleep(0.5)
        if server_alive():
            return
        if proc.poll() is not None:
            sys.exit(f"say: server exited with {proc.returncode}, see {LOGFILE}")
    sys.exit(f"say: server did not come up in time, see {LOGFILE}")


# ---------- main ----------

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("text", nargs="*", help="words to speak (or pipe text in, or use --file)")
    ap.add_argument("-f", "--file", help="read text from this file")
    ap.add_argument("-v", "--voice", default=VOICE, help=f"voice id (default {VOICE}, SAY_VOICE); see --list-voices")
    ap.add_argument("-r", "--rate", type=float, default=RATE, help=f"speed multiplier (default {RATE:g}, SAY_RATE)")
    ap.add_argument("-w", "--wait", action="store_true", help="block until the audio finishes")
    ap.add_argument("-o", "--out", help="write a 24 kHz WAV here instead of playing")
    ap.add_argument("--raw", action="store_true", help="skip the Markdown and HTML cleanup: speak the text as is")
    ap.add_argument("--print", action="store_true", help="print the text that would be spoken, do not speak")
    ap.add_argument("--cpu", action="store_true", help="start the server on the CPU instead of CUDA")
    ap.add_argument("-q", "--quiet", action="store_true", help="no status lines")
    ap.add_argument("--list-voices", action="store_true")
    ap.add_argument("--stop", action="store_true", help="silence a running say")
    ap.add_argument("--pause", action="store_true", help="pause, or resume a paused reading")
    ap.add_argument("--no-popup", action="store_true", help="speak without the control popup")
    ap.add_argument("--status", action="store_true", help="server state")
    ap.add_argument("--quit", action="store_true", help="shut the server down (frees the GPU)")
    ap.add_argument("--serve", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--start", action="store_true", help=argparse.SUPPRESS)  # what a SAY_BROKER runs
    args = ap.parse_args()

    if args.serve:
        serve(args.cpu)
        return 0
    if args.start:
        ensure_server(args.cpu, quiet=True, use_broker=False)
        return 0
    if args.list_voices:
        for k, v in VOICES.items():
            print(f"{k:12s} {v}" + ("  (default)" if k == VOICE else ""))
        return 0
    if args.status:
        if not server_alive():
            print("say: server not running")
            return 0
        s = request({"cmd": "status"})
        print(f"say: server pid {s['pid']} on {s['device']}, up {s['up_min']} min, "
              f"{'paused' if s.get('paused') else 'speaking' if s['speaking'] else 'idle'}, "
              f"voices {','.join(s['voices_loaded'])}, "
              f"exits after {s['idle_min']:g} idle min")
        return 0
    if args.stop:
        if not server_alive():
            print("say: nothing playing")
            return 0
        print("say: stopped" if request({"cmd": "stop"}).get("stopped") else "say: nothing playing")
        return 0
    if args.pause:
        state = request({"cmd": "pause"}).get("paused") if server_alive() else None
        print({True: "say: paused", False: "say: resumed"}.get(state, "say: nothing playing"))
        return 0
    if args.quit:
        if server_alive():
            request({"cmd": "quit"})
            deadline = time.time() + 10
            while server_alive() and time.time() < deadline:
                time.sleep(0.2)
            print("say: server stopped" if not server_alive() else "say: server still answering after quit")
        elif kill_stale_server():
            print("say: killed a stale server")
        else:
            print("say: server not running")
        return 0

    text, tables = read_input(args), []
    if not args.raw:
        if looks_like_html(text, args.file or ""):
            text = html_to_text(text)
        text = clean_markdown(text, tables)
    if args.print:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # dashes and quotes survive a pipe
        print(text)
        return 0
    if not text.strip():
        print("say: no text", file=sys.stderr)
        return 1
    if args.voice not in VOICES and not re.fullmatch(r"[ab][fm]_[a-z]+", args.voice):
        print(f"say: unknown voice {args.voice!r}, see --list-voices", file=sys.stderr)
        return 2

    ensure_server(args.cpu, args.quiet)
    out = str(Path(args.out).resolve()) if args.out else None
    reply = request({"cmd": "say", "text": text, "voice": args.voice, "rate": args.rate,
                     "wait": args.wait, "out": out, "popup": not args.no_popup, "tables": tables})
    if not reply.get("ok"):
        print(f"say: {reply.get('error')}", file=sys.stderr)
        return 1
    if out and not args.quiet:
        print(f"say: wrote {out} ({reply.get('seconds')}s of audio)", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
