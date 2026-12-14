#!/usr/bin/env python3
"""KeiBench launcher: start and stop scripts/evaluate.py runs from a window instead of the command line.

  uv run scripts/launcher.py            (or double-click launcher.cmd in the repository's root, on Windows)

The form is built from evaluate.py's own option parser, so every one of its options is there, and an option added to
evaluate.py later shows up under その他 by itself. The main ones have Japanese labels on the first tabs; hovering over
any option shows evaluate.py's help for it. The presets at the top fill the form for the usual runs of KeiPilot Mc
(docs/raspi.md). Below the form: the command line the form makes (to copy and run by hand), 開始 / 停止, 接続確認
(scripts/pi_check.py against the Pi at the form's address), the run's output, its progress over the routes and, when
it ends, the summary of its results file.

停止 ends evaluate.py and everything it started (KeiView's node server and Chrome). evaluate.py writes its results
file only at the end, so a stopped run leaves none; the Pi's server takes the next run as usual.

The form is kept in runs/launcher.json between runs. Tk only (Python's own): nothing to install. docs/launcher.md.
"""
from __future__ import annotations

import argparse
import glob
import importlib.util
import json
import os
import queue
import re
import shlex
import signal
import subprocess
import sys
import threading
import time
from dataclasses import dataclass

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EVALUATE = os.path.join(ROOT, "scripts", "evaluate.py")
PI_CHECK = os.path.join(ROOT, "scripts", "pi_check.py")
STATE = os.path.join(ROOT, "runs", "launcher.json")
PI = "tcp://192.168.50.2:5555"
# web/tools/ego_server.mjs looks only in C:/Program Files on branches without PR #113: CHROME tells it where
CHROMES = ("C:/Program Files/Google/Chrome/Application/chrome.exe",
           "C:/Program Files (x86)/Google/Chrome/Application/chrome.exe",
           os.path.join(os.environ.get("LOCALAPPDATA", ""), "Google/Chrome/Application/chrome.exe"))

# ---------------------------------------------------------------- the form's model: no Tk below this line until App


class _Parsed(Exception):
    def __init__(self, parser):
        super().__init__("parsed")
        self.parser = parser


def load_evaluate(path: str = EVALUATE):
    """evaluate.py as a module, and the parser its main() builds: main() is stopped at its parse_args()."""
    spec = importlib.util.spec_from_file_location("keibench_evaluate", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    real = argparse.ArgumentParser.parse_args

    def grab(self, *a, **k):
        raise _Parsed(self)

    argparse.ArgumentParser.parse_args = grab
    try:
        mod.main()
    except _Parsed as got:
        return mod, got.parser
    finally:
        argparse.ArgumentParser.parse_args = real
    raise RuntimeError(f"{path}: main() ended without parsing its arguments")


@dataclass
class Option:
    dest: str
    flag: str
    kind: str           # flag | choice | value | optional (nargs '?') | star (nargs '*') | list (nargs '+' or a count)
    default: object
    help: str
    choices: list | None = None
    const: object = None


def options_of(parser: argparse.ArgumentParser) -> list[Option]:
    out = []
    for a in parser._actions:
        if isinstance(a, argparse._HelpAction) or not a.option_strings:
            continue
        flag = max(a.option_strings, key=len)
        if isinstance(a, argparse._StoreTrueAction):
            kind = "flag"
        elif not isinstance(a, argparse._StoreAction):
            raise ValueError(f"{flag}: the launcher has no field for a {type(a).__name__}")
        elif a.nargs == "*":
            kind = "star"
        elif a.nargs == "?":
            kind = "choice" if a.choices else "optional"
        elif a.nargs == "+" or isinstance(a.nargs, int):
            kind = "list"
        elif a.choices:
            kind = "choice"
        else:
            kind = "value"
        out.append(Option(a.dest, flag, kind, a.default, (a.help or "").replace("%%", "%"),
                          [_fmt(c) for c in a.choices] if a.choices else None, a.const))
    return out


def _fmt(v) -> str:
    return "" if v is None else str(v)


def default_values(options: list[Option]) -> dict:
    """The form untouched: every field as evaluate.py's default (an empty field: the option not given)."""
    vals = {}
    for o in options:
        if o.kind == "flag":
            vals[o.dest] = bool(o.default)
        elif o.kind in ("optional", "star"):
            vals[o.dest] = [o.default is not None, ""]
        elif o.kind == "list":
            vals[o.dest] = " ".join(_fmt(x) for x in (o.default or []))
        else:
            vals[o.dest] = _fmt(o.default)
    return vals


def build_args(options: list[Option], values: dict) -> list[str]:
    """evaluate.py's arguments for the form: only the options that differ from evaluate.py's defaults."""
    args = []
    for o in options:
        v = values.get(o.dest)
        if v is None:
            continue
        if o.kind == "flag":
            if v and not o.default:
                args.append(o.flag)
        elif o.kind in ("choice", "value"):
            v = str(v).strip()
            if v and v != _fmt(o.default):
                args += [o.flag, v]
        elif o.kind in ("optional", "star"):
            on, text = v
            if on:
                args += [o.flag, *str(text).split()]
        elif o.kind == "list":
            parts = str(v).split()
            if parts and parts != [_fmt(x) for x in (o.default or [])]:
                args += [o.flag, *parts]
    return args


def check_args(parser: argparse.ArgumentParser, args: list[str]) -> argparse.Namespace:
    """The parser's own check of the arguments (types, choices, counts); its error becomes a ValueError.
    evaluate.py's main() checks how options go together after this: those errors show in the run's output."""
    def error(message):
        raise ValueError(message)

    old = parser.error
    parser.error = error
    try:
        return parser.parse_args(args)
    finally:
        parser.error = old


def auto_out(values: dict, when: str) -> str | None:
    """evaluate.py wants --out with --only (a part of a suite must not take the suite's results file): a file under
    runs/launcher/ named by the time, when the form picks routes and names no results file."""
    if str(values.get("only") or "").split() and not str(values.get("out") or "").strip():
        return f"runs/launcher/{when}.json"
    return None


def command_line(args: list[str], script: str = "scripts/evaluate.py") -> str:
    """The same run as a command to paste into a shell (uv run ...)."""
    parts = ["uv", "run", script, *args]
    return subprocess.list2cmdline(parts) if os.name == "nt" else shlex.join(parts)


def child_env() -> dict:
    env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONUTF8="1", PYTHONIOENCODING="utf-8")
    if not env.get("CHROME"):
        found = next((c for c in CHROMES if c and os.path.exists(c)), None)
        if found:
            env["CHROME"] = found
    return env


class Job:
    """A child process whose output lines go to a queue (None at its end)."""

    def __init__(self, cmd: list[str], env: dict | None = None):
        self.lines: queue.Queue = queue.Queue()
        self.proc = subprocess.Popen(
            cmd, cwd=ROOT, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace", bufsize=1,
            creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0,
            start_new_session=os.name != "nt")
        self.stopped = False
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        for line in self.proc.stdout:
            self.lines.put(line.rstrip("\r\n"))
        self.lines.put(None)

    def running(self) -> bool:
        return self.proc.poll() is None

    def stop(self):
        """End the process and every process it started."""
        self.stopped = True
        kill_tree(self.proc)


def kill_tree(proc: subprocess.Popen, timeout: float = 15.0):
    if proc.poll() is None:
        if os.name == "nt":
            subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], capture_output=True)
        else:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
    proc.wait(timeout=timeout)


CHOICE_LABELS = {
    "agent": {
        "expert": "お手本の運転（シミュレーターが正解を知っていて運転する。モデルなし）",
        "model": "PC で PyTorch のモデル（.pt のチェックポイント、torch が要る）",
        "onnx": "PC の CPU で ONNX のモデル（Pi と同じファイルを PC で）",
        "remote": "Raspberry Pi で推論（LAN 越し、Pi のサーバーのモデル）",
    },
    "rig": {"": "（指定なし: モデルの既定）", "front": "前カメラ 1 台（v0.10）", "wide_narrow": "広角と望遠の 2 台（Mc）"},
    "renderer": {"keisim": "KeiSim（Python で描く、軽い）", "keiview": "KeiView（Chrome の WebGL で描く、本物に近い、重い）"},
    "keiview_roads": {"plain": "無地（学習のときと同じ）", "detail": "細かく（標示、看板など）"},
    "keiview_peds": {"plain": "簡単（学習のときと同じ）", "detail": "細かく（人の種類、服、歩き方）"},
    "signal_heads": {"large": "大きく（既定）", "real": "実物の大きさ", "none": "描かない（信号は動いている）"},
    "weather": {"random": "エピソードごとに決まる", "noon": "昼", "cloudy": "曇り", "sunset": "夕方", "fog": "霧"},
    "town_style": {
        "": "（コースの既定）",
        "classic": "格子の町（v0.5 までのコース）",
        "varied": "区画の長さがまちまち（70〜200 m）",
        "twophase": "varied + 二現示の信号",
        "roadtypes": "twophase + 道路の種類（幹線、生活道路、歩道のない道、路地）",
        "suburban": "roadtypes + 片側 2 車線の幹線、区画が長い郊外",
        "bigjunction": "suburban + 導流帯と右折車線のある大きな交差点、スクランブル交差点",
        "arrows": "bigjunction の町割り + すべての信号に右折矢印",
        "ramps": "suburban + 幹線の交差点に分流・合流路",
        "unsig": "twophase + 35 % が信号のない優先交差点（止まれ）",
        "unsig_sub": "suburban + 35 % が信号のない優先交差点",
    },
}


def suite_label(routes: list, dflt: dict) -> str:
    """A suite at a glance, from evaluate.py's SUITES and SUITE_DEFAULTS: routes, town, length, longest run."""
    steps = dflt.get("max_steps", 4000)
    out = (f"{len(routes)} ルート、{dflt.get('town_style', 'classic')} の町、{dflt.get('route_length', 600.0):.0f} m、"
           f"実時間で 1 ルート最長 {steps / 600:.0f} 分")
    extra = [name for key, name in (("parked", "路上駐車"), ("crosswalks", "横断歩道を渡る人"), ("bicycles", "自転車"),
                                    ("via_ramp", "分流・合流を通る"), ("via_right", "右折から始まる"),
                                    ("via_nav", "目的地まで")) if dflt.get(key)]
    return out + ("、" + "、".join(extra) if extra else "")


def text_width(text: str) -> int:
    """Width in Tk's character units: a Japanese (wide) character counts two."""
    import unicodedata
    return sum(2 if unicodedata.east_asian_width(c) in "WF" else 1 for c in text)


def choice_display(raw: str, labels: dict) -> str:
    """What a dropdown shows for a value: 'remote — Raspberry Pi で推論 ...' (the value first: the command's word)."""
    if raw == "":
        return labels.get("", "（既定）")
    return f"{raw} — {labels[raw]}" if labels.get(raw) else raw


ROUTE_LINE = re.compile(r"^town (\S+) ep (\d+):\s+(\S+)")
SAVED_LINE = re.compile(r"^saved (.+?) \(\d+s\)$")
PARTIAL_LINE = re.compile(r"^each route saved to (.+)$")      # evaluate.py's results so far, after each route


def summarize(path: str) -> list[str]:
    """The lines of a results file's summary worth reading at a glance."""
    doc = json.load(open(path, encoding="utf-8"))
    s = doc["summary"]
    st = s.get("status", {})
    part = doc.get("partial")
    out = [f"途中までの結果（{part['done']} / {part['routes']} ルート）: {path}"] if part else []
    out += [f"完走 {st.get('success', 0)} / {s.get('routes')}  DS {s.get('DS', 0):.3f}  IS {s.get('IS', 0):.3f}  "
           f"{s.get('km', 0):.1f} km  平均 {s.get('avg_speed_kmh', 0):.1f} km/h"]
    other = {k: v for k, v in st.items() if k != "success"}
    if other:
        out.append("完走しなかった: " + ", ".join(f"{k} {v}" for k, v in other.items())
                   + (f"（止めたもの: {s['blocked_by']}）" if s.get("blocked_by") else ""))
    out.append("違反: " + (", ".join(f"{k} {v}" for k, v in s["infraction_counts"].items())
                          if s.get("infraction_counts") else "なし"))
    rt = s.get("realtime")
    if rt:
        out.append(f"返事の遅れ（ティック: 回数）: {rt.get('latency_steps')}  PC が間に合わなかったティック "
                   f"{rt.get('render_miss')} / {rt.get('ticks')}")
    timing = (s.get("remote") or {}).get("timing")
    if timing:
        med = lambda k: (timing.get(k) or {}).get("median")  # noqa: E731
        out.append(f"往復 {med('rtt')} ms（Pi {med('pi_total')} ms）  Pi の状態 {timing.get('health_last')}")
    sh = s.get("shadow")
    if sh:
        out.append(f"シャドー: 許容差に収まった {sh.get('within')} / {sh.get('steps')} ステップ "
                   f"（path の差は最大 {sh.get('path_max', 0):.3f} m）")
    return out


# ---------------------------------------------------------------- the window

TABS = [
    ("走らせる", ["agent", "remote", "onnx", "ckpt", "rig", "realtime", "view", "shadow", "act_delay",
               "onnx_threads", "remote_timeout", "renderer", "workers", "videos", "video_dir", "out", "tag"]),
    ("コースと町", ["suite", "only", "osm_town", "osm_bbox", "routes", "episode0", "town_style", "weather", "dense",
               "route_length", "max_steps", "blocked_timeout", "keiview_roads", "keiview_peds", "signal_heads"]),
    ("安全層", ["brake_hold", "red_hold", "start_hold", "yield_hold"]),
    ("交通", ["crosswalks", "bicycles", "sidewalk_bikes", "parked", "dart_out", "cap_scale", "ego_patience",
            "bike_two_stage", "bike_overtake", "jam_fixes"]),
]
LABELS = {
    "agent": "運転するもの", "remote": "Pi のアドレス", "onnx": "ONNX ファイル", "ckpt": "チェックポイント（model）",
    "rig": "カメラのリグ", "realtime": "実時間（0.1 秒ごと）", "view": "窓で見る（枚 / 秒）",
    "shadow": "シャドー（PC でも同じ ONNX を回して比べる）", "act_delay": "操作量の遅れ（ステップ）",
    "onnx_threads": "PC の ONNX のスレッド数（0: 全部）", "remote_timeout": "Pi の返事を待つ秒数", "renderer": "カメラの描画",
    "workers": "並列の数", "videos": "動画の本数", "video_dir": "動画の置き場", "out": "結果のファイル", "tag": "結果の名前の印",
    "suite": "コース（スイート）", "only": "ルートを選ぶ（なし: 全部）", "osm_town": "実在の町（OSM）",
    "osm_bbox": "OSM の範囲（S W N E）", "routes": "OSM のルートの数", "episode0": "OSM の最初のエピソード",
    "town_style": "町の種類（道路の種類）", "weather": "天気", "dense": "混雑（車と歩行者を多く）",
    "route_length": "ルートの長さ（m）", "max_steps": "最大ステップ数", "blocked_timeout": "止まったままで打ち切る秒数",
    "keiview_roads": "路面の描き方（KeiView）", "keiview_peds": "歩行者の描き方（KeiView）", "signal_heads": "信号灯の描き方（KeiSim）",
    "brake_hold": "急ブレーキのあとの急発進を止める", "red_hold": "赤・黄でじわじわ進まない",
    "start_hold": "赤・黄では止まった状態から出ない", "yield_hold": "優先車が通るまで待つ（値: 空なら既定）",
    "crosswalks": "横断歩道を渡る人の割合", "bicycles": "自転車（台 / km）", "sidewalk_bikes": "歩道の自転車（台 / km）",
    "parked": "路上駐車（台 / km）", "dart_out": "駐車車両の陰からの飛び出しの割合", "cap_scale": "車の数の上限の倍率",
    "ego_patience": "譲ってくれる車が待つ秒数（0: ずっと）", "bike_two_stage": "自転車の二段階右折の重み",
    "bike_overtake": "自転車を追い越す", "jam_fixes": "渋滞をほどく仕組み",
}
SUGGEST = {
    "remote": [PI], "weather": ["random", "noon", "cloudy", "sunset", "fog"],
}
MC_SAFETY = {"brake_hold": True, "red_hold": True, "start_hold": True, "yield_hold": [True, "4 1 3.5 4 0.5 0.5 10"]}
PRESETS = [
    ("Pi・実時間（KeiView）", dict(agent="remote", remote=PI, rig="wide_narrow", renderer="keiview", realtime=True,
                                **MC_SAFETY)),
    ("Pi・実時間で見る（1 ルート）", dict(agent="remote", remote=PI, rig="wide_narrow", renderer="keiview", realtime=True,
                                  view=[True, "5"], only="1000:9000", **MC_SAFETY)),
    ("Pi・ロックステップ + シャドー", dict(agent="remote", remote=PI, rig="wide_narrow", shadow=True,
                                   onnx="runs/keipilot_mc_drive.onnx", onnx_threads="2", **MC_SAFETY)),
    ("PC の ONNX", dict(agent="onnx", onnx="runs/keipilot_mc.onnx", rig="wide_narrow", **MC_SAFETY)),
]


def main():
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk

    if os.name == "nt":
        try:
            import ctypes
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except Exception:  # noqa: BLE001  older Windows: blurry text, nothing worse
            pass

    class Tip:
        def __init__(self, widget, text):
            self.widget, self.text, self.win = widget, text, None
            widget.bind("<Enter>", self.show, add="+")
            widget.bind("<Leave>", self.hide, add="+")

        def show(self, _e=None):
            if not self.text or self.win:
                return
            x, y = self.widget.winfo_rootx() + 20, self.widget.winfo_rooty() + self.widget.winfo_height() + 4
            self.win = tk.Toplevel(self.widget)
            self.win.wm_overrideredirect(True)
            self.win.wm_geometry(f"+{x}+{y}")
            tk.Label(self.win, text=self.text, justify="left", wraplength=560, background="#ffffe0", relief="solid",
                     borderwidth=1, padx=6, pady=4).pack()

        def hide(self, _e=None):
            if self.win:
                self.win.destroy()
                self.win = None

    class Scroll(ttk.Frame):
        def __init__(self, master):
            super().__init__(master)
            self.canvas = tk.Canvas(self, highlightthickness=0)
            bar = ttk.Scrollbar(self, orient="vertical", command=self.canvas.yview)
            self.inner = ttk.Frame(self.canvas)
            self.inner.bind("<Configure>", lambda e: self.canvas.configure(scrollregion=self.canvas.bbox("all")))
            self.canvas.create_window((0, 0), window=self.inner, anchor="nw")
            self.canvas.configure(yscrollcommand=bar.set)
            self.canvas.pack(side="left", fill="both", expand=True)
            bar.pack(side="right", fill="y")
            self.canvas.keibench_scroll = True

    def wheel(e):
        """The mouse wheel scrolls the tab under the pointer (a list or the output scroll themselves)."""
        w = e.widget
        if isinstance(w, (tk.Listbox, tk.Text)) or not hasattr(w, "master"):
            return
        while w is not None and not getattr(w, "keibench_scroll", False):
            w = getattr(w, "master", None)
        if w is not None:
            w.yview_scroll(int(-e.delta / 120), "units")

    class App:
        def __init__(self, root):
            self.root = root
            self.mod, self.parser = load_evaluate()
            self.options = options_of(self.parser)
            self.by = {o.dest: o for o in self.options}
            self.vars: dict = {}
            self.job: Job | None = None
            self.job_kind = ""
            self.done = 0
            self.total = 0
            self.saved = None
            root.title("KeiBench ランチャー")
            w, h = min(1100, root.winfo_screenwidth() - 60), min(900, root.winfo_screenheight() - 120)
            root.geometry(f"{w}x{h}+20+20")
            self._build()
            self.set_values(self._load_state())
            self._refresh()
            root.protocol("WM_DELETE_WINDOW", self.close)
            root.after(100, self._poll)

        # ---- layout
        def _build(self):
            top = ttk.Frame(self.root, padding=(8, 8, 8, 0))
            top.pack(fill="x")
            ttk.Label(top, text="プリセット:").pack(side="left")
            for name, vals in PRESETS:
                ttk.Button(top, text=name, command=lambda v=vals: self.apply(v)).pack(side="left", padx=2)
            ttk.Button(top, text="既定に戻す", command=lambda: self.apply({})).pack(side="left", padx=(12, 2))

            pane = ttk.PanedWindow(self.root, orient="vertical")
            pane.pack(fill="both", expand=True, padx=8, pady=8)
            nb = ttk.Notebook(pane)
            pane.add(nb, weight=3)
            placed = set()
            for title, dests in TABS:
                dests = [d for d in dests if d in self.by]
                self._tab(nb, title, dests)
                placed.update(dests)
            self._tab(nb, "その他", [o.dest for o in self.options if o.dest not in placed])

            bottom = ttk.Frame(pane)
            pane.add(bottom, weight=2)
            cmd = ttk.Frame(bottom)
            cmd.pack(fill="x")
            self.cmd_text = tk.StringVar()
            ttk.Entry(cmd, textvariable=self.cmd_text, state="readonly").pack(side="left", fill="x", expand=True)
            ttk.Button(cmd, text="コピー", command=self.copy).pack(side="left", padx=4)
            self.error = ttk.Label(bottom, foreground="#c00000")
            self.error.pack(fill="x")
            row = ttk.Frame(bottom)
            row.pack(fill="x", pady=4)
            self.start_btn = ttk.Button(row, text="▶ 開始", command=self.start)
            self.start_btn.pack(side="left")
            self.stop_btn = ttk.Button(row, text="■ 停止", command=self.stop, state="disabled")
            self.stop_btn.pack(side="left", padx=4)
            self.check_btn = ttk.Button(row, text="Pi の接続確認", command=self.pi_check)
            self.check_btn.pack(side="left", padx=4)
            self.status = ttk.Label(row, text="待機中")
            self.status.pack(side="left", padx=12)
            self.progress = ttk.Progressbar(row, length=220, mode="determinate")
            self.progress.pack(side="right")
            self.summary = ttk.Label(bottom, justify="left", font=("Yu Gothic UI", 10, "bold"))
            self.summary.pack(fill="x")
            logf = ttk.Frame(bottom)
            logf.pack(fill="both", expand=True)
            self.log = tk.Text(logf, height=12, wrap="none", font=("Consolas", 9), state="disabled")
            ys = ttk.Scrollbar(logf, orient="vertical", command=self.log.yview)
            self.log.configure(yscrollcommand=ys.set)
            self.log.pack(side="left", fill="both", expand=True)
            ys.pack(side="right", fill="y")

        def _tab(self, nb, title, dests):
            sc = Scroll(nb)
            nb.add(sc, text=title)
            f = sc.inner
            f.columnconfigure(1, weight=1)
            for r, d in enumerate(dests):
                o = self.by[d]
                label = ttk.Label(f, text=LABELS.get(d, o.flag))
                label.grid(row=r, column=0, sticky="w", padx=(8, 12), pady=3)
                w = self._field(f, o)
                w.grid(row=r, column=1, sticky="w", pady=3)
                note = o.flag if d in LABELS else (o.help.split(";")[0][:90] if o.help else "")
                ttk.Label(f, text=note, foreground="#777777").grid(row=r, column=2, sticky="w", padx=8)
                tip = f"{o.flag}  (既定: {_fmt(o.default) or 'なし'})\n\n{o.help}" if o.help else o.flag
                Tip(label, tip)
                Tip(w, tip)

        def _field(self, master, o: Option):
            on_change = lambda *_: self._refresh()  # noqa: E731
            if o.kind == "flag":
                v = tk.BooleanVar()
                self.vars[o.dest] = v
                v.trace_add("write", on_change)
                return ttk.Checkbutton(master, variable=v)
            if o.kind in ("optional", "star"):
                on, text = tk.BooleanVar(), tk.StringVar()
                self.vars[o.dest] = (on, text)
                on.trace_add("write", on_change)
                text.trace_add("write", on_change)
                fr = ttk.Frame(master)
                ttk.Checkbutton(fr, variable=on).pack(side="left")
                ttk.Entry(fr, textvariable=text, width=30).pack(side="left", padx=4)
                if o.const is not None:
                    ttk.Label(fr, text=f"空なら {o.const}", foreground="#777777").pack(side="left")
                return fr
            v = tk.StringVar()
            self.vars[o.dest] = v
            v.trace_add("write", on_change)
            if o.dest == "only":
                return self._routes(master, v)
            labels = self._labels(o)
            if labels:
                return self._labeled(master, v, labels)
            if o.kind == "choice":
                vals = ([""] if o.default is None else []) + o.choices
                return ttk.Combobox(master, textvariable=v, values=vals, state="readonly", width=24)
            if o.dest in ("onnx", "ckpt", "out", "ground_ckpt"):
                fr = ttk.Frame(master)
                sug = sorted(os.path.relpath(p, ROOT).replace("\\", "/") for p in glob.glob(os.path.join(ROOT, "runs", "*.onnx"))) \
                    if o.dest == "onnx" else []
                ttk.Combobox(fr, textvariable=v, values=sug, width=46).pack(side="left")
                ttk.Button(fr, text="選ぶ…", command=lambda: self._pick(o.dest, v)).pack(side="left", padx=4)
                return fr
            sug = SUGGEST.get(o.dest)
            if o.dest == "osm_town":
                try:
                    from keisim.realworld import OSM_BOXES
                    sug = [""] + sorted(OSM_BOXES)
                except ImportError:
                    sug = None
            if sug:
                return ttk.Combobox(master, textvariable=v, values=sug, width=30)
            return ttk.Entry(master, textvariable=v, width=32)

        def _labels(self, o: Option) -> dict | None:
            if o.dest == "suite":
                dflts = getattr(self.mod, "SUITE_DEFAULTS", {})
                return {name: suite_label(self.mod.SUITES[name], dflts.get(name, {})) for name in o.choices}
            labels = CHOICE_LABELS.get(o.dest)
            if not labels:
                return None
            keys = ([""] if o.default is None else []) + (o.choices or [k for k in labels if k])
            return {k: labels.get(k, "") for k in keys}

        def _labeled(self, master, var, labels):
            """A dropdown that shows each value with its description; the form (and the command) keep the value."""
            shown = tk.StringVar()
            items = [choice_display(k, labels) for k in labels]
            back = dict(zip(items, labels))
            cb = ttk.Combobox(master, textvariable=shown, values=items, state="readonly",
                              width=min(max(text_width(i) for i in items) + 2, 110))
            cb.bind("<<ComboboxSelected>>", lambda e: var.set(back.get(shown.get(), shown.get())))
            var.trace_add("write", lambda *_: shown.set(choice_display(var.get(), labels)))
            return cb

        def _routes(self, master, var):
            fr = ttk.Frame(master)
            self.route_list = tk.Listbox(fr, selectmode="extended", height=6, width=16, exportselection=False)
            self.route_list.pack(side="left")
            sb = ttk.Scrollbar(fr, orient="vertical", command=self.route_list.yview)
            self.route_list.configure(yscrollcommand=sb.set)
            sb.pack(side="left", fill="y")
            ttk.Button(fr, text="選択を外す（全部）", command=lambda: (self.route_list.selection_clear(0, "end"),
                                                          self._routes_picked())).pack(side="left", padx=6)
            self.route_list.bind("<<ListboxSelect>>", lambda e: self._routes_picked())
            self.only_var = var
            self.route_suite = None
            return fr

        def _fill_routes(self):
            """The list shows the suite's routes, selected as the --only field says; a new suite drops the routes
            that are not in it."""
            suite = self.vars["suite"].get() or "test"
            picked = self.only_var.get().split()
            if suite != self.route_suite:
                self.route_suite = suite
                self.route_list.delete(0, "end")
                for t, e in self.mod.SUITES.get(suite, []):
                    self.route_list.insert("end", f"{t}:{e}")
                items = self.route_list.get(0, "end")
                kept = [r for r in picked if r in items]
                if kept != picked:
                    self.only_var.set(" ".join(kept))
                    return
            self._select_routes(picked)

        def _select_routes(self, picked):
            items = self.route_list.get(0, "end")
            self.route_list.selection_clear(0, "end")
            for i, it in enumerate(items):
                if it in picked:
                    self.route_list.selection_set(i)

        def _routes_picked(self):
            items = self.route_list.get(0, "end")
            self.only_var.set(" ".join(items[i] for i in self.route_list.curselection()))

        def _pick(self, dest, var):
            if dest == "out":
                p = filedialog.asksaveasfilename(initialdir=os.path.join(ROOT, "runs"), defaultextension=".json")
            else:
                p = filedialog.askopenfilename(initialdir=os.path.join(ROOT, "runs"))
            if p:
                rel = os.path.relpath(p, ROOT)
                var.set((p if rel.startswith("..") else rel).replace("\\", "/"))

        # ---- values
        def values(self) -> dict:
            out = {}
            for d, v in self.vars.items():
                out[d] = [v[0].get(), v[1].get()] if isinstance(v, tuple) else v.get()
            return out

        def set_values(self, vals: dict):
            base = default_values(self.options)
            base.update({k: v for k, v in vals.items() if k in base})
            for d, v in self.vars.items():
                x = base[d]
                try:
                    if isinstance(v, tuple):
                        v[0].set(bool(x[0]))
                        v[1].set(str(x[1]))
                    elif isinstance(v, tk.BooleanVar):
                        v.set(bool(x))
                    else:
                        v.set(str(x))
                except (TypeError, IndexError, tk.TclError):
                    pass
            self.route_suite = None
            self._refresh()

        def apply(self, preset: dict):
            self.set_values(preset)

        def _refresh(self):
            if not hasattr(self, "cmd_text"):
                return
            if hasattr(self, "route_list"):
                self._fill_routes()
            args = build_args(self.options, self.values())
            self.cmd_text.set(command_line(args))
            try:
                check_args(self.parser, args)
                self.error.configure(text="")
                self.args_ok = True
            except ValueError as ex:
                self.error.configure(text=f"オプションの誤り: {ex}")
                self.args_ok = False
            return args

        def _load_state(self) -> dict:
            try:
                return json.load(open(STATE, encoding="utf-8-sig"))     # a BOM from an editor is fine
            except (OSError, ValueError):
                return {}

        def _save_state(self):
            os.makedirs(os.path.dirname(STATE), exist_ok=True)
            json.dump(self.values(), open(STATE, "w", encoding="utf-8"), ensure_ascii=False, indent=1)

        def copy(self):
            self.root.clipboard_clear()
            self.root.clipboard_append(self.cmd_text.get())

        # ---- runs
        def _tick_status(self):
            """走行中: the routes done, and how long the one on the road has been going (a long suite's route can
            take half an hour in real time: the window should not look stuck)."""
            if not self.job or self.job_kind != "run" or not self.job.running():
                return
            el = int(time.time() - self.t_route)
            self.status.configure(text=f"走行中 {self.done} / {self.total}（{self.done + 1} 本目 {el // 60}:{el % 60:02d}"
                                       f"{self.hint}）{self.last_route}")
            self.root.after(1000, self._tick_status)

        def _launch(self, kind, cmd, total):
            self.log.configure(state="normal")
            self.log.delete("1.0", "end")
            self.log.configure(state="disabled")
            self.summary.configure(text="")
            self.done, self.total, self.saved, self.partial = 0, total, None, None
            self.t_route, self.last_route, self.hint = time.time(), "", ""
            self.progress.configure(maximum=max(total, 1), value=0)
            self.job, self.job_kind = Job(cmd, child_env()), kind
            self._append("> " + command_line(cmd[2:], os.path.relpath(cmd[1], ROOT).replace("\\", "/")))
            self._buttons()

        def start(self):
            self._refresh()
            if self.job or not self.args_ok:
                return
            self._save_state()
            v = self.values()
            out = auto_out(v, time.strftime("%Y%m%d_%H%M%S"))     # this run's only: the form keeps its field empty
            args = build_args(self.options, dict(v, out=out) if out else v)
            if v.get("only"):
                total = len(v["only"].split())
            elif v.get("osm_town"):
                total = int(v.get("routes") or 20)
            else:
                total = len(self.mod.SUITES.get(v.get("suite") or "test", []))
            self._launch("run", [sys.executable, EVALUATE, *args], total)
            self.hint = ""
            if v.get("realtime"):           # wall time = sim time: the longest a route can take
                dflt = getattr(self.mod, "SUITE_DEFAULTS", {}).get(v.get("suite") or "test", {})
                steps = int(v.get("max_steps") or dflt.get("max_steps") or 4000)
                self.hint = f"、1 ルート最長 {steps / 600:.0f} 分"
            self._tick_status()

        def pi_check(self):
            if self.job:
                return
            v = self.values()
            cmd = [sys.executable, PI_CHECK, "--remote", v.get("remote") or PI]
            if v.get("onnx"):
                cmd += ["--onnx", v["onnx"]]
            self._launch("check", cmd, 0)
            self.status.configure(text="Pi に接続確認中")

        def stop(self):
            if self.job and self.job.running():
                self.status.configure(text="止めています…")
                self.root.update_idletasks()
                self.job.stop()

        def _buttons(self):
            busy = self.job is not None
            self.start_btn.configure(state="disabled" if busy else "normal")
            self.check_btn.configure(state="disabled" if busy else "normal")
            self.stop_btn.configure(state="normal" if busy else "disabled")

        def _append(self, line):
            self.log.configure(state="normal")
            self.log.insert("end", line + "\n")
            if int(self.log.index("end-1c").split(".")[0]) > 5000:
                self.log.delete("1.0", "1000.0")
            self.log.see("end")
            self.log.configure(state="disabled")

        def _poll(self):
            try:
                for _ in range(500):
                    if not self.job:
                        break
                    line = self.job.lines.get_nowait()
                    if line is None:
                        self._finished()
                        break
                    self._append(line)
                    m = ROUTE_LINE.match(line)
                    if m and self.job_kind == "run":
                        self.done += 1
                        self.progress.configure(value=self.done)
                        self.t_route = time.time()
                        self.last_route = f"  直前: {m.group(1)}:{m.group(2)} {m.group(3)}"
                    m = SAVED_LINE.match(line)
                    if m:
                        self.saved = m.group(1)
                    m = PARTIAL_LINE.match(line)
                    if m:
                        self.partial = m.group(1)
            except queue.Empty:
                pass
            self.root.after(100, self._poll)

        def _finished(self):
            job, kind = self.job, self.job_kind
            rc = job.proc.wait()
            self.job = None
            self._buttons()
            if job.stopped:
                self.status.configure(text="止めました")
                self._show(self.partial, "終わったルートはありません（結果のファイルなし）")
            elif rc:
                self.status.configure(text=f"エラーで終わりました（終了コード {rc}）: 出力を見てください")
                self._show(self.partial, "")
            elif kind == "check":
                self.status.configure(text="接続確認が終わりました: 出力を見てください")
            else:
                self.status.configure(text=f"終わりました: {self.saved}")
                self._show(self.saved, "")

        def _show(self, saved, none):
            """The summary of a results file (or the routes done so far); none: the text when there is no file."""
            path = saved and (saved if os.path.isabs(saved) else os.path.join(ROOT, saved))
            if not path or not os.path.exists(path):
                self.summary.configure(text=none)
                return
            try:
                self.summary.configure(text="\n".join(summarize(path)))
            except (OSError, ValueError, KeyError, TypeError) as ex:
                self.summary.configure(text=f"結果を読めませんでした: {ex}")

        def close(self):
            if self.job and self.job.running():
                if not messagebox.askyesno("KeiBench ランチャー", "走行中です。止めて閉じますか？"):
                    return
                self.job.stop()
            self._save_state()
            self.root.destroy()

    root = tk.Tk()
    root.unbind_class("TCombobox", "<MouseWheel>")      # the wheel scrolls the page, never changes an option
    root.bind_all("<MouseWheel>", wheel, add="+")
    try:
        ttk.Style().theme_use("vista" if os.name == "nt" else "clam")
    except tk.TclError:
        pass
    root.option_add("*Font", ("Yu Gothic UI", 10))
    App(root)
    root.mainloop()


if __name__ == "__main__":
    main()
