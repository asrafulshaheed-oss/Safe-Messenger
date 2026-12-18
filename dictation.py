"""Local dictation companion module for safe-mesenger.py.

Optional: safe-mesenger.py never requires this file.  When present next to
safe-mesenger.py (or in SAFE_MESSENGER_MODULES / --modules-dir), it enables
transcribing received voice messages entirely on this device.

Contract used by safe-mesenger.py
---------------------------------
    VERSION           str
    backend()         -> backend name (str)
    available()       -> dict {available, status, backend, version, reason}
    status()          -> same dict plus details
    transcribe(path)  -> dict {text, backend, error?, language?}
    setup_instructions() -> str (shown by --setup-dictation)

Backends are local/offline (no cloud APIs) and tried in this order:
  1. SAFE_MESSENGER_DICTATION_CMD (or DICTATION_CMD): custom command template.
     Use {audio} (or {path}) for the audio file; otherwise the path is appended.
     Example: SAFE_MESSENGER_DICTATION_CMD="my-stt --model small {audio}"
  2. faster-whisper Python package (CTranslate2 Whisper): pip install faster-whisper
  3. openai-whisper Python package: pip install openai-whisper
  4. whisper.cpp CLI (whisper-cli) with WHISPER_MODEL_PATH=/path/ggml-base.bin
  5. openai-whisper CLI ("whisper") on PATH
  6. Vosk offline recognizer: pip install vosk + VOSK_MODEL_PATH=/path/to/model

Environment:
  WHISPER_MODEL        tiny|base|small|medium|large (default: base)
  WHISPER_DEVICE       auto|cpu|cuda (faster-whisper; default: auto)
  WHISPER_COMPUTE_TYPE int8|int8_float16|float16|float32 (default: int8)
  WHISPER_LANGUAGE     optional language code (auto-detected if unset)
  WHISPER_MODEL_PATH   whisper.cpp model file (or a directory containing one)
  WHISPER_CPP_BIN      whisper.cpp binary (default: whisper-cli on PATH)
  VOSK_MODEL_PATH      directory with a downloaded Vosk model
  DICTATION_TIMEOUT    seconds (default: 900)
"""

import importlib.util
import json
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
import wave

VERSION = "1.0"

_WHISPER_CLI_NAMES = ("whisper-cli", "whisper-cpp")
_WHISPER_CPP_DEFAULT_MODEL_FILES = (
    "ggml-base.bin", "ggml-tiny.bin", "ggml-small.bin", "ggml-medium.bin",
)


def _which(name):
    try:
        return shutil.which(name) or ""
    except Exception:
        return ""


def _custom_cmd():
    for key in ("SAFE_MESSENGER_DICTATION_CMD", "DICTATION_CMD", "SM_DICTATION_CMD"):
        val = (os.environ.get(key) or "").strip()
        if val:
            return val
    return ""


def _module_installed(name):
    try:
        return importlib.util.find_spec(name) is not None
    except Exception:
        return False


def _whisper_cpp_model():
    raw = (os.environ.get("WHISPER_MODEL_PATH") or "").strip()
    if raw:
        p = os.path.abspath(os.path.expanduser(raw))
        if os.path.isfile(p):
            return p
        if os.path.isdir(p):
            for nm in _WHISPER_CPP_DEFAULT_MODEL_FILES:
                cand = os.path.join(p, nm)
                if os.path.isfile(cand):
                    return cand
            try:
                for nm in sorted(os.listdir(p)):
                    if nm.startswith("ggml-") and nm.endswith(".bin"):
                        return os.path.join(p, nm)
            except Exception:
                pass
        return ""
    # No explicit path: look next to this module for a ggml model.
    here = os.path.dirname(os.path.abspath(__file__))
    for nm in _WHISPER_CPP_DEFAULT_MODEL_FILES:
        cand = os.path.join(here, nm)
        if os.path.isfile(cand):
            return cand
    return ""


def _vosk_model():
    raw = (os.environ.get("VOSK_MODEL_PATH") or "").strip()
    if not raw:
        return ""
    p = os.path.abspath(os.path.expanduser(raw))
    if os.path.isdir(p) and os.path.isfile(os.path.join(p, "conf", "model.conf")):
        return p
    if os.path.isdir(p):
        # Allow pointing at a directory of models: pick the first complete one.
        try:
            for nm in sorted(os.listdir(p)):
                sub = os.path.join(p, nm)
                if os.path.isfile(os.path.join(sub, "conf", "model.conf")):
                    return sub
        except Exception:
            pass
    return ""


def _detect():
    """Return (backend, available, reason, detail)."""
    cmd = _custom_cmd()
    if cmd:
        try:
            toks = shlex.split(cmd)
        except Exception as e:
            return "command", False, "bad SAFE_MESSENGER_DICTATION_CMD: %s" % e, {}
        if not toks:
            return "command", False, "SAFE_MESSENGER_DICTATION_CMD is empty", {}
        return "command", True, "", {"command": cmd}

    if _module_installed("faster_whisper"):
        return "faster-whisper", True, "", {"model": os.environ.get("WHISPER_MODEL", "base")}
    if _module_installed("whisper"):
        return "openai-whisper", True, "", {"model": os.environ.get("WHISPER_MODEL", "base")}

    cpp = (os.environ.get("WHISPER_CPP_BIN") or "").strip()
    if not cpp:
        for nm in _WHISPER_CLI_NAMES:
            cpp = _which(nm)
            if cpp:
                break
    cpp_model = _whisper_cpp_model()
    if cpp and cpp_model:
        return "whisper.cpp", True, "", {"binary": cpp, "model": cpp_model}

    cli = _which("whisper")
    if cli:
        return "whisper-cli", True, "", {"binary": cli, "model": os.environ.get("WHISPER_MODEL", "base")}

    vosk_model = _vosk_model()
    if _module_installed("vosk") and vosk_model:
        return "vosk", True, "", {"model": vosk_model}

    bits = []
    if cpp and not cpp_model:
        bits.append("whisper.cpp found but WHISPER_MODEL_PATH is not set")
    if _module_installed("vosk") and not vosk_model:
        bits.append("vosk installed but VOSK_MODEL_PATH is not set")
    if not bits:
        bits.append("no local speech engine installed")
    return "", False, ("no dictation backend available (%s); run --setup-dictation" % "; ".join(bits)), {}


def backend():
    try:
        return _detect()[0] or "none"
    except Exception:
        return "none"


def available():
    try:
        name, ok, reason, _detail = _detect()
    except Exception as e:
        return {"available": False, "status": "error", "backend": "none",
                "version": VERSION, "reason": "dictation detection failed: %s" % e}
    return {
        "available": bool(ok),
        "status": "ready" if ok else "unavailable",
        "backend": name or "none",
        "version": VERSION,
        "reason": reason,
    }


def status():
    name, ok, reason, detail = _detect()
    info = available()
    info["detail"] = detail
    info["custom_command"] = bool(_custom_cmd())
    info["timeout"] = _timeout()
    return info


def _timeout():
    try:
        t = float(os.environ.get("DICTATION_TIMEOUT", "900"))
    except Exception:
        t = 900.0
    return max(5.0, min(t, 7200.0))


def _clean_text(text):
    if isinstance(text, bytes):
        text = text.decode("utf-8", "replace")
    text = str(text or "")
    lines = []
    for line in text.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        line = line.strip()
        if line:
            lines.append(line)
    return " ".join(lines).strip()


def _run_capture(argv, timeout=None):
    proc = subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        out, err = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        try:
            proc.kill()
        except Exception:
            pass
        try:
            out, err = proc.communicate(timeout=5)
        except Exception:
            out, err = b"", b""
        return -1, _clean_text(out), "timed out after %ss" % timeout
    out_s = out.decode("utf-8", "replace") if isinstance(out, bytes) else str(out or "")
    err_s = err.decode("utf-8", "replace") if isinstance(err, bytes) else str(err or "")
    return proc.returncode, out_s, err_s


def _transcribe_command(cmd, path, timeout):
    try:
        toks = shlex.split(cmd)
    except Exception as e:
        return {"text": "", "backend": "command", "error": "bad command: %s" % e}
    has_ph = any(("{audio}" in t or "{path}" in t) for t in toks)
    argv = [t.replace("{audio}", path).replace("{path}", path) for t in toks]
    if not has_ph:
        argv.append(path)
    rc, out, err = _run_capture(argv, timeout=timeout)
    if rc != 0:
        msg = _clean_text(err)[-600:] or ("command exited with status %s" % rc)
        return {"text": "", "backend": "command", "error": msg}
    text = _clean_text(out)
    if not text:
        return {"text": "", "backend": "command", "error": "command produced no text"}
    return {"text": text, "backend": "command"}


def _transcribe_faster_whisper(path, timeout):
    from faster_whisper import WhisperModel
    model_name = os.environ.get("WHISPER_MODEL", "base")
    device = os.environ.get("WHISPER_DEVICE", "auto")
    compute = os.environ.get("WHISPER_COMPUTE_TYPE", "int8")
    model = WhisperModel(model_name, device=device, compute_type=compute)
    kwargs = {"beam_size": 5}
    lang = (os.environ.get("WHISPER_LANGUAGE") or "").strip()
    if lang:
        kwargs["language"] = lang
    segments, info = model.transcribe(path, **kwargs)
    parts = []
    for seg in segments:
        txt = (getattr(seg, "text", "") or "").strip()
        if txt:
            parts.append(txt)
    text = _clean_text(" ".join(parts))
    res = {"text": text, "backend": "faster-whisper"}
    language = getattr(info, "language", None)
    if language:
        res["language"] = str(language)
    if not text:
        res["error"] = "faster-whisper returned no text"
    return res


def _transcribe_openai_whisper(path, timeout):
    import whisper as _whisper
    model_name = os.environ.get("WHISPER_MODEL", "base")
    model = _whisper.load_model(model_name)
    kwargs = {}
    lang = (os.environ.get("WHISPER_LANGUAGE") or "").strip()
    if lang:
        kwargs["language"] = lang
    result = model.transcribe(path, **kwargs)
    text = _clean_text((result or {}).get("text", ""))
    res = {"text": text, "backend": "openai-whisper"}
    if isinstance(result, dict) and result.get("language"):
        res["language"] = str(result["language"])
    if not text:
        res["error"] = "openai-whisper returned no text"
    return res


def _transcribe_whisper_cli(path, timeout):
    exe = _which("whisper")
    if not exe:
        return {"text": "", "backend": "whisper-cli", "error": "whisper CLI not found"}
    tmpdir = tempfile.mkdtemp(prefix="sm-dict-")
    try:
        model = os.environ.get("WHISPER_MODEL", "base")
        argv = [exe, path, "--model", model, "--output_format", "txt",
                "--output_dir", tmpdir, "--fp16", "False", "--verbose", "False"]
        lang = (os.environ.get("WHISPER_LANGUAGE") or "").strip()
        if lang:
            argv += ["--language", lang]
        rc, out, err = _run_capture(argv, timeout=timeout)
        if rc != 0:
            msg = _clean_text(err)[-600:] or ("whisper exited with status %s" % rc)
            return {"text": "", "backend": "whisper-cli", "error": msg}
        stem = os.path.splitext(os.path.basename(path))[0]
        txt_path = os.path.join(tmpdir, stem + ".txt")
        text = ""
        if os.path.isfile(txt_path):
            try:
                with open(txt_path, "r", encoding="utf-8", errors="replace") as f:
                    text = _clean_text(f.read())
            except Exception:
                text = ""
        if not text:
            text = _clean_text(out)
        if not text:
            return {"text": "", "backend": "whisper-cli", "error": "whisper produced no text"}
        return {"text": text, "backend": "whisper-cli", "model": model}
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def _transcribe_whisper_cpp(path, timeout):
    cpp = (os.environ.get("WHISPER_CPP_BIN") or "").strip()
    if not cpp:
        for nm in _WHISPER_CLI_NAMES:
            cpp = _which(nm)
            if cpp:
                break
    model = _whisper_cpp_model()
    if not cpp or not model:
        return {"text": "", "backend": "whisper.cpp", "error": "whisper.cpp binary or model missing"}
    argv = [cpp, "-m", model, "-f", path, "-nt"]
    lang = (os.environ.get("WHISPER_LANGUAGE") or "").strip()
    if lang:
        argv += ["-l", lang]
    rc, out, err = _run_capture(argv, timeout=timeout)
    if rc != 0:
        msg = _clean_text(err)[-600:] or ("whisper.cpp exited with status %s" % rc)
        return {"text": "", "backend": "whisper.cpp", "error": msg}
    # whisper.cpp prints progress/system lines on stderr; stdout is the transcript.
    text = _clean_text(out)
    if not text:
        return {"text": "", "backend": "whisper.cpp", "error": "whisper.cpp produced no text"}
    return {"text": text, "backend": "whisper.cpp"}


def _transcribe_vosk(path, timeout):
    try:
        import vosk
    except Exception as e:
        return {"text": "", "backend": "vosk", "error": "vosk is not importable: %s" % e}
    model_dir = _vosk_model()
    if not model_dir:
        return {"text": "", "backend": "vosk", "error": "VOSK_MODEL_PATH is not set to a Vosk model"}
    tmp_wav = None
    wav_path = path
    try:
        # Vosk expects 16 kHz mono 16-bit PCM WAV.
        try:
            with wave.open(path, "rb") as wf:
                rate = wf.getframerate()
                ch = wf.getnchannels()
                width = wf.getsampwidth()
        except Exception:
            rate, ch, width = 0, 0, 0
        if rate != 16000 or ch != 1 or width != 2:
            ffmpeg = _which("ffmpeg")
            if not ffmpeg:
                return {"text": "", "backend": "vosk",
                        "error": "audio must be 16 kHz mono 16-bit WAV (or install ffmpeg to convert)"}
            fd, tmp_wav = tempfile.mkstemp(prefix="sm-vosk-", suffix=".wav")
            os.close(fd)
            rc, _out, err = _run_capture(
                [ffmpeg, "-y", "-loglevel", "error", "-i", path, "-ac", "1", "-ar", "16000",
                 "-sample_fmt", "s16", tmp_wav], timeout=min(120.0, timeout))
            if rc != 0:
                return {"text": "", "backend": "vosk", "error": "ffmpeg conversion failed: %s" % _clean_text(err)[-300:]}
            wav_path = tmp_wav
        model = vosk.Model(model_dir)
        rec = vosk.KaldiRecognizer(model, 16000)
        parts = []
        with wave.open(wav_path, "rb") as wf:
            while True:
                data = wf.readframes(4000)
                if not data:
                    break
                if rec.AcceptWaveform(data):
                    try:
                        txt = json.loads(rec.Result()).get("text", "")
                    except Exception:
                        txt = ""
                    if txt:
                        parts.append(txt)
            try:
                txt = json.loads(rec.FinalResult()).get("text", "")
            except Exception:
                txt = ""
            if txt:
                parts.append(txt)
        text = _clean_text(" ".join(parts))
        if not text:
            return {"text": "", "backend": "vosk", "error": "vosk returned no text"}
        return {"text": text, "backend": "vosk"}
    except Exception as e:
        return {"text": "", "backend": "vosk", "error": "%s: %s" % (e.__class__.__name__, e)}
    finally:
        if tmp_wav:
            try:
                os.remove(tmp_wav)
            except Exception:
                pass


def transcribe(path):
    """Transcribe a local audio file. Returns {text, backend[, language][, error]}."""
    started = time.time()
    if not isinstance(path, str) or not path:
        return {"text": "", "backend": "none", "error": "missing audio path"}
    ap = os.path.abspath(os.path.expanduser(path))
    if not os.path.isfile(ap):
        return {"text": "", "backend": "none", "error": "audio file not found"}
    timeout = _timeout()
    try:
        name, ok, reason, _detail = _detect()
    except Exception as e:
        return {"text": "", "backend": "none", "error": "dictation detection failed: %s" % e}
    if not ok:
        return {"text": "", "backend": name or "none", "error": reason}
    try:
        if name == "command":
            res = _transcribe_command(_custom_cmd(), ap, timeout)
        elif name == "faster-whisper":
            res = _transcribe_faster_whisper(ap, timeout)
        elif name == "openai-whisper":
            res = _transcribe_openai_whisper(ap, timeout)
        elif name == "whisper-cli":
            res = _transcribe_whisper_cli(ap, timeout)
        elif name == "whisper.cpp":
            res = _transcribe_whisper_cpp(ap, timeout)
        elif name == "vosk":
            res = _transcribe_vosk(ap, timeout)
        else:
            res = {"text": "", "backend": name or "none", "error": "unknown dictation backend"}
    except Exception as e:
        res = {"text": "", "backend": name, "error": "%s: %s" % (e.__class__.__name__, e)}
    if not isinstance(res, dict):
        res = {"text": _clean_text(res), "backend": name}
    res.setdefault("backend", name)
    res.setdefault("text", "")
    res["text"] = _clean_text(res.get("text", ""))
    if res.get("error") and res.get("text"):
        # Partial result: keep both, the caller prefers the text when present.
        pass
    res["elapsed"] = round(time.time() - started, 3)
    return res


def setup_instructions():
    return "\n".join([
        "Dictation module %s (local/offline backends) is installed." % VERSION,
        "Pick one backend, then reopen the app and check 'features' or --setup-dictation:",
        "  faster-whisper : pip install faster-whisper   (WHISPER_MODEL=base by default)",
        "  openai-whisper : pip install openai-whisper   (needs ffmpeg on PATH)",
        "  whisper.cpp    : install whisper-cli + set WHISPER_MODEL_PATH=/path/ggml-base.bin",
        "  whisper CLI    : pip install openai-whisper   (whisper must be on PATH)",
        "  vosk           : pip install vosk + set VOSK_MODEL_PATH=/path/to/vosk-model",
        "  custom command : SAFE_MESSENGER_DICTATION_CMD='my-stt {audio}'",
        "No internet is used by this module except when a backend downloads its model.",
    ])
