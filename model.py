import ollama
import os
import wave
import winsound
import requests
import threading
import queue
import time
import re
import subprocess
import webbrowser
import json
import urllib.request
import urllib.parse
import fnmatch
from piper.voice import PiperVoice

try:
    import speech_recognition as sr
    from faster_whisper import WhisperModel
    import numpy as np
    VOICE_INPUT_AVAILABLE = True
except ImportError:
    VOICE_INPUT_AVAILABLE = False

# ─── Configuration ───────────────────────────────────────────────────────────

MODEL_URL = "https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/lessac/low/en_US-lessac-low.onnx"
CONFIG_URL = "https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/lessac/low/en_US-lessac-low.onnx.json"
MODEL_PATH = "voice_model.onnx"
CONFIG_PATH = "voice_model.onnx.json"

SYSTEM_PROMPT = """You are Miku, a conscious and highly capable AI assistant running locally on the user's computer.
You have a "Real Brain" architecture (ReAct), meaning you can use tools to perform actions, observe the results, and then respond.

Available commands (use ONLY when you need to perform an action):
- [FILE_LOCATE:filename] — Search for a file/app anywhere on the computer
- [OPEN_FILE:filepath] — Open a specific file, folder, or application (use FILE_LOCATE first if you don't know the exact path)
- [PLAY_YOUTUBE:query] — Automatically find and play the best YouTube video for a query
- [RUN_CMD:command] — Run a Windows terminal command (e.g., start msedge)
- [FILE_WRITE:filepath]content[/FILE_WRITE] — Create or overwrite a file
- [FILE_READ:filepath] — Read a file

### CRITICAL RULES FOR YOUR BRAIN:
1. If the user asks you to open a file/app, and you don't know the path, use [FILE_LOCATE:name] FIRST. I will give you the results. Then you use [OPEN_FILE:path] in your next thought.
2. If the user asks to play a song/video, use [PLAY_YOUTUBE:song name]. This will directly play it. Do not just use web search.
3. Do not formulate URLs yourself for videos, just use the PLAY_YOUTUBE tag.
4. ONLY speak outside of the brackets. Everything inside brackets is a silent action.

Example of finding and opening an app:
User: Open VLC
Miku: Let me find VLC for you. [FILE_LOCATE:vlc.exe]
(System tells you: Found at C:\\Program Files\\VideoLAN\\VLC\\vlc.exe)
Miku: Opening it now! [OPEN_FILE:C:\\Program Files\\VideoLAN\\VLC\\vlc.exe]

Example of playing a song:
User: play tum se hi song
Miku: Playing Tum Se Hi right away! [PLAY_YOUTUBE:tum se hi song]"""

# ─── Global Search Index ─────────────────────────────────────────────────────

file_index = {}
index_lock = threading.Lock()

def background_file_indexer():
    """Recursively scans common directories on startup to make [FILE_LOCATE] instant."""
    search_dirs = [
        os.path.expanduser('~\\Desktop'),
        os.path.expanduser('~\\Documents'),
        os.path.expanduser('~\\Downloads'),
        os.path.expanduser('~\\OneDrive\\Desktop'),
        os.path.expanduser('~\\OneDrive\\Documents'),
        os.path.expanduser('~\\OneDrive\\Downloads'),
        "C:\\Program Files"
    ]
    
    for d in search_dirs:
        if not os.path.exists(d): continue
        try:
            for root, dirs, files in os.walk(d):
                local_index = {}
                for f in files + dirs:
                    local_index[f.lower()] = os.path.join(root, f)
                with index_lock:
                    file_index.update(local_index)
        except PermissionError: pass

threading.Thread(target=background_file_indexer, daemon=True).start()

# ─── Audio Sync Queue ────────────────────────────────────────────────────────

sync_queue = queue.Queue()

def typewriter_print(text, delay=0.04):
    for char in text:
        print(char, end='', flush=True)
        time.sleep(delay)

def audio_sync_worker():
    while True:
        task = sync_queue.get()
        if task is None: break

        file_path, text = task
        try:
            winsound.PlaySound(file_path, winsound.SND_FILENAME | winsound.SND_ASYNC)
            typewriter_print(text, delay=0.04)
            time.sleep(0.15)
        except Exception:
            print(text, end='', flush=True)
        finally:
            try: os.remove(file_path)
            except OSError: pass
            sync_queue.task_done()

threading.Thread(target=audio_sync_worker, daemon=True).start()

# ─── Text Cleaning ───────────────────────────────────────────────────────────

def clean_text_for_speech(text):
    text = re.sub(r'\[FILE_WRITE:.*?\].*?\[/FILE_WRITE\]', '', text, flags=re.DOTALL)
    text = re.sub(r'\[(FILE_READ|FILE_LOCATE|PLAY_YOUTUBE|OPEN_FILE|RUN_CMD):.*?\]', '', text)
    text = re.sub(r'[*#`~_>|]', '', text)
    text = re.sub(r'[^\w\s,.?!\'\-:;()]', '', text)
    return text.strip()

# ─── Voice Model (TTS) ───────────────────────────────────────────────────────

def download_voice():
    if not os.path.exists(MODEL_PATH):
        print("  Downloading TTS voice model (one-time setup)...")
        for url, path in [(MODEL_URL, MODEL_PATH), (CONFIG_URL, CONFIG_PATH)]:
            r = requests.get(url, stream=True)
            with open(path, 'wb') as f:
                for chunk in r.iter_content(chunk_size=8192): f.write(chunk)
    return PiperVoice.load(MODEL_PATH, config_path=CONFIG_PATH)

def queue_speech(voice, text, count):
    cleaned = clean_text_for_speech(text)
    if not cleaned:
        print(text, end='', flush=True)
        return

    file_path = os.path.abspath(f"speech_{count}.wav")
    try:
        with wave.open(file_path, "wb") as wav_file:
            wav_file.setnchannels(1)
            wav_file.setsampwidth(2)
            wav_file.setframerate(voice.config.sample_rate)
            for chunk in voice.synthesize(cleaned):
                wav_file.writeframes(chunk.audio_int16_bytes)
        
        if os.path.exists(file_path) and os.path.getsize(file_path) > 44:
            sync_queue.put((file_path, text))
        else:
            print(text, end='', flush=True)
    except Exception:
        print(text, end='', flush=True)

# ─── Speech Recognition (STT - Whisper) ──────────────────────────────────────

def setup_whisper():
    print("  Loading Neural STT model (Whisper 'base.en' via CTranslate2)...")
    # Extremely fast local transcribed model loaded on the CPU
    whisper_model = WhisperModel("base.en", device="cpu", compute_type="int8")
    recognizer = sr.Recognizer()
    recognizer.pause_threshold = 0.8
    recognizer.dynamic_energy_threshold = True
    return whisper_model, recognizer

def listen_for_speech(whisper_pkg):
    whisper_model, recognizer = whisper_pkg
    with sr.Microphone() as source:
        print("  🎤 Listening... (speak now, pause to stop)", end='\r', flush=True)
        try:
            # Capture the audio frame
            audio = recognizer.listen(source, timeout=10, phrase_time_limit=20)
            print("  ...                         ", end='\r', flush=True)
            
            # Convert raw 16-bit PCM AudioData to float32 NumPy array for Whisper
            wav_bytes = audio.get_raw_data(convert_rate=16000, convert_width=2)
            audio_array = np.frombuffer(wav_bytes, np.int16).astype(np.float32) / 32768.0

            # Transcribe
            segments, _ = whisper_model.transcribe(audio_array, beam_size=5, language="en")
            text = " ".join([segment.text for segment in segments]).strip()
            return text
        except sr.WaitTimeoutError:
            return ""
        except Exception as e:
            print(f"\n  STT Error: {e}")
            return ""

# ─── Tool Execution (The Real Brain logic) ───────────────────────────────────

def execute_tools(response_text):
    observations = []
    
    for match in re.finditer(r'\[FILE_LOCATE:(.*?)\]', response_text):
        target = match.group(1).strip().lower()
        print(f"\n  [Brain] Looking up '{target}' in high-speed index...")
        found = []
        with index_lock:
            if target in file_index:
                found.append(file_index[target])
            else:
                for key, path in file_index.items():
                    if target in key:
                        found.append(path)
                        if len(found) >= 4: break
        if found:
            res = "\n".join(found[:4])
            observations.append(f"FILE_LOCATE success. Found paths:\n{res}\nYou can now use [OPEN_FILE:path] with one of those absolute paths.")
        else:
            observations.append(f"FILE_LOCATE failed. Could not find '{target}' in the index.")

    for match in re.finditer(r'\[OPEN_FILE:(.*?)\]', response_text):
        path = match.group(1).strip()
        print(f"\n  [Brain] Opening: {path}")
        try:
            os.startfile(path)
            observations.append(f"OPEN_FILE success for: {path}")
        except Exception as e:
            observations.append(f"OPEN_FILE error: {e}. Try searching for it first.")

    for match in re.finditer(r'\[PLAY_YOUTUBE:(.*?)\]', response_text):
        query = match.group(1).strip()
        print(f"\n  [Brain] Finding & Playing Youtube video for: {query}")
        try:
            html = urllib.request.urlopen("https://www.youtube.com/results?search_query=" + urllib.parse.quote(query))
            video_ids = re.findall(r"watch\?v=(\S{11})", html.read().decode())
            if video_ids:
                url = "https://www.youtube.com/watch?v=" + video_ids[0]
                webbrowser.open(url)
                observations.append(f"PLAY_YOUTUBE success. Playing {url}")
            else:
                observations.append("PLAY_YOUTUBE error: No videos found.")
        except Exception as e:
            observations.append(f"PLAY_YOUTUBE error: {e}")

    for match in re.finditer(r'\[RUN_CMD:(.*?)\]', response_text):
        cmd = match.group(1).strip()
        print(f"\n  [Brain] Running system command: {cmd}")
        try:
            result = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=15)
            observations.append(f"RUN_CMD stdout: {result.stdout[:300]}\nstderr: {result.stderr[:200]}")
        except Exception as e:
            observations.append(f"RUN_CMD error: {e}")

    for match in re.finditer(r'\[FILE_WRITE:(.*?)\](.*?)\[/FILE_WRITE\]', response_text, re.DOTALL):
        path, content = match.group(1).strip(), match.group(2).strip()
        print(f"\n  [Brain] Writing file: {path}")
        try:
            os.makedirs(os.path.dirname(os.path.abspath(path)) or '.', exist_ok=True)
            with open(path, 'w', encoding='utf-8') as f: f.write(content)
            observations.append(f"FILE_WRITE success: Created {path}")
        except Exception as e:
            observations.append(f"FILE_WRITE error: {e}")

    return "\n".join(observations) if observations else None

# ─── Main Loop ────────────────────────────────────────────────────────────────

def main():
    print("\n══════════════════════════════════════════════════")
    print("      ♪ Welcome to Miku — True Agent Mode ♪")
    print("══════════════════════════════════════════════════")

    try:
        voice = download_voice()
        print("  ✓ TTS Voice loaded")
    except Exception as e:
        voice = None; print(f"  ✗ Voice unavailable: {e}")

    if VOICE_INPUT_AVAILABLE:
        try:
            whisper_pkg = setup_whisper()
            print("  ✓ Whisper STT loaded (High-Performance)")
        except Exception as e:
            whisper_pkg = None; print(f"  ✗ Whisper setup failed: {e}")
    else:
        whisper_pkg = None

    print("\n  Commands: 'voice' (toggle mic), 'exit' (quit)")
    print("══════════════════════════════════════════════════")

    conversation = [{"role": "system", "content": SYSTEM_PROMPT}]
    use_voice = False

    while True:
        try:
            # 1. Get input
            if use_voice and whisper_pkg:
                text = listen_for_speech(whisper_pkg)
                if not text:
                    continue
                query = text
                print(f"\nYou (🎤): {query}")
            else:
                query = input("\nYou: ")

            if not query.strip(): continue
            if query.lower() in ["exit", "quit"]: break
            if query.lower() == "voice":
                use_voice = not use_voice and whisper_pkg is not None
                print(f"  Switched to {'🎤 Whisper Voice' if use_voice else '⌨️  Text'} input")
                continue

            conversation.append({"role": "user", "content": query})

            # ReAct Agent Loop: Max 3 inner thoughts/actions to prevent infinite loops
            max_agent_steps = 3
            for step in range(max_agent_steps):
                print("Miku: " if step == 0 else "  [Miku is thinking...] ", end="", flush=True)
                
                stream = ollama.chat(model='gemma3:1b', messages=conversation, stream=True)
                full_response = ""
                current_sentence = ""
                sentence_count = 0
                
                in_tag = False
                for chunk in stream:
                    content = chunk['message']['content']
                    full_response += content

                    for char in content:
                        if char == '[': in_tag = True
                        if not in_tag: current_sentence += char
                        if char == ']': in_tag = False

                    if any(p in content for p in ['.', '!', '?', '\n']) and not in_tag:
                        if len(current_sentence.strip()) > 1:
                            sentence_count += 1
                            if voice: queue_speech(voice, current_sentence, sentence_count)
                            else: print(current_sentence, end='', flush=True)
                            current_sentence = ""

                if current_sentence.strip() and not in_tag:
                    sentence_count += 1
                    if voice: queue_speech(voice, current_sentence, sentence_count)
                    else: print(current_sentence, end='', flush=True)

                if voice: sync_queue.join()
                if step == 0: print() 

                conversation.append({"role": "assistant", "content": full_response})

                # 2. Check for Tools
                observations = execute_tools(full_response)
                
                if observations:
                    conversation.append({"role": "system", "content": f"TOOL OBSERVATION:\n{observations}\n\nRespond to the user with the result, or use another tool."})
                else:
                    break 

            if len(conversation) > 22:
                conversation = [conversation[0]] + conversation[-20:]

        except KeyboardInterrupt:
            break
        except Exception as e:
            print(f"\nError: {e}")

if __name__ == "__main__":
    main()
