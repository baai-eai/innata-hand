import json
import queue
import re
import subprocess
import threading
from collections import deque
from fractions import Fraction
from io import BufferedReader
from typing import cast

import numpy as np


def count_video_frames(path):
    command = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-threads",
        "2",
        "-count_frames",
        "-show_entries",
        "stream=nb_read_frames",
        "-of",
        "json",
        str(path),
    ]
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode or result.stderr.strip():
        raise RuntimeError("Video frame counting failed: " + result.stderr.strip())
    streams = json.loads(result.stdout).get("streams", [])
    try:
        count = int(streams[0]["nb_read_frames"])
    except (IndexError, KeyError, TypeError, ValueError):
        raise ValueError("No decodable video frames found while counting") from None
    if count <= 0:
        raise ValueError("No decodable video frames found while counting")
    return count


def probe_video(path):
    command = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_streams",
        "-of",
        "json",
        str(path),
    ]
    info = json.loads(subprocess.check_output(command, text=True))["streams"]
    if not info:
        raise ValueError("No video stream")
    stream = info[0]
    if any((int(d.get("rotation", 0)) % 360 for d in stream.get("side_data_list", []))):
        raise ValueError("Rotated video requires an explicit source-coordinate convention")
    if stream.get("sample_aspect_ratio", "1:1") not in ("1:1", "0:1", "N/A"):
        raise ValueError("Non-square source pixels require an explicit camera transform")
    rate = stream.get("avg_frame_rate", "0/0")
    if rate in ("0/0", "0/1"):
        rate = stream.get("r_frame_rate", "30/1")
    return dict(source_size=[stream["width"], stream["height"]], fps=float(Fraction(rate)))


def ffmpeg_frames(path, plan, metadata, max_frames=0, *, probe=None):
    probe = probe_video(path) if probe is None else probe
    if probe["source_size"] != plan["source_size"]:
        raise ValueError("Source dimensions changed")
    metadata.update(
        plan,
        fps=probe["fps"],
        timestamps=[],
        truncated=False,
        video_decoder="ffmpeg_rawvideo_pipe",
        intermediate_video=False,
    )
    command = [
        "ffmpeg",
        "-hide_banner",
        "-nostdin",
        "-loglevel",
        "info",
        "-noautorotate",
        "-threads",
        "2",
        "-i",
        str(path),
        "-map",
        "0:v:0",
        "-an",
        "-sn",
        "-dn",
        "-vf",
        plan["ffmpeg_filter"] + ",showinfo",
        "-fps_mode",
        "passthrough",
    ]
    if max_frames:
        command += ["-frames:v", str(max_frames + 1)]
    command += [
        "-c:v",
        "rawvideo",
        "-threads",
        "1",
        "-pix_fmt",
        "rgb24",
        "-f",
        "rawvideo",
        "pipe:1",
    ]
    metadata["ffmpeg_command"] = command
    proc = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdout is not None and proc.stderr is not None
    stdout, stderr = cast(BufferedReader, proc.stdout), proc.stderr
    stamps = queue.Queue()
    messages = deque(maxlen=20)

    def read_stderr():
        time_base = None
        try:
            for raw in iter(stderr.readline, b""):
                line = raw.decode("utf-8", errors="replace")
                messages.append(line.strip())
                if "showinfo" not in line:
                    continue
                match = re.search("config in time_base:\\s*(\\d+/\\d+)", line)
                if match:
                    time_base = Fraction(match.group(1))
                match = re.search("\\bn:\\s*(\\d+)\\s+pts:\\s*(-?\\d+)\\s+pts_time:", line)
                if match:
                    if time_base is None:
                        raise ValueError("Missing filter time base")
                    stamps.put((int(match.group(1)), float(int(match.group(2)) * time_base)))
        except Exception as exc:
            stamps.put(exc)
        finally:
            stamps.put(None)

    reader = threading.Thread(target=read_stderr, daemon=True)
    reader.start()
    width, height = plan["size"]
    frame_bytes = width * height * 3
    origin = None
    index = 0
    complete = False
    try:
        while True:
            raw = stdout.read(frame_bytes)
            if not raw:
                break
            if len(raw) != frame_bytes:
                raise ValueError("Partial FFmpeg RGB frame")
            stamp = stamps.get(timeout=30)
            if isinstance(stamp, Exception):
                raise stamp
            if stamp is None or stamp[0] != index:
                raise ValueError("FFmpeg frame/PTS mismatch")
            if max_frames and index >= max_frames:
                metadata["truncated"] = True
                break
            if origin is None:
                origin = stamp[1]
            timestamp = stamp[1] - origin
            if metadata["timestamps"] and timestamp <= metadata["timestamps"][-1]:
                raise ValueError("Non-increasing decoded timestamps")
            metadata["timestamps"].append(timestamp)
            yield np.frombuffer(raw, dtype=np.uint8).reshape(height, width, 3)
            index += 1
        complete = True
    finally:
        stdout.close()
        if not complete or metadata["truncated"]:
            if proc.poll() is None:
                proc.terminate()
        try:
            returncode = proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
            raise RuntimeError("FFmpeg failed to shut down") from None
        reader.join(timeout=5)
        stderr.close()
    if returncode and (not metadata["truncated"]):
        raise RuntimeError("FFmpeg decoding failed: " + "\n".join(messages))
    if not metadata["timestamps"]:
        raise ValueError("No decodable video frames")
