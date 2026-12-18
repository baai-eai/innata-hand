"""Stream RGB frames through the video encoder."""

import queue
import threading
from contextlib import closing
from itertools import islice

import numpy as np
import torch

CHUNK_FRAMES = 4


def _host_chunks(iterator, first_frame):
    yield torch.from_numpy(np.stack((first_frame,))), 1
    while chunk := list(islice(iterator, CHUNK_FRAMES)):
        count = len(chunk)
        chunk.extend([chunk[-1]] * (CHUNK_FRAMES - count))
        yield torch.from_numpy(np.stack(chunk)), count


def _cuda_chunks(iterator, first_frame, device):
    h, w = first_frame.shape[:2]
    host = [
        torch.empty((CHUNK_FRAMES, h, w, 3), dtype=torch.uint8, pin_memory=True) for _ in range(2)
    ]
    host_pixels = [buffer.numpy() for buffer in host]
    gpu = [torch.empty_like(host[0], device=device) for _ in range(2)]
    events = [torch.cuda.Event() for _ in range(2)]
    occupied = [False, False]
    free, ready = queue.Queue(), queue.Queue()
    for slot in range(2):
        free.put(slot)
    stop = threading.Event()
    errors = []

    @torch.inference_mode()
    def producer():
        try:
            first = True
            while not stop.is_set():
                try:
                    slot = free.get(timeout=0.1)
                except queue.Empty:
                    continue
                if occupied[slot]:
                    events[slot].synchronize()
                count = 0
                size = 1 if first else CHUNK_FRAMES
                for index in range(size):
                    try:
                        frame = first_frame if first else next(iterator)
                    except StopIteration:
                        break
                    np.copyto(host_pixels[slot][index], frame)
                    count += 1
                first = False
                if count == 0:
                    ready.put(None)
                    return
                for index in range(count, size):
                    host[slot][index].copy_(host[slot][count - 1])
                ready.put((slot, count, size))
        except BaseException as exc:
            errors.append(exc)
            ready.put(None)

    producer_thread = threading.Thread(target=producer, daemon=True)
    transfer = torch.cuda.Stream(device=device)
    producer_thread.start()
    try:
        while True:
            item = ready.get()
            if item is None:
                break
            slot, count, size = item
            with torch.cuda.stream(transfer):
                gpu[slot][:size].copy_(host[slot][:size], non_blocking=True)
            torch.cuda.current_stream(device).wait_stream(transfer)
            yield gpu[slot][:size], count
            events[slot].record()
            occupied[slot] = True
            free.put(slot)
        if errors:
            raise errors[0]
    finally:
        stop.set()
        producer_thread.join(timeout=10)
        if producer_thread.is_alive():
            raise RuntimeError("Video producer failed to stop")


@torch.inference_mode()
def encode_video(vae, frames, device, capacity, *, progress=None):
    from diffusers.models.autoencoders.autoencoder_kl_wan import patchify

    iterator = iter(frames)
    offset = torch.tensor(vae.config.latents_mean, device=device, dtype=vae.dtype).view(
        1, -1, 1, 1, 1
    )
    scale = torch.tensor(vae.config.latents_std, device=device, dtype=vae.dtype).view(
        1, -1, 1, 1, 1
    )
    latent = None
    total = cursor = 0
    vae.clear_cache()
    try:
        first_frame = next(iterator, None)
        if first_frame is None:
            raise ValueError("No video frames to encode")
        batches = (
            _cuda_chunks(iterator, first_frame, device)
            if device.type == "cuda"
            else _host_chunks(iterator, first_frame)
        )
        with closing(batches):
            for chunk, count in batches:
                pixels = (
                    chunk.to(device=device, dtype=vae.dtype)
                    .permute(3, 0, 1, 2)[None]
                    .div_(127.5)
                    .sub_(1)
                )
                if vae.config.patch_size:
                    pixels = patchify(pixels, patch_size=vae.config.patch_size)
                vae._enc_conv_idx = [0]
                with torch.profiler.record_function("vae_chunk"):
                    encoded = vae.encoder(
                        pixels, feat_cache=vae._enc_feat_map, feat_idx=vae._enc_conv_idx
                    )
                    mean = vae.quant_conv(encoded).chunk(2, 1)[0]
                    z = ((mean - offset) / scale)[0]
                valid_knots = 1 if total == 0 else (count + 3) // 4
                z = z[:, :valid_knots]
                if latent is None:
                    latent = torch.empty(
                        (z.shape[0], 1 + (capacity + 2) // 4, *z.shape[-2:]),
                        device=device,
                        dtype=z.dtype,
                    )
                if cursor + z.shape[1] > latent.shape[1]:
                    raise ValueError("Latent capacity exceeded")
                latent[:, cursor : cursor + z.shape[1]].copy_(z)
                cursor += z.shape[1]
                total += count
                if progress and (total < 10 or total % 200 == 1):
                    progress("vae", total)
    finally:
        if hasattr(iterator, "close"):
            iterator.close()
        vae.clear_cache()
    assert latent is not None and cursor == 1 + (total + 2) // 4
    return latent[:, :cursor], total
