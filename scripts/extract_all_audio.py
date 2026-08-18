from pathlib import Path
import subprocess
import time
import signal
import sys

ROOT = Path(__file__).resolve().parents[1]

VIDEO_ROOT = ROOT / "data" / "videos"
AUDIO_ROOT = ROOT / "data" / "asr_audio"
ERROR_LOG = AUDIO_ROOT / "extract_errors.txt"

VIDEO_EXTS = {
    ".mp4", ".mkv", ".avi", ".mov",
    ".webm", ".m4v", ".ts", ".mts"
}

CURRENT_TMP = None


def cleanup_current_tmp():
    global CURRENT_TMP
    if CURRENT_TMP is not None:
        try:
            if CURRENT_TMP.exists():
                CURRENT_TMP.unlink()
                print(f"\n[CLEAN] Removed partial file: {CURRENT_TMP.name}")
        except Exception as exc:
            print(f"\n[WARN] Could not remove partial file: {exc}")


def handle_interrupt(signum=None, frame=None):
    cleanup_current_tmp()
    print("\n[STOP] Interrupted safely. Run the script again later to resume.")
    sys.exit(130)


signal.signal(signal.SIGINT, handle_interrupt)

if hasattr(signal, "SIGTERM"):
    signal.signal(signal.SIGTERM, handle_interrupt)


def ffmpeg_exists():
    try:
        subprocess.run(
            ["ffmpeg", "-version"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=True,
        )
        return True
    except Exception:
        return False


def main():
    global CURRENT_TMP

    if not ffmpeg_exists():
        print("ERROR: ffmpeg was not found in PATH.")
        print("Install FFmpeg, open a NEW CMD, then run this script again.")
        sys.exit(1)

    if not VIDEO_ROOT.exists():
        print(f"ERROR: Video folder does not exist:")
        print(VIDEO_ROOT)
        sys.exit(1)

    AUDIO_ROOT.mkdir(parents=True, exist_ok=True)

    videos = sorted(
        p for p in VIDEO_ROOT.rglob("*")
        if p.is_file() and p.suffix.lower() in VIDEO_EXTS
    )

    if not videos:
        print(f"No videos found under:")
        print(VIDEO_ROOT)
        return

    print(f"Found videos : {len(videos):,}")
    print(f"Input        : {VIDEO_ROOT}")
    print(f"Output       : {AUDIO_ROOT}")
    print("Audio format : FLAC / mono / 16 kHz")
    print("Resume       : enabled")
    print("Ctrl+C       : safe; partial .part.flac is deleted")
    print()

    converted = 0
    skipped = 0
    failed = 0
    processed_this_run = 0

    started = time.time()

    for i, video in enumerate(videos, 1):
        out = AUDIO_ROOT / f"{video.stem}.flac"
        tmp = AUDIO_ROOT / f"{video.stem}.part.flac"

        # A stale partial file from a previous crash/interruption is never trusted.
        if tmp.exists():
            try:
                tmp.unlink()
                print(f"[{i}/{len(videos)}] CLEAN stale {tmp.name}")
            except Exception as exc:
                print(f"[{i}/{len(videos)}] ERROR cannot remove stale partial: {exc}")
                failed += 1
                continue

        # Only a finalized .flac counts as completed.
        if out.exists() and out.stat().st_size > 0:
            skipped += 1
            print(f"[{i}/{len(videos)}] SKIP {video.name}")
            continue

        cmd = [
            "ffmpeg",
            "-hide_banner",
            "-loglevel", "error",
            "-nostdin",
            "-i", str(video),
            "-map", "0:a:0?",
            "-vn",
            "-ac", "1",
            "-ar", "16000",
            "-c:a", "flac",
            "-y",
            str(tmp),
        ]

        print(f"[{i}/{len(videos)}] {video.name} -> {out.name}")

        CURRENT_TMP = tmp

        try:
            result = subprocess.run(
                cmd,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
            )

            if result.returncode != 0:
                raise RuntimeError(
                    result.stderr.strip() or
                    f"ffmpeg exited with code {result.returncode}"
                )

            if not tmp.exists() or tmp.stat().st_size == 0:
                raise RuntimeError(
                    "FFmpeg returned success but temporary audio file is empty."
                )

            # Atomic-ish finalize on the same filesystem.
            tmp.replace(out)
            CURRENT_TMP = None

            converted += 1
            processed_this_run += 1

        except KeyboardInterrupt:
            handle_interrupt()

        except Exception as exc:
            failed += 1

            if tmp.exists():
                try:
                    tmp.unlink()
                except Exception:
                    pass

            CURRENT_TMP = None

            with ERROR_LOG.open("a", encoding="utf-8") as f:
                f.write(f"{video}\n")
                f.write(f"{repr(exc)}\n\n")

            print(f"  ERROR: {exc}")

        elapsed = time.time() - started

        if processed_this_run > 0:
            rate = processed_this_run / max(elapsed, 1e-9)
            remaining = len(videos) - i
            eta = remaining / max(rate, 1e-9)

            print(
                f"  converted={converted} "
                f"skip={skipped} "
                f"failed={failed} "
                f"ETA≈{eta/60:.1f} min"
            )

    cleanup_current_tmp()

    print()
    print("===== FINISHED =====")
    print(f"Converted this run : {converted:,}")
    print(f"Skipped completed  : {skipped:,}")
    print(f"Failed             : {failed:,}")
    print(f"Output             : {AUDIO_ROOT}")

    if failed:
        print(f"Error log          : {ERROR_LOG}")


if __name__ == "__main__":
    main()
