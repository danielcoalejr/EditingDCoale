import json

import pytest

from shortforge import ffmpeg
from shortforge.intake import DuplicateSource, IntakeError, ingest_file
from shortforge.pipeline import run_job


def test_full_pipeline_with_sidecar_transcript(store, sample_clip, sidecar_json):
    job = ingest_file(store, sample_clip, "danny_cole", ["tiktok", "youtube_shorts"])
    (store.dir(job.id) / "transcript.sidecar.json").write_bytes(sidecar_json.read_bytes())
    job = run_job(store, job.id)
    assert job.status == "done", job.stages
    assert job.stages["transcribe"].handled_by == "sidecar"
    for e in job.exports:
        info = ffmpeg.probe(__import__("pathlib").Path(e.path))
        assert (info.width, info.height) == (1080, 1920)
        assert info.has_audio and 3 < info.duration <= 60
        meta = json.loads(open(e.metadata_path).read())
        assert meta["title"] and len(meta["hashtags"]) <= 5
    plan = json.loads(store.path(job.id, "plan.json").read_text())
    assert plan["cuts"][0]["role"] == "hook"          # cold open
    assert plan["cuts"][0]["start"] >= 4.0                # a later, stronger line opens the edit


def test_rerun_from_render_after_plan_edit(store, sample_clip, sidecar_json):
    job = ingest_file(store, sample_clip, "sideline_summit", ["tiktok"])
    (store.dir(job.id) / "transcript.sidecar.json").write_bytes(sidecar_json.read_bytes())
    run_job(store, job.id)
    p = store.path(job.id, "plan.json")
    plan = json.loads(p.read_text())
    plan["cuts"] = plan["cuts"][:1]
    p.write_text(json.dumps(plan))
    job = run_job(store, job.id, from_stage="render")
    assert job.exports[0].duration < 4


def test_intake_rejects_duplicates_and_bad_files(store, sample_clip, tmp_path):
    ingest_file(store, sample_clip, "danny_cole")
    with pytest.raises(DuplicateSource):
        ingest_file(store, sample_clip, "danny_cole")
    ingest_file(store, sample_clip, "sideline_summit")        # same clip, other brand is fine
    bad = tmp_path / "notes.txt"
    bad.write_text("x")
    with pytest.raises(IntakeError):
        ingest_file(store, bad, "danny_cole")
    with pytest.raises(KeyError):
        ingest_file(store, sample_clip, "no_such_brand", allow_duplicate=True)


def test_silent_video_without_audio_stream(store, tmp_path):
    import subprocess
    clip = tmp_path / "mute.mp4"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc2=s=720x1280:r=30",
                    "-t", "6", "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", str(clip)], check=True)
    job = ingest_file(store, clip, "danny_cole", ["instagram_reels"])
    job = run_job(store, job.id)
    assert job.status == "done"
    assert ffmpeg.probe(__import__("pathlib").Path(job.exports[0].path)).has_audio


def test_sequence_intake_joins_clips_and_fixes_rotation(store, tmp_path):
    import json
    import subprocess
    from pathlib import Path

    from shortforge.intake import ingest_sequence
    a, b = tmp_path / "a.mp4", tmp_path / "b.mov"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc2=s=720x1280:r=30",
                    "-f", "lavfi", "-i", "sine=f=300:sample_rate=44100", "-t", "3", "-c:v", "libx264",
                    "-preset", "ultrafast", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(a)], check=True)
    # landscape, no audio, "missing rotation metadata"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc2=s=1280x720:r=60",
                    "-t", "2", "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", str(b)], check=True)
    job = ingest_sequence(store, [a, b], "danny_cole", ["tiktok"], rotate={"b.mov": 90})
    m = job.source.media
    assert (m.width, m.height) == (1080, 1920) and m.has_audio
    assert abs(m.duration - 5.0) < 0.3
    clips = json.loads((store.dir(job.id) / "clips.json").read_text())
    assert [c["file"] for c in clips] == ["a.mp4", "b.mov"] and clips[1]["rotate"] == 90
    assert abs(clips[1]["start"] - 3.0) < 0.1
    assert Path(job.source.path).suffix == ".mkv"
