from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from src.tasks.kis.object_branch import ObjectConstraint, ObjectRetrievalBranch


def test_sparse_object_postings_match_legacy_constraint_scores(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[1]
    idx = tmp_path / "data" / "index_objects"
    idx.mkdir(parents=True)
    # 4 frames, detections per frame: [2,1,2,0]
    np.save(idx / "offsets.npy", np.array([0,2,3,5,5], dtype=np.int64))
    np.save(idx / "class_ids.npy", np.array([0,0,1,0,1], dtype=np.int32))
    np.save(idx / "scores.npy", np.array([.9,.7,.8,.5,.95], dtype=np.float32))
    np.save(idx / "boxes.npy", np.zeros((5,4), dtype=np.float32))
    (idx / "classes.json").write_text(json.dumps([{"class_id":0,"entity":"Person"},{"class_id":1,"entity":"Car"}]), encoding="utf-8")
    metadata=[{"video_id":"V","keyframe_id":str(i)} for i in range(4)]

    legacy=ObjectRetrievalBranch(tmp_path, metadata, min_score=.2)
    assert legacy.ready and not legacy.postings_ready
    presence=ObjectConstraint("Person",0)
    count2=ObjectConstraint("Person",0,count=2,count_mode="exact")
    legacy_presence=legacy._constraint_vector(presence)
    legacy_count=legacy._constraint_vector(count2)

    subprocess.run([sys.executable,str(root/'scripts'/'build_object_postings.py'),'--index-dir',str(idx),'--min-score','0.2','--replace'],cwd=root,check=True,capture_output=True,text=True)
    fast=ObjectRetrievalBranch(tmp_path, metadata, min_score=.2)
    assert fast.postings_ready
    np.testing.assert_allclose(fast._constraint_vector(presence),legacy_presence,atol=5e-4)
    np.testing.assert_allclose(fast._constraint_vector(count2),legacy_count,atol=5e-4)
