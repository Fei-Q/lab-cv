#!/usr/bin/env python3
"""Prepare a CPU-only four-task FineBio -> Qwen pilot bundle.

Requirements: Python >=3.10, Pillow, ffmpeg, ffprobe. No GPU or model inference.
Run:
  python scripts/prepare_four_task_pilot.py \
    --labcv-root /content/drive/MyDrive/lab-cv
"""
import argparse
import hashlib
import io
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

from PIL import Image

DEFAULT_ANCHORS = ("P05_02_02_004219.jpg", "P32_07_01_004286.jpg")
CONDITIONS = ("video_only", "steps_actions", "full_dino", "full_deformable_detr")
SYSTEM = (
    "The video is primary evidence. Model predictions are fallible hypotheses. "
    "Describe visible actions, objects, hands, temporal changes and uncertainty. "
    "Do not convert expected protocol steps into claims of observed events."
)
QUESTION = (
    "Examine the ordered video frames. Summarize the scene and reconstruct visible "
    "actions and interactions, including approximate relative event times and "
    "manipulated/affected objects when visually supported. Separate observations "
    "from interpretations. Return JSON with scene_summary (string), events "
    "(list with start_s, end_s, action, actor, manipulated_object, affected_object, "
    "evidence, certainty), procedure_context (string or null), uncertainties (list)."
)

def read(path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Missing input prediction: {path}")
    return json.loads(path.read_text(encoding="utf-8"))

def clip_overlap(r, start, end):
    return float(r["end_s"]) > start and float(r["start_s"]) < end

def interval(r, start, end):
    return [round(max(float(r["start_s"]), start)-start, 2),
            round(min(float(r["end_s"]), end)-start, 2)]

def step_hints(path, start, end):
    d = read(path)
    rows = [r for r in d["segments"]
            if r["label"] != "background" and clip_overlap(r, start, end)]
    return [{"label":r["label"], "interval_s":interval(r, start, end),
             "score_native":r.get("mean_softmax_score"), "raw_id":r["id"]}
            for r in sorted(rows,key=lambda x:x["start_s"])[:5]]

def action_hints(path, start, end, max_actions):
    d = read(path)
    rows = [r for r in d if r.get("prediction_head") == "atomic_operation"
            and r.get("temporal_interval_valid") is True
            and clip_overlap(r, start, end)]
    rows.sort(key=lambda r:-float(r["score_native"]))
    out, seen = [], set()
    for r in rows:
        midpoint = (max(float(r["start_s"]),start) +
                    min(float(r["end_s"]),end))/2
        # Prompt-only redundancy suppression; original predictions are untouched.
        key = (r["label_native"],round(midpoint/1.5))
        if key in seen:
            continue
        seen.add(key)
        out.append({"label":r["label_native"],
                    "interval_s":interval(r,start,end),
                    "score_native":round(float(r["score_native"]),4),
                    "raw_id":r["candidate_id"]})
        if len(out)==max_actions:break
    return out

def norm_bbox(b, w, h):
    return [round(float(v)/(w if i%2==0 else h),3) for i,v in enumerate(b)]

def object_hints(path, max_objects, min_score):
    d=read(path)
    w,h=d["original_image_size"]
    rows=sorted(d["predictions"],key=lambda x:-float(x["score_native"]))
    rows=[r for r in rows if float(r["score_native"])>=min_score][:max_objects]
    return [{"label":r["class_name"],
             "bbox_xyxy_norm":norm_bbox(r["bbox_xyxy_px"],w,h),
             "score_native":round(float(r["score_native"]),4)}
            for r in rows]

def hand_hints(path):
    d=read(path)
    w,h=d["image_size_wh"]
    rows=[]
    for label in ("left_hand","right_hand"):
        candidates=d["native_detections_by_class"].get(label,[])
        if not candidates:continue
        a=max(candidates,key=lambda x:float(x[4]))
        rows.append({"label":label,"bbox_xyxy_norm":norm_bbox(a[:4],w,h),
                     "score_native":round(float(a[4]),4),
                     "hand_state_native":float(a[5]),
                     "manipulated_state_native":float(a[9]),
                     "affecting_state_native":float(a[10]),
                     "affected_state_native":float(a[11]),
                     "offset_native":[round(float(x),4) for x in a[6:9]]})
    return rows

def format_hints(cond, steps, actions, dino, deform, hands):
    if cond=="video_only":
        return "No auxiliary model hypotheses."
    parts=["Unverified candidate labels from specialized CV models:"]
    parts.append("MS-TCN++ procedure steps: "+json.dumps(steps))
    parts.append("ActionFormer fused atomic operations: "+json.dumps(actions))
    if cond in ("full_dino","full_deformable_detr"):
        model = "DINO" if cond=="full_dino" else "Deformable DETR"
        obj = dino if cond=="full_dino" else deform
        parts.append(model+" boxes at CENTRAL image ONLY: "+json.dumps(obj))
        parts.append("Modified DINO hands at CENTRAL image ONLY: "+json.dumps(hands))
        parts.append("Hand/object association is unverified; do not assert contact from native offsets.")
    return "\n".join(parts)

def duration(video):
    text=subprocess.check_output(
        ["ffprobe","-v","error","-show_entries","format=duration",
         "-of","default=noprint_wrappers=1:nokey=1",str(video)],text=True)
    return float(text.strip())

def resize_jpg(image, edge):
    im=image.convert("RGB")
    im.thumbnail((edge,edge),Image.Resampling.LANCZOS)
    buf=io.BytesIO()
    im.save(buf,format="JPEG",quality=90)
    return buf.getvalue()

def video_jpg(video, time_s, edge):
    p=subprocess.run(
        ["ffmpeg","-hide_banner","-loglevel","error","-ss",str(time_s),
         "-i",str(video),"-frames:v","1","-f","image2pipe","-vcodec","mjpeg","-"],
        stdout=subprocess.PIPE,stderr=subprocess.PIPE)
    if p.returncode or not p.stdout:
        raise RuntimeError(f"ffmpeg frame extraction failed at {time_s}: {p.stderr[-600:]!r}")
    with Image.open(io.BytesIO(p.stdout)) as im:
        return resize_jpg(im,edge)

def build(a):
    root=a.labcv_root.expanduser().resolve()
    fin=root/"FineBio_data"
    base=root/"v2_outputs"
    spatial=base/"spatial_three_model_audit_v1"
    cases={}
    file_blobs=[]
    for anchor in a.anchors:
        name=Path(anchor).name
        vid,frame=Path(name).stem.rsplit("_",1)
        assert len(vid.split("_"))==3 and frame.isdigit(),name
        src=fin/"videos_fpv/videos_fpv_valid"/(vid+".mp4")
        jpg=fin/"object_detection_images"/name
        assert src.is_file() and jpg.is_file(),(src,jpg)
        dino_path=spatial/"dino"/vid/(Path(name).stem+".json")
        dino_meta=read(dino_path)
        assert dino_meta["image_file"]==name
        fps=dino_meta.get("fps_verified")
        if not fps or fps<=0:raise ValueError("Verified FPS required: "+vid)
        center=int(frame)/float(fps)
        length=duration(src)
        if length<a.window_seconds:raise ValueError("Video shorter than clip: "+vid)
        start=max(0.,min(center-a.window_seconds/2,length-a.window_seconds))
        end=start+a.window_seconds
        steps=step_hints(base/"mstcn_valid_batch"/vid/"segments_all.json",start,end)
        acts=action_hints(base/"actionformer_valid_batch"/vid/"candidates_all.json",
                          start,end,a.max_actions)
        dino=object_hints(dino_path,a.max_objects,a.min_score)
        deform=object_hints(spatial/"deformable_detr"/vid/
                           (Path(name).stem+".json"),a.max_objects,a.min_score)
        hand=hand_hints(spatial/"hand_object_dino"/(Path(name).stem+".json"))
        frames=[]
        for i in range(a.num_frames):
            relative=i*a.window_seconds/(a.num_frames-1)
            timestamp=start+relative
            if i==a.num_frames//2:
                # Exact image used for spatial predictions; FPS origin +/- one frame.
                with Image.open(jpg) as im:
                    binary=resize_jpg(im,a.max_image_edge)
                timestamp=center
                relative=center-start
                frame_source="finebio_exact_spatial_jpg"
            else:
                binary=video_jpg(src,timestamp,a.max_image_edge)
                frame_source="ffmpeg_approx_video_seek"
            arc=f"frames/{Path(name).stem}_f{i:02d}.jpg"
            file_blobs.append((arc,binary))
            frames.append({"relative_s":round(relative,5),"path":arc,
                           "source":frame_source,
                           "source_time_s_approx":round(timestamp,5),
                           "sha256":hashlib.sha256(binary).hexdigest()})
        cases[name]={"video_id":vid,"anchor_image":name,
                     "clip_start_s":round(start,5),"clip_end_s":round(end,5),
                     "timebase_frame_origin_uncertain":True,"frames":frames,
                     "hints":{c:format_hints(c,steps,acts,dino,deform,hand)
                              for c in CONDITIONS},
                     "source_counts":{"steps":len(steps),"atomic":len(acts),
                                      "dino_objects":len(dino),
                                      "deform_objects":len(deform),"hand_rows":len(hand)}}
        print(vid,"evidence:",cases[name]["source_counts"],flush=True)
    meta={"schema_version":"finebio-mini8-cv-qwen-v1",
          "experiment":"four_task_4conditions_2clips_v1",
          "created_utc":datetime.now(timezone.utc).isoformat(),
          "dataset":"FineBio FPV validation; anchor-selected diagnostic, not unbiased recall evaluation",
          "reference_labels_passed_to_qwen":False,
          "model_id":"unsloth/Qwen3-VL-8B-Instruct-bnb-4bit",
          "processor_id":"Qwen/Qwen3-VL-8B-Instruct",
          "conditions":list(CONDITIONS),"anchors":list(cases),"cases":cases,
          "question":QUESTION,"system_text":SYSTEM,
          "settings":{"window_seconds":a.window_seconds,"num_frames":a.num_frames,
                      "max_image_edge":a.max_image_edge,"max_new_tokens":a.max_new_tokens,
                      "max_actions":a.max_actions,"max_objects":a.max_objects,
                      "min_score":a.min_score,"do_sample":False}}
    output=(a.output or base/"cv_qwen_four_task_pilot_v1").expanduser().resolve()
    output.mkdir(parents=True,exist_ok=True)
    path=output/"mini8_input_bundle.zip"
    with ZipFile(path,"w",ZIP_DEFLATED,compresslevel=6) as z:
        z.writestr("metadata.json",json.dumps(meta,indent=2,ensure_ascii=False)+"\n")
        for filename,blob in file_blobs:z.writestr(filename,blob)
    with ZipFile(path) as z:
        assert z.testzip() is None and len(z.namelist())==1+len(file_blobs)
    h=hashlib.sha256(path.read_bytes()).hexdigest()
    print("Bundle:",path,"bytes:",path.stat().st_size,"sha256:",h)
    print("Configured Qwen calls:",len(cases)*len(CONDITIONS),
          "(no model inference performed)")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--labcv-root",type=Path,required=True)
    p.add_argument("--output",type=Path)
    p.add_argument("--anchors",nargs="+",default=list(DEFAULT_ANCHORS))
    p.add_argument("--window-seconds",type=float,default=6.)
    p.add_argument("--num-frames",type=int,default=9)
    p.add_argument("--max-image-edge",type=int,default=448)
    p.add_argument("--max-new-tokens",type=int,default=512)
    p.add_argument("--max-actions",type=int,default=6)
    p.add_argument("--max-objects",type=int,default=8)
    p.add_argument("--min-score",type=float,default=0.25)
    a=p.parse_args()
    assert a.window_seconds>0 and a.num_frames>=3 and a.num_frames%2==1
    assert a.max_image_edge>0 and a.max_actions>0 and a.max_objects>0
    build(a)

if __name__=="__main__":
    main()
