from __future__ import annotations

import io
import socket
import json
import threading
import uuid
import webbrowser
import zipfile
from pathlib import Path

from flask import Flask, Response, jsonify, request, send_from_directory

from engine import ConversionResult, convert, data_url

BASE = Path(__file__).resolve().parent
app = Flask(__name__, static_folder=str(BASE / "static"), static_url_path="/static")
app.config["MAX_CONTENT_LENGTH"] = 300 * 1024 * 1024
JOBS: dict[str, dict] = {}


def _settings(form) -> dict:
    return {
        "detail": form.get("detail", "standard"),
        "include_gray": form.get("include_gray", "true") == "true",
        "use_ocr": form.get("use_ocr", "false") == "true",
        "replace_text_with_ocr": form.get("replace_text_with_ocr", "false") == "true",
        "paper": form.get("paper", "A3"),
        "orientation": form.get("orientation", "landscape"),
        "margin_mm": float(form.get("margin_mm", 10) or 10),
        "simplify_plan": form.get("simplify_plan", "true") == "true",
        "ocr_visible": form.get("ocr_visible", "false") == "true",
        "match_finished_style": form.get("match_finished_style", "true") == "true",
        "include_photo": form.get("include_photo", "true") == "true",
        "drawing_type": form.get("drawing_type", "auto"),
        "dimension_mm": float(form["dimension_mm"]) if form.get("dimension_mm") else None,
        "scale_denominator": float(form["scale_denominator"]) if form.get("scale_denominator") else None,
        "snap_to_dimensions": form.get("snap_to_dimensions", "true") == "true",
        "total_dimension_mm": float(form["total_dimension_mm"]) if form.get("total_dimension_mm") else None,
        "use_auto_labels": form.get("use_auto_labels", "true") == "true",
    }


def _payload(job_id: str, result: ConversionResult) -> dict:
    return {
        "job_id": job_id,
        "width": result.width,
        "height": result.height,
        "stats": result.stats,
        "layers": (
            [
                {
                    "id": "photo",
                    "name": "写真",
                    "color": "#ffffff",
                    "paths": len(result.photos or ([result.photo] if result.photo else [])),
                    "visible": result.photo_visible,
                }
            ]
            if (result.photos or result.photo)
            else []
        )
        + [
            {
                "id": layer.id,
                "name": layer.name,
                "color": layer.color,
                "paths": len(layer.paths),
                "visible": layer.visible,
            }
            for layer in result.layers
        ],
        "ocr_labels": result.ocr_labels,
        "svg": result.svg(),
        "aligned_instruction": data_url(result.aligned_instruction_png, "image/jpeg")
        if result.aligned_instruction_png
        else None,
    }


@app.get("/")
def index():
    index_file = BASE / "static" / "index.html"
    if not index_file.is_file():
        return "図面ベクター工房の画面ファイルが見つかりません。ZIPを展開し直してください。", 500
    return Response(index_file.read_text(encoding="utf-8"), mimetype="text/html")


@app.get("/health")
def health():
    return jsonify(ok=True, app="図面ベクター工房")


@app.get("/demo/<path:filename>")
def demo_file(filename: str):
    demo_dir = (BASE.parent / "demo_drawings").resolve()
    target = (demo_dir / filename).resolve()
    if demo_dir not in target.parents or not target.is_file():
        return jsonify(error="デモ図面が見つかりません。"), 404
    return send_from_directory(demo_dir, target.name)


@app.post("/api/convert")
def api_convert():
    original = request.files.get("original")
    if not original or not original.filename:
        return jsonify(error="原本図面を選択してください。"), 400
    instruction = request.files.get("instruction")
    try:
        labels = json.loads(request.form.get("labels") or "[]")
        exclusions = json.loads(request.form.get("exclusions") or "[]")
        original_data = original.read()
        instruction_data = instruction.read() if instruction and instruction.filename else None
        settings = _settings(request.form)
    except Exception as exc:
        return jsonify(error=str(exc)), 400
    job_id = uuid.uuid4().hex
    JOBS[job_id] = {"name": Path(original.filename).stem, "status": "running"}
    while len(JOBS) > 5:
        JOBS.pop(next(iter(JOBS)))
    def work():
        try:
            result = convert(original_data, instruction_data, labels=labels, exclusions=exclusions, **settings)
            JOBS[job_id] = {"result": result, "name": Path(original.filename).stem, "status": "done"}
        except Exception as exc:
            import traceback; traceback.print_exc()
            JOBS[job_id] = {"name": Path(original.filename).stem, "status": "error", "error": str(exc)}
    threading.Thread(target=work, daemon=True).start()
    return jsonify(job_id=job_id, status="running"), 202


@app.get("/api/jobs/<job_id>/status")
def api_status(job_id: str):
    job = JOBS.get(job_id)
    if not job:
        return jsonify(error="変換結果が見つかりません。再変換してください。"), 404
    if job.get("status") == "running":
        return jsonify(status="running")
    if job.get("status") == "error":
        return jsonify(status="error", error=job.get("error", "変換に失敗しました。"))
    payload = _payload(job_id, job["result"])
    payload["status"] = "done"
    return jsonify(payload)


@app.post("/api/batch")
def api_batch():
    originals = [f for f in request.files.getlist("originals") if f.filename]
    instructions = [f for f in request.files.getlist("instructions") if f.filename]
    if not originals:
        return jsonify(error="一括変換する原本図面を選択してください。"), 400
    settings = _settings(request.form)
    output = io.BytesIO()
    report = []
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as archive:
        for index, original in enumerate(originals):
            instruction = instructions[index] if index < len(instructions) else None
            try:
                result = convert(
                    original.read(),
                    instruction.read() if instruction else None,
                    **settings,
                )
                stem = Path(original.filename).stem
                archive.writestr(f"{stem}_vector.svg", result.svg())
                archive.writestr(f"{stem}_vector.pdf", result.pdf_bytes())
                archive.writestr(f"{stem}_vector.dxf", result.dxf_bytes())
                report.append({"file": original.filename, "ok": True, "stats": result.stats})
            except Exception as exc:
                report.append({"file": original.filename, "ok": False, "error": str(exc)})
        archive.writestr("変換レポート.json", json.dumps(report, ensure_ascii=False, indent=2))
    output.seek(0)
    return Response(
        output.read(),
        mimetype="application/zip",
        headers={"Content-Disposition": 'attachment; filename="drawing_vectors.zip"'},
    )


@app.post("/api/jobs/<job_id>/labels")
def api_labels(job_id: str):
    job = JOBS.get(job_id)
    if not job:
        return jsonify(error="変換結果が見つかりません。再変換してください。"), 404
    data = request.get_json(silent=True, force=True) or {}
    if isinstance(data, list):
        job["result"].labels = data
    else:
        job["result"].labels = data.get("labels", [])
        if "ocr_labels" in data:
            job["result"].ocr_labels = data["ocr_labels"]
    return jsonify(ok=True, svg=job["result"].svg())


@app.post("/api/jobs/<job_id>/layers")
def api_layers(job_id: str):
    job = JOBS.get(job_id)
    if not job:
        return jsonify(error="変換結果が見つかりません。再変換してください。"), 404
    updates = request.get_json(silent=True, force=True) or []
    by_id = {item.get("id"): item for item in updates if isinstance(item, dict)}
    if "photo" in by_id:
        job["result"].photo_visible = bool(by_id["photo"].get("visible", True))
    for layer in job["result"].layers:
        if layer.id in by_id:
            layer.visible = bool(by_id[layer.id].get("visible", True))
            if by_id[layer.id].get("color"):
                layer.color = str(by_id[layer.id]["color"])
            if by_id[layer.id].get("name"):
                layer.name = str(by_id[layer.id]["name"])
    return jsonify(ok=True, svg=job["result"].svg())




@app.get("/api/jobs/<job_id>/frames-preview")
def frames_preview(job_id: str):
    job = JOBS.get(job_id)
    if not job or job.get("status") != "done":
        return jsonify(error="変換結果が見つかりません。再変換してください。"), 404
    result: ConversionResult = job["result"]
    frames = [l for l in result.labels if l.get("frame")]
    if not frames:
        return jsonify(error="枠がありません。左の「枠」で囲んでください。"), 400
    return jsonify(frames=[{"name": str(l.get("text") or f"枠{i+1}"), "svg": result.cropped(l["frame"]).svg()} for i, l in enumerate(frames)])

@app.get("/api/jobs/<job_id>/frames.zip")
def download_frames(job_id: str):
    job = JOBS.get(job_id)
    if not job:
        return jsonify(error="変換結果が見つかりません。再変換してください。"), 404
    result: ConversionResult = job["result"]
    frames = [l for l in result.labels if l.get("frame")]
    if not frames:
        return jsonify(error="枠がありません。左の「枠」で立面・平面などを囲んでください。"), 400
    import re as _re
    output = io.BytesIO()
    used = {}
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as archive:
        for i, label in enumerate(frames, 1):
            name = _re.sub(r'[\\/:*?"<>|]', "_", str(label.get("text") or f"枠{i}")).strip() or f"枠{i}"
            used[name] = used.get(name, 0) + 1
            if used[name] > 1:
                name = f"{name}_{used[name]}"
            part = result.cropped(label["frame"])
            archive.writestr(f"{name}.svg", part.svg())
            archive.writestr(f"{name}.pdf", part.pdf_bytes())
            archive.writestr(f"{name}.dxf", part.dxf_bytes())
    output.seek(0)
    return Response(output.read(), mimetype="application/zip",
        headers={"Content-Disposition": 'attachment; filename="frames.zip"'})

@app.get("/api/jobs/<job_id>/download.<fmt>")
def download(job_id: str, fmt: str):
    job = JOBS.get(job_id)
    if not job:
        return jsonify(error="変換結果が見つかりません。再変換してください。"), 404
    result: ConversionResult = job["result"]
    if fmt == "svg":
        data, mime = result.svg(), "image/svg+xml"
    elif fmt == "pdf":
        data, mime = result.pdf_bytes(), "application/pdf"
    elif fmt == "dxf":
        data, mime = result.dxf_bytes(), "application/dxf"
    else:
        return jsonify(error="対応していない形式です。"), 400
    return Response(
        data,
        mimetype=mime,
        headers={"Content-Disposition": f'attachment; filename="{job["name"]}_vector.{fmt}"'},
    )


def _free_port(start: int = 8877) -> int:
    for port in range(start, start + 50):
        with socket.socket() as sock:
            try:
                sock.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    raise RuntimeError("空いているポートが見つかりません。")


if __name__ == "__main__":
    import os
    host = os.environ.get("HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", "0")) or _free_port()
    url = f"http://127.0.0.1:{port}"
    if host == "127.0.0.1":
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    print(f"図面ベクター工房: {url}")
    app.run(host=host, port=port, debug=False)
