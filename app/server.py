from __future__ import annotations

import io
import socket
import json
import threading
import pickle
import uuid
import webbrowser
import zipfile
from pathlib import Path

from flask import Flask, Response, jsonify, request, send_from_directory

from engine import ConversionResult, convert, data_url

BASE = Path(__file__).resolve().parent
APP_VERSION = "1.8.0"
app = Flask(__name__, static_folder=str(BASE / "static"), static_url_path="/static")
app.config["MAX_CONTENT_LENGTH"] = 300 * 1024 * 1024
JOBS: dict[str, dict] = {}

def _get_job(job_id):
    job = JOBS.get(job_id)
    if job:
        return job
    try:
        f = BASE.parent / f".job_{job_id}.pkl"
        if f.is_file():
            job = pickle.loads(f.read_bytes())
            JOBS[job_id] = job
            return job
    except Exception:
        pass
    return None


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


@app.after_request
def _no_cache(response):
    # 古い画面がブラウザに残って最新版と食い違う事故を防ぐ
    if request.path == "/" or request.path.startswith("/static/") or request.path == "/health":
        response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
        response.headers["Pragma"] = "no-cache"
    return response


@app.get("/")
def index():
    index_file = BASE / "static" / "index.html"
    if not index_file.is_file():
        return "図面ベクター工房の画面ファイルが見つかりません。ZIPを展開し直してください。", 500
    html = index_file.read_text(encoding="utf-8").replace("__APP_VERSION__", APP_VERSION)
    return Response(html, mimetype="text/html")


@app.get("/health")
def health():
    import os
    return jsonify(ok=True, app="図面ベクター工房", version=APP_VERSION, pid=os.getpid())


@app.post("/api/shutdown")
def shutdown():
    # 新しい起動が古い画面プログラムを止めるための、同じパソコン内だけの入口
    if request.remote_addr not in ("127.0.0.1", "::1"):
        return jsonify(error="この操作は同じパソコンからだけできます。"), 403
    import os
    threading.Timer(0.2, lambda: os._exit(0)).start()
    return jsonify(ok=True, version=APP_VERSION)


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
    while len(JOBS) > 20:
        JOBS.pop(next(iter(JOBS)))
    def work():
        try:
            result = convert(original_data, instruction_data, labels=labels, exclusions=exclusions, **settings)
            JOBS[job_id] = {"result": result, "name": Path(original.filename).stem, "status": "done"}
            try:
                (BASE.parent / f".job_{job_id}.pkl").write_bytes(pickle.dumps(JOBS[job_id]))
            except Exception:
                pass
        except Exception as exc:
            import traceback; traceback.print_exc()
            JOBS[job_id] = {"name": Path(original.filename).stem, "status": "error", "error": str(exc)}
    threading.Thread(target=work, daemon=True).start()
    return jsonify(job_id=job_id, status="running"), 202


@app.get("/api/jobs/<job_id>/status")
def api_status(job_id: str):
    job = _get_job(job_id)
    if not job:
        return jsonify(error="変換結果が見つかりません。再変換してください。"), 404
    if job.get("status") == "running":
        return jsonify(status="running")
    if job.get("status") == "error":
        return jsonify(status="error", error=job.get("error", "変換に失敗しました。"))
    payload = _payload(job_id, job["result"])
    payload["status"] = "done"
        payload["job_id"] = job_id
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
    job = _get_job(job_id)
    if not job or job.get("status") != "done":
        return jsonify(error="変換がまだ終わっていません。終わってから操作してください。"), 409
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
    job = _get_job(job_id)
    if not job or job.get("status") != "done":
        return jsonify(error="変換がまだ終わっていません。終わってから操作してください。"), 409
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
    job = _get_job(job_id)
    if not job or job.get("status") != "done":
        return jsonify(error="変換結果が見つかりません。再変換してください。"), 404
    result: ConversionResult = job["result"]
    frames = [l for l in result.labels if l.get("frame")]
    if not frames:
        return jsonify(error="枠がありません。左の「枠」で囲んでください。"), 400
    return jsonify(frames=[{"name": str(l.get("text") or f"枠{i+1}"), "svg": result.cropped(l["frame"]).svg()} for i, l in enumerate(frames)])

@app.get("/api/jobs/<job_id>/frames.zip")
def download_frames(job_id: str):
    job = _get_job(job_id)
    if not job or job.get("status") != "done":
        return jsonify(error="変換がまだ終わっていません。終わってから書き出してください。"), 409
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
    job = _get_job(job_id)
    if not job or job.get("status") != "done":
        return jsonify(error="変換がまだ終わっていません。終わってから書き出してください。"), 409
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


def _stop_previous_instances() -> None:
    """前に開いた古い画面プログラムが残っていたら止める。

    古い黒い画面が残ると、更新しても古い画面につながって
    「ボタンがない」「エラーになる」事故が起きるため。
    """
    import time
    import urllib.request
    stopped = False
    for port in range(8877, 8897):
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=0.3) as resp:
                info = json.loads(resp.read().decode("utf-8"))
        except Exception:
            continue
        if info.get("app") != "図面ベクター工房":
            continue
        try:
            req = urllib.request.Request(f"http://127.0.0.1:{port}/api/shutdown", method="POST")
            urllib.request.urlopen(req, timeout=1).read()
            print(f"前回の画面プログラム（版 {info.get('version', '不明')}）を止めました。")
            stopped = True
        except Exception:
            print("前回の画面プログラムが残っています。黒い画面を全部閉じてから開き直してください。")
    if stopped:
        time.sleep(0.6)


if __name__ == "__main__":
    import os
    host = os.environ.get("HOST", "127.0.0.1")
    if host == "127.0.0.1" and not os.environ.get("PORT"):
        _stop_previous_instances()
    port = int(os.environ.get("PORT", "0")) or _free_port()
    url = f"http://127.0.0.1:{port}"
    if host == "127.0.0.1":
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    print(f"図面ベクター工房 v{APP_VERSION}: {url}")
    print("この黒い画面を開いている間だけ使えます。閉じるとソフトも止まります。")
    app.run(host=host, port=port, debug=False)
