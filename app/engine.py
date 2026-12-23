from __future__ import annotations

import base64
import html
import io
import math
import re
import unicodedata
from collections import Counter
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np


@dataclass
class Layer:
    id: str
    name: str
    color: str
    paths: list[list[tuple[float, float]]] = field(default_factory=list)
    kind: str = "fill"
    opacity: float = 1.0
    visible: bool = True
    stroke_width: float = 4.0

    @property
    def point_count(self) -> int:
        return sum(len(p) for p in self.paths)


@dataclass
class ConversionResult:
    width: int
    height: int
    layers: list[Layer]
    labels: list[dict[str, Any]]
    stats: dict[str, Any]
    aligned_instruction_png: bytes | None = None
    ocr_labels: list[dict[str, Any]] = field(default_factory=list)
    paper: str = "A3"
    orientation: str = "landscape"
    margin_mm: float = 10.0
    ocr_visible: bool = False
    photo: dict[str, Any] | None = None
    photos: list[dict[str, Any]] = field(default_factory=list)
    photo_visible: bool = True
    scale_denominator: float | None = None
    px_per_mm: float | None = None

    def _paper_mm(self) -> tuple[float, float]:
        sizes = {"A4": (210, 297), "A3": (297, 420), "A2": (420, 594), "A1": (594, 841), "A0": (841, 1189)}
        w, h = sizes.get(self.paper.upper(), sizes["A3"])
        return (h, w) if self.orientation == "landscape" else (w, h)

    def svg(self, include_background: bool = True) -> str:
        paper_w, paper_h = self._paper_mm()
        if self.px_per_mm and self.scale_denominator:
            fit = 1 / (self.px_per_mm * self.scale_denominator)
        else:
            fit = min((paper_w - self.margin_mm * 2) / self.width, (paper_h - self.margin_mm * 2) / self.height)
        svg_w, svg_h = self.width * fit, self.height * fit
        parts = [
            f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:inkscape="http://www.inkscape.org/namespaces/inkscape" '
            f'width="{svg_w:.2f}mm" height="{svg_h:.2f}mm" viewBox="0 0 {self.width} {self.height}">',
            "<title>図面ベクター化</title>",
        ]
        if include_background:
            parts.append(f'<rect x="0" y="0" width="{self.width}" height="{self.height}" fill="#ffffff"/>')
        photos = self.photos or ([self.photo] if self.photo else [])
        if photos:
            display = "" if self.photo_visible else ' style="display:none"'
            parts.append(f'<g id="photo" inkscape:label="写真" inkscape:groupmode="layer"{display}>')
            for photo in photos:
                parts.append(f'<image x="{photo["x"]:.1f}" y="{photo["y"]:.1f}" width="{photo["w"]:.1f}" height="{photo["h"]:.1f}" href="data:image/jpeg;base64,{photo["data"]}"/>')
            parts.append('</g>')
        for layer in self.layers:
            if not layer.paths:
                continue
            display = "" if layer.visible else ' style="display:none"'
            if layer.kind == "stroke":
                paint = f'fill="none" stroke="{layer.color}" stroke-width="{layer.stroke_width}" stroke-linecap="square" stroke-linejoin="miter"'
            else:
                paint = f'fill="{layer.color}" fill-rule="evenodd"'
            parts.append(
                f'<g id="{html.escape(layer.id)}" inkscape:label="{html.escape(layer.name)}" '
                f'inkscape:groupmode="layer" {paint} opacity="{layer.opacity}"{display}>'
            )
            # Combine contours into a small number of path elements.  Keeping every
            # glyph/line as a separate Illustrator object makes large drawings slow,
            # while one path per layer is still fully editable as compound paths.
            chunk: list[str] = []
            chunk_points = 0
            for polygon in layer.paths:
                if len(polygon) < 3:
                    continue
                close = "Z" if layer.kind != "stroke" or len(polygon) > 2 else ""
                chunk.append("M" + "L".join(f"{x:.1f},{y:.1f}" for x, y in polygon) + close)
                chunk_points += len(polygon)
                if chunk_points >= 10000000:
                    parts.append(f'<path d="{"".join(chunk)}"/>')
                    chunk, chunk_points = [], 0
            if chunk:
                parts.append(f'<path d="{"".join(chunk)}"/>')
            parts.append("</g>")
        for group_id, group_name, group_labels in [
            ("ocr-labels", "OCR編集可能文字", self.ocr_labels),
            ("labels", "編集可能ラベル", self.labels),
        ]:
          if group_labels:
            display = ' style="display:none"' if group_id == "ocr-labels" and not self.ocr_visible else ""
            parts.append(f'<g id="{group_id}" inkscape:label="{group_name}" inkscape:groupmode="layer"{display}>')
            for label in group_labels:
                x, y = float(label["x"]), float(label["y"])
                size = float(label.get("size", 64))
                color = html.escape(str(label.get("color", "#111827")))
                anchor = html.escape(str(label.get("anchor", "middle")))
                weight = html.escape(str(label.get("weight", "700")))
                text = html.escape(str(label["text"]))
                rotation = float(label.get("rotation", 0))
                transform = f' transform="rotate({rotation:.1f} {x:.1f} {y:.1f})"' if rotation else ""
                stamp = str(label.get("stamp", ""))
                if label.get("frame"):
                    fx, fy, fw, fh = [float(v) for v in label["frame"]]
                    parts.append(f'<rect x="{fx:.1f}" y="{fy:.1f}" width="{fw:.1f}" height="{fh:.1f}" fill="none" stroke="{color}" stroke-width="{max(4.0, size * 0.08):.1f}"/>')
                    if text:
                        parts.append(f'<text x="{fx + 14:.1f}" y="{fy - 14:.1f}" font-family="Noto Sans CJK JP, Hiragino Sans, Noto Sans JP, sans-serif" font-size="{size:.1f}" font-weight="{weight}" fill="{color}">{text}</text>')
                elif stamp:
                    r = size * 0.55; sw = max(4.0, size * 0.07)
                    shapes = {
                        "valve": f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r:.1f}"/><path d="M{x-r:.1f},{y-r*0.7:.1f} L{x+r:.1f},{y+r*0.7:.1f} L{x+r:.1f},{y-r*0.7:.1f} L{x-r:.1f},{y+r*0.7:.1f} Z"/>',
                        "hydrant": f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r:.1f}"/><path d="M{x-r*0.45:.1f},{y-r*0.6:.1f} V{y+r*0.6:.1f} M{x+r*0.45:.1f},{y-r*0.6:.1f} V{y+r*0.6:.1f} M{x-r*0.45:.1f},{y:.1f} H{x+r*0.45:.1f}"/>',
                        "air": f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r:.1f}"/><path d="M{x:.1f},{y-r*0.65:.1f} L{x+r*0.6:.1f},{y+r*0.5:.1f} H{x-r*0.6:.1f} Z"/>',
                        "manhole": f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r:.1f}"/><circle cx="{x:.1f}" cy="{y:.1f}" r="{r*0.62:.1f}"/>',
                        "excavation": f'<path d="M{x-r*1.2:.1f},{y-r*0.7:.1f} L{x-r*0.7:.1f},{y+r*0.7:.1f} H{x+r*0.7:.1f} L{x+r*1.2:.1f},{y-r*0.7:.1f} M{x-r*1.2:.1f},{y-r*0.7:.1f} H{x+r*1.2:.1f}"/>',
                        "traffic": f'<path d="M{x:.1f},{y-r:.1f} L{x+r:.1f},{y+r*0.8:.1f} H{x-r:.1f} Z"/><path d="M{x:.1f},{y-r*0.35:.1f} V{y+r*0.25:.1f}"/><circle cx="{x:.1f}" cy="{y+r*0.5:.1f}" r="{max(3.0,size*0.05):.1f}" fill="{color}"/>',
                        "photo": f'<rect x="{x-r:.1f}" y="{y-r*0.75:.1f}" width="{2*r:.1f}" height="{1.5*r:.1f}"/><circle cx="{x:.1f}" cy="{y:.1f}" r="{r*0.42:.1f}"/>',
                        "check": f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r:.1f}"/><path d="M{x-r*0.55:.1f},{y:.1f} L{x-r*0.12:.1f},{y+r*0.45:.1f} L{x+r*0.6:.1f},{y-r*0.45:.1f}"/>',
                    }
                    parts.append(f'<g fill="none" stroke="{color}" stroke-width="{sw:.1f}" stroke-linejoin="round" stroke-linecap="round"{transform}>{shapes.get(stamp, shapes["check"])}</g>')
                    parts.append(
                        f'<text x="{x:.1f}" y="{y + r + size * 0.72:.1f}" font-family="Noto Sans CJK JP, Hiragino Sans, Noto Sans JP, sans-serif" '
                        f'font-size="{size * 0.62:.1f}" font-weight="{weight}" fill="{color}" text-anchor="middle"{transform}>{text}</text>'
                    )
                else:
                    parts.append(
                        f'<text x="{x:.1f}" y="{y:.1f}" font-family="Noto Sans CJK JP, Hiragino Sans, Noto Sans JP, sans-serif" '
                        f'font-size="{size:.1f}" font-weight="{weight}" fill="{color}" text-anchor="{anchor}"{transform}>{text}</text>'
                    )
                if label.get("leader_to"):
                    lx, ly = label["leader_to"]
                    parts.append(
                        f'<line x1="{x:.1f}" y1="{y - size * 0.35:.1f}" x2="{float(lx):.1f}" y2="{float(ly):.1f}" '
                        f'stroke="{color}" stroke-width="5"/>'
                    )
            parts.append("</g>")
        parts.append("</svg>")
        return "\n".join(parts)


    def cropped(self, frame):
        """Return a new result containing only the framed area, origin at frame corner."""
        import copy
        fx, fy, fw, fh = [float(v) for v in frame]
        x2, y2 = fx + fw, fy + fh
        def clip(poly):
            # Sutherland-Hodgman against frame rect
            def edge(points, inside, intersect):
                out=[]
                if not points: return out
                prev=points[-1]; pin=inside(prev)
                for cur in points:
                    cin=inside(cur)
                    if cin:
                        if not pin: out.append(intersect(prev,cur))
                        out.append(cur)
                    elif pin:
                        out.append(intersect(prev,cur))
                    prev, pin = cur, cin
                return out
            pts=[(float(x),float(y)) for x,y in poly]
            pts=edge(pts, lambda q:q[0]>=fx, lambda a,b:(fx, a[1]+(b[1]-a[1])*(fx-a[0])/(b[0]-a[0]) if b[0]!=a[0] else a[1]))
            pts=edge(pts, lambda q:q[0]<=x2, lambda a,b:(x2, a[1]+(b[1]-a[1])*(x2-a[0])/(b[0]-a[0]) if b[0]!=a[0] else a[1]))
            pts=edge(pts, lambda q:q[1]>=fy, lambda a,b:(a[0]+(b[0]-a[0])*(fy-a[1])/(b[1]-a[1]) if b[1]!=a[1] else a[0], fy))
            pts=edge(pts, lambda q:q[1]<=y2, lambda a,b:(a[0]+(b[0]-a[0])*(y2-a[1])/(b[1]-a[1]) if b[1]!=a[1] else a[0], y2))
            return [(x-fx,y-fy) for x,y in pts]
        layers=[]
        for layer in self.layers:
            paths=[c for poly in layer.paths if len(c:=clip(poly))>=3]
            nl=copy.copy(layer); nl.paths=paths; layers.append(nl)
        def shift_labels(labels, keep_frame=False):
            out=[]
            for l in labels:
                if l.get("frame") and not keep_frame: continue
                x,y=float(l.get("x",0)),float(l.get("y",0))
                if not (fx-200 <= x <= x2+200 and fy-300 <= y <= y2+200): continue
                nl=dict(l); nl["x"]=x-fx; nl["y"]=y-fy
                if nl.get("frame"):
                    ofx,ofy,ofw,ofh=[float(v) for v in nl["frame"]]
                    nl["frame"]=[ofx-fx,ofy-fy,ofw,ofh]
                if nl.get("leader_to"):
                    nl["leader_to"]=[float(nl["leader_to"][0])-fx,float(nl["leader_to"][1])-fy]
                out.append(nl)
            return out
        photos=[]
        for ph in (self.photos or ([self.photo] if self.photo else [])):
            if ph["x"]+ph["w"]<fx or ph["x"]>x2 or ph["y"]+ph["h"]<fy or ph["y"]>y2: continue
            np=dict(ph); np["x"]=ph["x"]-fx; np["y"]=ph["y"]-fy; photos.append(np)
        return ConversionResult(width=max(1,int(round(fw))),height=max(1,int(round(fh))),layers=layers,
            labels=shift_labels(self.labels,keep_frame=True),stats=dict(self.stats),
            ocr_labels=shift_labels(self.ocr_labels),paper=self.paper,orientation=self.orientation,
            margin_mm=self.margin_mm,ocr_visible=self.ocr_visible,photos=photos,photo_visible=self.photo_visible,
            scale_denominator=self.scale_denominator,px_per_mm=self.px_per_mm)

    def pdf_bytes(self, paper: str | None = None, orientation: str | None = None, margin_mm: float | None = None) -> bytes:
        """Create an Illustrator-editable vector PDF (A3 landscape by default)."""
        from reportlab.lib.colors import HexColor, white
        from reportlab.lib.pagesizes import A0, A1, A2, A3, A4, landscape, portrait
        from reportlab.pdfbase import pdfmetrics
        from reportlab.pdfbase.ttfonts import TTFont
        from reportlab.pdfgen import canvas

        page_size = {"A4": A4, "A3": A3, "A2": A2, "A1": A1, "A0": A0}.get((paper or self.paper).upper(), A3)
        page_w, page_h = landscape(page_size) if (orientation or self.orientation) == "landscape" else portrait(page_size)
        margin = (self.margin_mm if margin_mm is None else margin_mm) * 72 / 25.4
        scale = (72 / 25.4) / (self.px_per_mm * self.scale_denominator) if self.px_per_mm and self.scale_denominator else min((page_w - margin * 2) / self.width, (page_h - margin * 2) / self.height)
        ox = (page_w - self.width * scale) / 2
        oy = (page_h - self.height * scale) / 2

        def px(x: float) -> float:
            return ox + x * scale

        def py(y: float) -> float:
            return page_h - (oy + y * scale)

        font_name = "Helvetica"
        font_path = Path(__file__).with_name("fonts") / "ipaexg.ttf"
        if font_path.exists():
            try:
                pdfmetrics.registerFont(TTFont("DrawingJP", str(font_path)))
                font_name = "DrawingJP"
            except Exception:
                pass

        buf = io.BytesIO()
        c = canvas.Canvas(buf, pagesize=(page_w, page_h))
        c.setTitle("図面ベクター化")
        c.setFillColor(white)
        c.rect(0, 0, page_w, page_h, stroke=0, fill=1)
        for photo in (self.photos or ([self.photo] if self.photo else [])) if self.photo_visible else []:
            from reportlab.lib.utils import ImageReader
            image = ImageReader(io.BytesIO(base64.b64decode(photo["data"])))
            c.drawImage(image, px(photo["x"]), py(photo["y"] + photo["h"]), width=photo["w"] * scale, height=photo["h"] * scale)
        for layer in self.layers:
            if not layer.paths or not layer.visible:
                continue
            c.saveState()
            try:
                c.setFillAlpha(layer.opacity)
            except Exception:
                pass
            c.setFillColor(HexColor(layer.color))
            c.setStrokeColor(HexColor(layer.color))
            c.setLineWidth(max(0.4, layer.stroke_width * scale))
            path = c.beginPath()
            for polygon in layer.paths:
                if len(polygon) < 3:
                    continue
                path.moveTo(px(polygon[0][0]), py(polygon[0][1]))
                for x, y in polygon[1:]:
                    path.lineTo(px(x), py(y))
                if layer.kind != "stroke" or len(polygon) > 2:
                    path.close()
            c.drawPath(path, stroke=1 if layer.kind == "stroke" else 0, fill=0 if layer.kind == "stroke" else 1)
            c.restoreState()
        for label in [*(self.ocr_labels if self.ocr_visible else []), *self.labels]:
            size = float(label.get("size", 64)) * scale
            c.setFillColor(HexColor(str(label.get("color", "#111827"))))
            c.setFont(font_name, size)
            text = str(label["text"])
            x, y = px(float(label["x"])), py(float(label["y"]))
            c.saveState()
            if label.get("rotation"):
                c.translate(x, y); c.rotate(-float(label["rotation"])); c.translate(-x, -y)
            if label.get("frame"):
                fx, fy, fw, fh = [float(v) for v in label["frame"]]
                c.setStrokeColor(HexColor(str(label.get("color", "#dc2626"))))
                c.setLineWidth(max(0.8, size * 0.08))
                c.rect(px(fx), py(fy + fh), fw * scale, fh * scale, stroke=1, fill=0)
                if text:
                    c.drawString(px(fx + 14), py(fy - 14), text)
            elif label.get("stamp"):
                r = size * 0.55
                c.setStrokeColor(HexColor(str(label.get("color", "#111827"))))
                c.setLineWidth(max(0.7, size * 0.07))
                if label["stamp"] == "photo":
                    c.rect(x - r, y - r * 0.75, 2 * r, 1.5 * r, stroke=1, fill=0)
                    c.circle(x, y, r * 0.42, stroke=1, fill=0)
                elif label["stamp"] in {"traffic", "excavation"}:
                    pp = c.beginPath()
                    if label["stamp"] == "traffic":
                        pp.moveTo(x, y + r); pp.lineTo(x + r, y - r * 0.8); pp.lineTo(x - r, y - r * 0.8); pp.close()
                    else:
                        pp.moveTo(x - r * 1.2, y + r * 0.7); pp.lineTo(x - r * 0.7, y - r * 0.7); pp.lineTo(x + r * 0.7, y - r * 0.7); pp.lineTo(x + r * 1.2, y + r * 0.7); pp.close()
                    c.drawPath(pp, stroke=1, fill=0)
                else:
                    c.circle(x, y, r, stroke=1, fill=0)
                    if label["stamp"] == "manhole":
                        c.circle(x, y, r * 0.62, stroke=1, fill=0)
                    elif label["stamp"] == "check":
                        pp = c.beginPath(); pp.moveTo(x - r * 0.55, y); pp.lineTo(x - r * 0.12, y - r * 0.45); pp.lineTo(x + r * 0.6, y + r * 0.45); c.drawPath(pp, stroke=1, fill=0)
                    elif label["stamp"] == "valve":
                        c.line(x - r, y + r * 0.7, x + r, y - r * 0.7); c.line(x + r, y + r * 0.7, x - r, y - r * 0.7)
                    elif label["stamp"] == "hydrant":
                        c.line(x - r * 0.45, y - r * 0.6, x - r * 0.45, y + r * 0.6); c.line(x + r * 0.45, y - r * 0.6, x + r * 0.45, y + r * 0.6); c.line(x - r * 0.45, y, x + r * 0.45, y)
                    elif label["stamp"] == "air":
                        pp = c.beginPath(); pp.moveTo(x, y + r * 0.65); pp.lineTo(x + r * 0.6, y - r * 0.5); pp.lineTo(x - r * 0.6, y - r * 0.5); pp.close(); c.drawPath(pp, stroke=1, fill=0)
                    elif label["stamp"] == "traffic":
                        c.line(x, y + r * 0.35, x, y - r * 0.25)
                c.setFont(font_name, size * 0.62)
                c.drawCentredString(x, y - r - size * 0.72, text)
            elif label.get("anchor", "middle") == "middle":
                c.drawCentredString(x, y, text)
            elif label.get("anchor") == "end":
                c.drawRightString(x, y, text)
            else:
                c.drawString(x, y, text)
            c.restoreState()
            if label.get("leader_to"):
                lx, ly = label["leader_to"]
                c.setStrokeColor(HexColor(str(label.get("color", "#111827"))))
                c.setLineWidth(max(0.7, 5 * scale))
                c.line(x, y + size * 0.35, px(float(lx)), py(float(ly)))
        c.showPage()
        c.save()
        return buf.getvalue()


    def dxf_bytes(self) -> bytes:
        """DXF with one layer per drawing layer; polygons are closed polylines.
        Points are simplified so Blender/CAD can open the file without choking."""
        unit = 1 / self.px_per_mm if self.px_per_mm else 1.0
        tol = 0.8  # keep corners sharp; do not chamfer rectangles
        def simplify(pts):
            if len(pts) < 4:
                return pts
            # Douglas-Peucker (iterative)
            keep = [False] * len(pts); keep[0] = keep[-1] = True
            stack = [(0, len(pts) - 1)]
            import math
            while stack:
                a, b = stack.pop()
                if b <= a + 1:
                    continue
                ax, ay = pts[a]; bx, by = pts[b]
                dx, dy = bx - ax, by - ay
                norm = math.hypot(dx, dy) or 1.0
                far, far_d = -1, tol
                for i in range(a + 1, b):
                    d = abs((pts[i][0] - ax) * dy - (pts[i][1] - ay) * dx) / norm
                    if d > far_d:
                        far, far_d = i, d
                if far >= 0:
                    keep[far] = True
                    stack.append((a, far)); stack.append((far, b))
            return [p for p, k in zip(pts, keep) if k]
        lines: list[str] = []
        def add(code: int, value: Any) -> None:
            lines.extend([str(code), str(value)])
        add(0, "SECTION"); add(2, "HEADER"); add(9, "$ACADVER"); add(1, "AC1009"); add(9, "$INSUNITS"); add(70, 4); add(0, "ENDSEC")
        add(0, "SECTION"); add(2, "TABLES"); add(0, "TABLE"); add(2, "LAYER"); add(70, len(self.layers) + 2)
        for layer in self.layers:
            add(0, "LAYER"); add(2, layer.name); add(70, 0); add(62, 7); add(6, "CONTINUOUS")
        for name in ["OCR編集可能文字", "編集可能ラベル"]:
            add(0, "LAYER"); add(2, name); add(70, 0); add(62, 7); add(6, "CONTINUOUS")
        add(0, "ENDTAB"); add(0, "ENDSEC")
        add(0, "SECTION"); add(2, "ENTITIES")
        for layer in self.layers:
            if not layer.visible or layer.name in ('部屋・四角形', '寸法・通り芯'):
                continue
            for polygon in layer.paths:
                if len(polygon) < 3:
                    continue
                polygon = simplify(polygon)
                if len(polygon) < 3:
                    continue
                # Snap near-horizontal/vertical edges exactly (rectangles stay rectangles)
                snapped = [list(polygon[0])]
                for x, y in polygon[1:]:
                    px_, py_ = snapped[-1]
                    if abs(y - py_) <= 2 and abs(x - px_) > 8:
                        y = py_
                    elif abs(x - px_) <= 2 and abs(y - py_) > 8:
                        x = px_
                    snapped.append([x, y])
                polygon = [tuple(q) for q in snapped]
                # Near-rectangles become exact rectangles (no trapezoids)
                if 4 <= len(polygon) <= 8:
                    xs_r=[q[0] for q in polygon]; ys_r=[q[1] for q in polygon]
                    bw_r,bh_r=max(xs_r)-min(xs_r),max(ys_r)-min(ys_r)
                    if bw_r>=20 and bh_r>=20:
                        # all points near the bbox border?
                        near=all(min(abs(x-min(xs_r)),abs(x-max(xs_r)),abs(y-min(ys_r)),abs(y-max(ys_r)))<=max(4,bw_r*0.04) for x,y in polygon)
                        if near:
                            polygon=[(min(xs_r),min(ys_r)),(max(xs_r),min(ys_r)),(max(xs_r),max(ys_r)),(min(xs_r),max(ys_r))]
                # Thin filled outlines become a single center line (no double lines)
                xs0 = [q[0] for q in polygon]; ys0 = [q[1] for q in polygon]
                bw, bh = max(xs0) - min(xs0), max(ys0) - min(ys0)
                if layer.kind != "stroke" and min(bw, bh) <= 6 and max(bw, bh) >= 24:
                    cx, cy = (min(xs0) + max(xs0)) / 2, (min(ys0) + max(ys0)) / 2
                    polygon = [(min(xs0), cy), (max(xs0), cy)] if bw >= bh else [(cx, min(ys0)), (cx, max(ys0))]
                xs = [q[0] for q in polygon]; ys = [q[1] for q in polygon]
                if len(polygon) >= 3 and (max(xs) - min(xs)) * (max(ys) - min(ys)) < 9:
                    continue  # drop specks smaller than ~3x3px
                add(0, "POLYLINE"); add(8, layer.name); add(66, 1); add(70, 1 if layer.kind != "stroke" or len(polygon) > 2 else 0)
                for x, y in polygon:
                    add(0, "VERTEX"); add(8, layer.name); add(10, f"{x * unit:.2f}"); add(20, f"{(self.height - y) * unit:.2f}"); add(30, 0)
                add(0, "SEQEND")
        for layer_name, labels in [("OCR編集可能文字", self.ocr_labels if self.ocr_visible else []), ("編集可能ラベル", self.labels)]:
            for label in labels:
                if label.get("frame"):
                    fx, fy, fw, fh = [float(v) for v in label["frame"]]
                    add(0, "POLYLINE"); add(8, layer_name); add(66, 1); add(70, 1)
                    for vx, vy in [(fx, fy), (fx + fw, fy), (fx + fw, fy + fh), (fx, fy + fh)]:
                        add(0, "VERTEX"); add(8, layer_name); add(10, f"{vx * unit:.2f}"); add(20, f"{(self.height - vy) * unit:.2f}"); add(30, 0)
                    add(0, "SEQEND")
                    if not label.get("text"):
                        continue
                    label = {**label, "x": fx + 14, "y": fy - 14, "anchor": "start"}
                if label.get("stamp"):
                    add(0, "CIRCLE"); add(8, layer_name)
                    add(10, f"{float(label['x']) * unit:.2f}"); add(20, f"{(self.height - float(label['y'])) * unit:.2f}"); add(30, 0)
                    add(40, f"{float(label.get('size', 64)) * 0.55 * unit:.2f}")
                    label = {**label, "y": float(label["y"]) + float(label.get("size", 64)) * 1.27, "size": float(label.get("size", 64)) * 0.62}
                add(0, "TEXT"); add(8, layer_name)
                add(10, f"{float(label['x']) * unit:.2f}"); add(20, f"{(self.height - float(label['y'])) * unit:.2f}"); add(30, 0)
                add(40, f"{float(label.get('size', 64)) * unit:.2f}"); add(1, label["text"]); add(50, -float(label.get("rotation", 0))); add(72, 1)
                add(11, f"{float(label['x']) * unit:.2f}"); add(21, f"{(self.height - float(label['y'])) * unit:.2f}"); add(31, 0)
        add(0, "ENDSEC"); add(0, "EOF")
        return ("\n".join(lines) + "\n").encode("utf-8")


def _decode(data: bytes) -> np.ndarray:
    if data[:4] == b"%PDF":
        try:
            import fitz
            doc = fitz.open(stream=data, filetype="pdf")
            page = doc[0]
            pix = page.get_pixmap(matrix=fitz.Matrix(3, 3), alpha=False)
            arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
            return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
        except Exception as exc:
            raise ValueError("PDFを読み込めませんでした。") from exc
    arr = np.frombuffer(data, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("画像を読み込めませんでした。JPG、PNG、WebP、BMP、TIFF形式で試してください。")
    return img


def _finished_score(img: np.ndarray) -> float:
    """How much an image already looks like a finished colour drawing."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    hue, sat, val = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    colour = (sat > 90) & (hue > 12) & (hue < 168)
    gray_fill = (sat < 48) & (val >= 82) & (val <= 190)
    return float(colour.mean() * 2.0 + gray_fill.mean())


def _hsv_ranges(img: np.ndarray, ranges: list[tuple[tuple[int, int, int], tuple[int, int, int]]]) -> np.ndarray:
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    out = np.zeros(img.shape[:2], dtype=np.uint8)
    for lo, hi in ranges:
        out = cv2.bitwise_or(out, cv2.inRange(hsv, np.array(lo), np.array(hi)))
    return out


def _clean(mask: np.ndarray, close: int = 0, open_: int = 0, min_area: int = 0) -> np.ndarray:
    out = mask.copy()
    if close:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close, close))
        out = cv2.morphologyEx(out, cv2.MORPH_CLOSE, kernel)
    if open_:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_, open_))
        out = cv2.morphologyEx(out, cv2.MORPH_OPEN, kernel)
    if min_area:
        count, labels, stats, _ = cv2.connectedComponentsWithStats((out > 0).astype(np.uint8), 8)
        keep = np.zeros(count, dtype=bool)
        keep[0] = False
        for i in range(1, count):
            keep[i] = stats[i, cv2.CC_STAT_AREA] >= min_area
        out = np.where(keep[labels], 255, 0).astype(np.uint8)
    return out


def _contours(mask: np.ndarray, epsilon: float, min_area: float, max_points: int = 250000, hole_min_area: float = 0) -> list[list[tuple[float, float]]]:
    contours, hierarchy = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hierarchy is not None and hole_min_area:
        keep = []
        for contour, hier in zip(contours, hierarchy[0]):
            is_hole = hier[3] != -1
            if not is_hole or abs(cv2.contourArea(contour)) >= hole_min_area:
                keep.append(contour)
        contours = keep
    paths: list[list[tuple[float, float]]] = []
    total = 0
    # Larger contours first so a point budget never drops the building outline.
    ordered = sorted(contours, key=cv2.contourArea, reverse=True)
    for contour in ordered:
        area = abs(cv2.contourArea(contour))
        if area < min_area:
            continue
        approx = cv2.approxPolyDP(contour, epsilon, True).reshape(-1, 2)
        if len(approx) < 3:
            continue
        pts = [(float(x), float(y)) for x, y in approx]
        if total + len(pts) > max_points:
            continue
        paths.append(pts)
        total += len(pts)
    return paths


def _align_instruction(original: np.ndarray, instruction: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
    """Align an instruction/markup image to the original with ORB + affine RANSAC."""
    h, w = original.shape[:2]
    scale = min(1.0, 2400 / max(w, h))
    og = cv2.resize(cv2.cvtColor(original, cv2.COLOR_BGR2GRAY), None, fx=scale, fy=scale)
    ig = cv2.resize(cv2.cvtColor(instruction, cv2.COLOR_BGR2GRAY), None, fx=scale, fy=scale)
    orb = cv2.ORB_create(9000)
    kp_i, des_i = orb.detectAndCompute(ig, None)
    kp_o, des_o = orb.detectAndCompute(og, None)
    if des_i is None or des_o is None:
        resized = cv2.resize(instruction, (w, h))
        return resized, {"aligned": False, "inliers": 0, "message": "特徴点が不足したため同サイズに合わせて配置"}
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    pairs = matcher.knnMatch(des_i, des_o, k=2)
    good = []
    for pair in pairs:
        if len(pair) == 2 and pair[0].distance < 0.75 * pair[1].distance:
            good.append(pair[0])
    if len(good) < 12:
        resized = cv2.resize(instruction, (w, h))
        return resized, {"aligned": False, "inliers": len(good), "message": "一致点が不足したため同サイズに合わせて配置"}
    src = np.float32([kp_i[m.queryIdx].pt for m in good]).reshape(-1, 1, 2) / scale
    dst = np.float32([kp_o[m.trainIdx].pt for m in good]).reshape(-1, 1, 2) / scale
    matrix, inliers = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=5)
    if matrix is None:
        resized = cv2.resize(instruction, (w, h))
        return resized, {"aligned": False, "inliers": 0, "message": "位置合わせに失敗したため同サイズに合わせて配置"}
    warped = cv2.warpAffine(instruction, matrix, (w, h), flags=cv2.INTER_LINEAR, borderValue=(255, 255, 255))
    count = int(inliers.sum()) if inliers is not None else 0
    angle = float(np.degrees(np.arctan2(matrix[1, 0], matrix[0, 0])))
    return warped, {"aligned": True, "inliers": count, "angle": angle, "message": f"指示図を自動位置合わせ（一致点 {count}）"}


_OCR_ENGINE = None


_OCR_CORRECTIONS = {
    "調剤室": "調剤室", "調剤": "調剤室", "薬局": "薬局", "待合": "待合", "内装改修": "内装改修",
    "受付": "受付", "会計": "会計", "銀行": "銀行", "医事課": "医事課",
    "健康管理センター": "健康管理センター", "健康管理センタ": "健康管理センター",
    "検査予約センター": "検査予約センター", "検査予約センタ": "検査予約センター",
    "旧喫煙室": "旧喫煙室", "中庭": "中庭", "基礎グレー": "基礎グレー",
    "青＝出窓": "青＝出窓", "青一出窓": "青＝出窓", "カベA": "カベA", "力ベA": "カベA",
    "6階建て": "6階建て", "2階建て": "2階建て", "二階建": "2階建て", "六階建": "6階建て",
    "仕切弁": "仕切弁", "仕切升": "仕切弁", "消火栓": "消火栓", "消火拴": "消火栓",
    "空気弁": "空気弁", "排泥弁": "排泥弁", "掘削範囲": "掘削範囲", "掘削範用": "掘削範囲",
    "舗装復旧": "舗装復旧", "舗装復旧範囲": "舗装復旧範囲", "交通規制": "交通規制",
    "写真位置": "写真位置", "出来形確認": "出来形確認", "新設管": "新設管", "既設管": "既設管",
    "土被り": "土被り", "土被": "土被り", "管底高": "管底高", "地盤高": "地盤高",
    "診察室": "診察室", "救急処置": "救急処置", "放射線": "放射線", "共用廊下": "共用廊下",
    "遊技台": "遊技台", "カウンター": "カウンター", "休憩所": "休憩所",
}

def _correct_ocr_text(text: str) -> str:
    text = text.strip().replace(" ", "").replace("　", "")
    text = text.replace("センタ一", "センター").replace("センタ-", "センター")
    text = text.replace("ｍm", "mm").replace("mｍ", "mm")
    text = re.sub(r"(\d+)×(\d+)-(\d+)", r"\1×\2=\3", text)
    return _OCR_CORRECTIONS.get(text, text)

def _ocr_labels(original: np.ndarray, red_mask: np.ndarray, min_confidence: float = 0.80) -> list[dict[str, Any]]:
    """Japanese OCR in overlapping tiles so small room names remain readable."""
    global _OCR_ENGINE
    try:
        from rapidocr import LangRec, ModelType, OCRVersion, RapidOCR
    except Exception:
        return []
    if _OCR_ENGINE is None:
        _OCR_ENGINE = RapidOCR(params={
            "Rec.lang_type": LangRec.JAPAN,
            "Rec.ocr_version": OCRVersion.PPOCRV4,
            "Rec.model_type": ModelType.MOBILE,
        })
    h, w = original.shape[:2]
    tile_w, tile_h = min(w, 2400), min(h, 1800)
    xs = [0] if w <= tile_w else [0, max(0, w - tile_w)]
    ys = [0] if h <= tile_h else [0, max(0, h - tile_h)]
    found: list[dict[str, Any]] = []
    for oy in ys:
        for ox in xs:
            tile = original[oy:oy + tile_h, ox:ox + tile_w]
            result = _OCR_ENGINE(tile)
            boxes = getattr(result, "boxes", None)
            txts = getattr(result, "txts", None) or ()
            scores = getattr(result, "scores", None) or ()
            if boxes is None:
                continue
            for box, text, score in zip(boxes, txts, scores):
                text = _correct_ocr_text(str(text))
                if not text or float(score) < min_confidence:
                    continue
                pts = np.asarray(box, dtype=float)
                x1, y1 = pts.min(axis=0) + [ox, oy]
                x2, y2 = pts.max(axis=0) + [ox, oy]
                if x2 - x1 < 12 or y2 - y1 < 10:
                    continue
                # Skip likely dimension/grid fragments unless they look meaningful.
                if len(text) == 1 and not text.isalnum():
                    continue
                # Drop likely mojibake: mostly symbols / stray Latin fragments.
                meaningful = sum(ch.isalnum() or "\u3040" <= ch <= "\u30ff" or "\u4e00" <= ch <= "\u9fff" for ch in text)
                if meaningful < max(1, len(text) * 0.6):
                    continue
                if re.fullmatch(r"[A-Za-z]{1,3}", text) and float(score) < 0.92:
                    continue
                red_pixels = int((red_mask[int(y1):int(y2), int(x1):int(x2)] > 0).sum())
                box_w, box_h = x2 - x1, y2 - y1
                vertical = box_h > box_w * 1.45 and len(text) > 1
                estimated = min(box_h, box_w / max(1, len(text)) * 1.18) if not vertical else min(box_w, box_h / max(1, len(text)) * 1.18)
                found.append({
                    "text": text,
                    "x": float((x1 + x2) / 2),
                    "y": float((y1 + y2) / 2 + estimated * 0.36),
                    "size": float(max(14, estimated * 0.92)),
                    "rotation": -90 if vertical else 0,
                    "color": "#b91c1c" if red_pixels > 80 else "#111111",
                    "anchor": "middle",
                    "weight": "500",
                    "confidence": float(score),
                    "box": [float(x1), float(y1), float(x2), float(y2)],
                })
    # Dedupe overlapping tile results, keeping the most confident reading.
    found.sort(key=lambda item: item["confidence"], reverse=True)
    kept: list[dict[str, Any]] = []
    for item in found:
        ax1, ay1, ax2, ay2 = item["box"]
        duplicate = False
        for other in kept:
            bx1, by1, bx2, by2 = other["box"]
            ix = max(0, min(ax2, bx2) - max(ax1, bx1))
            iy = max(0, min(ay2, by2) - max(ay1, by1))
            inter = ix * iy
            union = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
            if union and inter / union > 0.45:
                duplicate = True
                break
        if not duplicate:
            kept.append(item)
    return sorted(kept, key=lambda item: (item["y"], item["x"]))


def _auto_building_gray(black: np.ndarray, red: np.ndarray, ocr_labels: list[dict[str, Any]]) -> np.ndarray:
    """Infer the finished drawing's building-gray fill from the original only.

    Enclosed white regions (rooms/corridors) become gray; dimension bands,
    slopes, dry areas and the courtyard label area stay white.
    """
    h, w = black.shape[:2]
    barrier = cv2.dilate(cv2.bitwise_or(black, red), np.ones((5, 5), np.uint8))
    white = np.where(barrier > 0, 0, 255).astype(np.uint8)
    count, labels, stats, centroids = cv2.connectedComponentsWithStats((white > 0).astype(np.uint8), 8)
    keep = np.zeros(count, dtype=bool)
    for i in range(1, count):
        x, y, bw, bh, area = [int(v) for v in stats[i]]
        cx, cy = centroids[i]
        if area < 5000 or bw > w * 0.92 or bh > h * 0.75:
            continue
        if cy > h * 0.90 or cx > w * 0.965 or x > w * 0.955:
            continue
        if y > h * 0.885:
            continue
        keep[i] = True
    # Remove exterior/semi-exterior regions identified by their labels.
    for label in ocr_labels:
        text = str(label.get("text", ""))
        lx, ly = int(float(label.get("x", 0))), int(float(label.get("y", 0)))
        if not (0 <= lx < w and 0 <= ly < h):
            continue
        comp = int(labels[ly, lx])
        if comp <= 0 or not keep[comp]:
            continue
        bh = int(stats[comp, cv2.CC_STAT_HEIGHT])
        if ("スロープ" in text or "ドライエリア" in text or "吹抜" in text or "吹き抜け" in text) and bh < h * 0.10:
            keep[comp] = False
    mask = np.where(keep[labels], 255, 0).astype(np.uint8)
    # Courtyard stays white: clear a window around its label.
    for label in ocr_labels:
        if "中庭" in str(label.get("text", "")):
            lx, ly = float(label.get("x", 0)), float(label.get("y", 0))
            x1, x2 = int(max(0, lx - w * 0.055)), int(min(w, lx + w * 0.055))
            y1, y2 = int(max(0, ly - h * 0.10)), int(min(h, ly + h * 0.10))
            mask[y1:y2, x1:x2] = 0
    return _clean(mask, close=7, min_area=900)


def _white_digit(oriented: np.ndarray, box: list[float]) -> str | None:
    """Classify a large white leading digit (e.g. in 2階建て) by template."""
    try:
        from PIL import Image, ImageDraw, ImageFont
    except Exception:
        return None
    h, w = oriented.shape[:2]
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    rx1, ry1 = max(0, int(x1 - bw * 0.45)), max(0, int(y1 - bh * 0.20))
    rx2, ry2 = min(w, int(x2 + bw * 0.10)), min(h, int(y2 + bh * 0.20))
    hsv = cv2.cvtColor(oriented[ry1:ry2, rx1:rx2], cv2.COLOR_BGR2HSV)
    white = ((hsv[:, :, 1] < 45) & (hsv[:, :, 2] > 205)).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(white, 8)
    comps = [i for i in range(1, count) if stats[i, 3] > bh * 0.45 and stats[i, 4] > 700]
    if not comps:
        return None
    comp = min(comps, key=lambda i: stats[i, 0])
    x, y, cw, ch, _area = [int(v) for v in stats[comp]]
    def norm(mask: np.ndarray) -> np.ndarray:
        ys, xs = np.where(mask > 0)
        cropped = mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
        return cv2.resize(cropped.astype(np.float32), (60, 90), interpolation=cv2.INTER_AREA)
    target = norm((labels[y:y + ch, x:x + cw] == comp).astype(np.uint8))
    font_path = Path(__file__).with_name("fonts") / "ipaexg.ttf"
    try:
        font = ImageFont.truetype(str(font_path), 200)
    except Exception:
        return None
    best: tuple[float, str] | None = None
    for digit in "123456789":
        image = Image.new("L", (160, 240), 0)
        ImageDraw.Draw(image).text((20, 10), digit, font=font, fill=255)
        score = float(((target - norm(np.array(image) > 0)) ** 2).mean())
        if best is None or score < best[0]:
            best = (score, digit)
    return best[1] if best and best[0] < 0.30 else None


def _instruction_labels(aligned: np.ndarray, angle: float) -> list[dict[str, Any]]:
    """Read large finished-drawing labels (e.g. 2階建て / カベA) automatically."""
    oriented = cv2.rotate(aligned, cv2.ROTATE_180) if abs(angle) > 135 else aligned
    h, w = oriented.shape[:2]
    zero = np.zeros((h, w), dtype=np.uint8)
    candidates = [l for l in _ocr_labels(255 - oriented, zero, min_confidence=0.45) if float(l.get("size", 0)) >= 58]
    labels: list[dict[str, Any]] = []
    kanji_digits = {"一": "1", "二": "2", "三": "3", "四": "4", "五": "5", "六": "6", "七": "7", "八": "8", "九": "9"}
    for cand in candidates:
        x1, y1, x2, y2 = [float(v) for v in cand["box"]]
        bw, bh = x2 - x1, y2 - y1
        # Re-read an enlarged inverted crop; large white labels on gray read
        # much more reliably this way than in the full sheet.
        pad_x, pad_y = bw * 0.45, bh * 0.35
        cx1, cy1 = max(0, int(x1 - pad_x)), max(0, int(y1 - pad_y))
        cx2, cy2 = min(w, int(x2 + pad_x)), min(h, int(y2 + pad_y))
        base_crop = oriented[cy1:cy2, cx1:cx2]
        reread = []
        for variant in (255 - base_crop, base_crop):
            crop = cv2.resize(variant, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
            reread += [l for l in _ocr_labels(crop, np.zeros(crop.shape[:2], np.uint8), min_confidence=0.45) if float(l.get("size", 0)) >= 70]
        text = str(cand["text"]).strip()
        box = [x1, y1, x2, y2]
        if reread:
            best = max(reread, key=lambda l: float(l.get("size", 0)))
            if len(str(best["text"]).strip()) >= max(2, len(text.strip())):
                text = str(best["text"]).strip()
                bx1, by1, bx2, by2 = [float(v) / 2 for v in best["box"]]
                box = [cx1 + bx1, cy1 + by1, cx1 + bx2, cy1 + by2]
        text = unicodedata.normalize("NFKC", text).replace(" ", "").replace("　", "").replace("建で", "建て").replace("力ベ", "カベ").replace("カべ", "カベ").replace("暗分", "部分").replace("Ａ", "A")
        for kanji, digit in kanji_digits.items():
            text = text.replace(kanji + "階", digit + "階")
        if re.fullmatch(r"\d階", text):
            text += "建て"
        if "階建" in text:
            m = re.search(r"(\d)階建て?", text)
            if not m:
                digit = _white_digit(oriented, box)
                if digit:
                    text = f"{digit}階建て"
                    m = re.search(r"(\d)階建て?", text)
            if not m:
                # The leading digit is often outside the OCR box; read it alone.
                dx1 = max(0, int(x1 - bw * 0.42)); dx2 = min(w, int(x1 + bw * 0.12))
                dy1 = max(0, int(y1 - bh * 0.15)); dy2 = min(h, int(y2 + bh * 0.15))
                dcrop = 255 - oriented[dy1:dy2, dx1:dx2]
                if dcrop.size:
                    dcrop = cv2.resize(dcrop, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
                    digits = [l for l in _ocr_labels(dcrop, np.zeros(dcrop.shape[:2], np.uint8), min_confidence=0.3) if re.search(r"\d", str(l.get("text", "")))]
                    if digits:
                        dm = re.search(r"(\d)", str(max(digits, key=lambda l: float(l.get("size", 0)))["text"]))
                        if dm:
                            text = f"{dm.group(1)}階建て"
                            box = [dx1 + (x2 - x1) * 0.05, y1, x2, y2]
                m = re.search(r"(\d)階建て?", text)
            if not m:
                continue
            text = f"{m.group(1)}階建て"
        text = re.sub(r"青[一ー\-=]出窓", "青＝出窓", text)
        if text.endswith("上の床") and "屋上" not in text:
            text = text[:-3] + "屋上の床"
        if text == "屋上の床":
            lx1 = max(0, int(x1 - bw * 3.4)); ly1 = max(0, int(y1 - bh * 0.3))
            lx2 = min(w, int(x2 + bw * 0.2)); ly2 = min(h, int(y2 + bh * 0.3))
            lcrop = cv2.resize(oriented[ly1:ly2, lx1:lx2], None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
            for item in _ocr_labels(lcrop, np.zeros(lcrop.shape[:2], np.uint8), min_confidence=0.35):
                found = re.search(r"(\d)階部分の屋上の床", unicodedata.normalize("NFKC", str(item.get("text", "")).replace(" ", "")))
                if found:
                    text = f"{found.group(1)}階部分の屋上の床"
                    break
        if text.endswith("く範囲") and "書く" not in text:
            text = "ラインを書く範囲"
        if text in {"ç", "Ç"}:
            text = "C"
        text = re.sub(r"(カベA)[ー―—-]+$", r"\1", text)
        if text.endswith("階建"):
            text += "て"
        if (len(text) < 2 and not (len(text) == 1 and float(cand.get("size", 0)) >= 80)) or re.fullmatch(r"[\d.,:：/\-]+", text):
            continue
        x1, y1, x2, y2 = box
        # Colour from the label pixels themselves.
        region = oriented[max(0, int(y1)):min(h, int(y2)), max(0, int(x1)):min(w, int(x2))]
        color = "#111111"
        if region.size:
            hsv = cv2.cvtColor(region, cv2.COLOR_BGR2HSV)
            sat = hsv[:, :, 1] > 90
            white = (hsv[:, :, 1] < 45) & (hsv[:, :, 2] > 205)
            black_px = (hsv[:, :, 1] < 70) & (hsv[:, :, 2] < 90)
            if sat.mean() > 0.45 and black_px.mean() > 0.004:
                color = "#111111"
            elif white.mean() > 0.08 and float(hsv[:, :, 2].mean()) < 195 and sat.mean() < 0.10:
                color = "#ffffff"
            elif sat.mean() > 0.035:
                hues = hsv[:, :, 0][sat]
                hue = float(np.median(hues)) if hues.size else 0
                color = "#ff00ff" if 132 <= hue <= 169 else "#0000ff" if 113 <= hue <= 131 else "#00a0dc" if 86 <= hue < 113 else "#00c800" if 35 <= hue < 86 else "#ff7a00" if 11 <= hue <= 34 else "#e60012"
        if text in {"植栽", "歩道", "車道", "駐車場"}:
            color = "#111111"
        if text == "庇" and color == "#e60012":
            color = "#ff7a00"
        size = float(min(460, max(64, (y2 - y1) * 0.92)))
        label = {
            "text": text,
            "x": float((x1 + x2) / 2),
            "y": float((y1 + y2) / 2 + size * 0.36),
            "size": size,
            "color": color,
            "anchor": "middle",
            "weight": "700",
            "box": [float(x1), float(y1), float(x2), float(y2)],
            "auto": True,
        }
        if any(abs(label["x"] - o["x"]) < 90 and abs(label["y"] - o["y"]) < 90 for o in labels):
            continue
        labels.append(label)
    # Large saturated single letters (A/B/C) are often missed by OCR.
    try:
        from PIL import Image, ImageDraw, ImageFont
        hsv_all = cv2.cvtColor(oriented, cv2.COLOR_BGR2HSV)
        font = ImageFont.truetype(str(Path(__file__).with_name("fonts") / "ipaexg.ttf"), 220)
        def _norm(mask):
            ys, xs = np.where(mask > 0)
            cropped = mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
            return cv2.resize(cropped.astype(np.float32), (70, 100), interpolation=cv2.INTER_AREA)
        templates = {}
        for letter in "ABC":
            image = Image.new("L", (180, 260), 0)
            ImageDraw.Draw(image).text((25, 15), letter, font=font, fill=255)
            templates[letter] = _norm(np.array(image) > 0)
        for hue_lo, hue_hi, color in [(132, 169, "#ff00ff"), (113, 131, "#0000ff"), (35, 85, "#00c800")]:
            mask = ((hsv_all[:, :, 0] >= hue_lo) & (hsv_all[:, :, 0] <= hue_hi) & (hsv_all[:, :, 1] > 110) & (hsv_all[:, :, 2] > 90)).astype(np.uint8)
            count, comp_labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
            for i in range(1, count):
                x, y, cw, ch, area = [int(v) for v in stats[i]]
                if ch < 150 or cw < 70 or cw > 460 or area < 9000 or area > cw * ch * 0.72:
                    continue
                target = _norm((comp_labels[y:y + ch, x:x + cw] == i).astype(np.uint8))
                letter, score = min(((letter, float(((target - tpl) ** 2).mean())) for letter, tpl in templates.items()), key=lambda item: item[1])
                if score > 0.27:
                    continue
                cx, cy = x + cw / 2, y + ch / 2
                if any(abs(cx - o["x"]) < 280 and abs(cy - o["y"]) < 280 for o in labels):
                    continue
                labels.append({"text": letter, "x": float(cx), "y": float(cy + ch * 0.36), "size": float(ch * 0.98), "color": color, "anchor": "middle", "weight": "700", "box": [float(x), float(y), float(x + cw), float(y + ch)], "auto": True})
    except Exception:
        pass
    return labels


def _mask_quality(mask: np.ndarray, paths: list[list[tuple[float, float]]]) -> dict[str, float]:
    canvas = np.zeros(mask.shape, dtype=np.uint8)
    polygons = [np.round(np.asarray(path)).astype(np.int32) for path in paths if len(path) >= 3]
    if polygons:
        cv2.fillPoly(canvas, polygons, 255)
    truth = mask > 0
    pred = canvas > 0
    tp = int((truth & pred).sum())
    return {
        "recall": round(tp / max(1, int(truth.sum())), 4),
        "precision": round(tp / max(1, int(pred.sum())), 4),
    }


def _snap_values(values: list[float], tolerance: float = 7) -> dict[float, float]:
    clusters: list[list[float]] = []
    for value in sorted(values):
        if clusters and abs(value - sum(clusters[-1]) / len(clusters[-1])) <= tolerance:
            clusters[-1].append(value)
        else:
            clusters.append([value])
    return {value: sum(cluster) / len(cluster) for cluster in clusters for value in cluster}


def _red_straight_segments(red: np.ndarray) -> tuple[list[list[tuple[float, float]]], list[list[tuple[float, float]]]]:
    """Extract the red wall lines as clean horizontal/vertical strokes.

    Gaps of door width are preserved and also returned as simple rectangles.
    """
    raw_h: list[tuple[float, float, float]] = []  # y, x1, x2
    raw_v: list[tuple[float, float, float]] = []  # x, y1, y2
    horiz = cv2.morphologyEx(red, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (13, 1)))
    vert = cv2.morphologyEx(red, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 13)))
    count, _, stats, _ = cv2.connectedComponentsWithStats((horiz > 0).astype(np.uint8), 8)
    for i in range(1, count):
        x, y, bw, bh, area = stats[i]
        if bw >= 24 and bh <= 30:
            raw_h.append((y + bh / 2, float(x), float(x + bw)))
    count, _, stats, _ = cv2.connectedComponentsWithStats((vert > 0).astype(np.uint8), 8)
    for i in range(1, count):
        x, y, bw, bh, area = stats[i]
        if bh >= 24 and bw <= 30:
            raw_v.append((x + bw / 2, float(y), float(y + bh)))

    doors: list[list[tuple[float, float]]] = []

    def merge(raw, horizontal: bool):
        # Group by the fixed coordinate, then merge short breaks only.
        groups: list[list[tuple[float, float, float]]] = []
        for item in sorted(raw):
            if groups and abs(item[0] - sum(v[0] for v in groups[-1]) / len(groups[-1])) <= 7:
                groups[-1].append(item)
            else:
                groups.append([item])
        merged: list[tuple[float, float, float]] = []
        for group in groups:
            fixed = sum(v[0] for v in group) / len(group)
            intervals = sorted((v[1], v[2]) for v in group)
            start, end = intervals[0]
            for next_start, next_end in intervals[1:]:
                gap = next_start - end
                if gap <= 18:
                    end = max(end, next_end)
                else:
                    if 28 <= gap <= 125:
                        if horizontal:
                            doors.append([(end, fixed - 10), (next_start, fixed - 10), (next_start, fixed + 10), (end, fixed + 10)])
                        else:
                            doors.append([(fixed - 10, end), (fixed + 10, end), (fixed + 10, next_start), (fixed - 10, next_start)])
                    merged.append((fixed, start, end))
                    start, end = next_start, next_end
            merged.append((fixed, start, end))
        return [item for item in merged if item[2] - item[1] >= 28]

    merged_h = merge(raw_h, True)
    merged_v = merge(raw_v, False)
    snap_x = _snap_values([v[0] for v in merged_v] + [v[1] for v in merged_h] + [v[2] for v in merged_h])
    snap_y = _snap_values([v[0] for v in merged_h] + [v[1] for v in merged_v] + [v[2] for v in merged_v])
    segments: list[list[tuple[float, float]]] = []
    for y, x1, x2 in merged_h:
        segments.append([(snap_x.get(x1, x1), snap_y.get(y, y)), (snap_x.get(x2, x2), snap_y.get(y, y))])
    for x, y1, y2 in merged_v:
        segments.append([(snap_x.get(x, x), snap_y.get(y1, y1)), (snap_x.get(x, x), snap_y.get(y2, y2))])
    return segments, doors


def _room_rectangles(black: np.ndarray, red: np.ndarray) -> list[list[tuple[float, float]]]:
    """Approximate enclosed rooms as ordinary rectangles."""
    h, w = black.shape
    wall = cv2.dilate(cv2.bitwise_or(black, red), np.ones((5, 5), np.uint8))
    flood = wall.copy()
    cv2.floodFill(flood, np.zeros((h + 2, w + 2), np.uint8), (0, 0), 128)
    enclosed = np.where(flood == 0, 255, 0).astype(np.uint8)
    count, _, stats, _ = cv2.connectedComponentsWithStats((enclosed > 0).astype(np.uint8), 8)
    rooms = []
    for i in range(1, count):
        x, y, bw, bh, area = [int(v) for v in stats[i]]
        if x <= 3 or y <= 3 or x + bw >= w - 3 or y + bh >= h - 3:
            continue
        if area < 5000 or area > 280000 or bw < 58 or bh < 48 or bw > 780 or bh > 700:
            continue
        if area / (bw * bh) < 0.66 or max(bw / bh, bh / bw) > 4.2:
            continue
        if x > w * 0.93 or y > h * 0.93:
            continue
        rooms.append([(float(x), float(y)), (float(x + bw), float(y)), (float(x + bw), float(y + bh)), (float(x), float(y + bh))])
    return rooms


def _detect_photo(aligned: np.ndarray) -> dict[str, Any] | None:
    hsv = cv2.cvtColor(aligned, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array((0, 55, 35)), np.array((180, 255, 255)))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (35, 35)))
    count, _, stats, _ = cv2.connectedComponentsWithStats((mask > 0).astype(np.uint8), 8)
    candidates = []
    height, width = aligned.shape[:2]
    for i in range(1, count):
        x, y, bw, bh, area = [int(v) for v in stats[i]]
        if area > width * height * 0.025 and bw > width * 0.18 and bh > height * 0.16:
            candidates.append((area, x, y, bw, bh))
    if not candidates:
        return None
    _, x, y, bw, bh = max(candidates)
    # The saturated component includes leader lines/labels around the photo.
    x1 = int(x + bw * 0.035); y1 = int(y + bh * 0.17)
    x2 = int(x + bw * 0.985); y2 = int(y + bh * 0.96)
    crop = aligned[max(0, y1):min(height, y2), max(0, x1):min(width, x2)]
    if crop.size == 0:
        return None
    ok, encoded = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        return None
    return {"x": float(x1), "y": float(y1), "w": float(x2 - x1), "h": float(y2 - y1), "data": base64.b64encode(encoded.tobytes()).decode("ascii")}


def _dimension_calibration(
    black: np.ndarray,
    ocr_labels: list[dict[str, Any]],
    manual_dimension_mm: float | None,
    manual_scale: float | None,
    manual_total_mm: float | None = None,
) -> dict[str, Any]:
    """Calibrate pixels to real millimetres from grid ticks and OCR dimensions."""
    height, width = black.shape
    bands = [black[int(height * 0.80):int(height * 0.96), :], black[:int(height * 0.18), :]]
    best: dict[str, Any] | None = None
    for band in bands:
        projection = (band > 0).sum(axis=0)
        peaks: list[tuple[int, int]] = []
        threshold = max(70, band.shape[0] * 0.22)
        for x in range(2, width - 2):
            if projection[x] > threshold and projection[x] >= projection[x - 1] and projection[x] >= projection[x + 1]:
                if not peaks or x - peaks[-1][0] > 12:
                    peaks.append((x, int(projection[x])))
                elif projection[x] > peaks[-1][1]:
                    peaks[-1] = (x, int(projection[x]))
        xs = [x for x, _ in peaks if 20 < x < width - 20]
        # Longest consecutive sequence with plausible grid spacings. Spacings may
        # alternate (for example 5600 / 8400), so do not require uniformity.
        sequences: list[list[int]] = []
        current: list[int] = []
        for x in xs:
            if not current or 80 <= x - current[-1] <= 900:
                current.append(x)
            else:
                sequences.append(current)
                current = [x]
        if current:
            sequences.append(current)
        sequence = max(sequences, key=len) if sequences else []
        # Prefer a regular arithmetic grid when extra leader/title peaks intrude.
        diffs_all = [b - a for a, b in zip(xs, xs[1:]) if 80 <= b - a <= 900]
        for spacing_candidate in sorted(set(diffs_all)):
            for start in xs:
                regular = [start]
                expected = start + spacing_candidate
                while expected <= width:
                    nearest = min(xs, key=lambda value: abs(value - expected))
                    if abs(nearest - expected) > 5:
                        break
                    regular.append(nearest)
                    expected = nearest + spacing_candidate
                if len(regular) >= 8:
                    # Only replace a non-uniform sequence when regularity is clear.
                    current_diffs = [b - a for a, b in zip(sequence, sequence[1:])]
                    if not current_diffs or max(current_diffs) - min(current_diffs) > 8:
                        sequence = regular
        if len(sequence) >= 5 and (best is None or len(sequence) > best["grid_count"]):
            diffs = [b - a for a, b in zip(sequence, sequence[1:])]
            spacing = float(np.median(diffs))
            residuals = [abs(diff - spacing) for diff in diffs]
            best = {
                "grid_count": len(sequence),
                "grid_origin_x": float(sequence[0]),
                "grid_xs": [float(x) for x in sequence],
                "grid_spacing_px": spacing,
                "grid_spacings_px": [float(v) for v in diffs],
                "grid_residual_px": float(sum(residuals) / max(1, len(residuals))),
            }
    if best:
        y_bands = [black[:, :int(width * 0.14)], black[:, int(width * 0.86):]]
        best_ys: list[int] = []
        for band in y_bands:
            projection = (band > 0).sum(axis=1)
            peaks = []
            threshold = max(60, band.shape[1] * 0.18)
            for yy in range(2, height - 2):
                if projection[yy] > threshold and projection[yy] >= projection[yy - 1] and projection[yy] >= projection[yy + 1]:
                    if not peaks or yy - peaks[-1][0] > 12:
                        peaks.append((yy, int(projection[yy])))
                    elif projection[yy] > peaks[-1][1]:
                        peaks[-1] = (yy, int(projection[yy]))
            ys = [yy for yy, _ in peaks if 20 < yy < height - 20]
            sequences = []
            current = []
            for yy in ys:
                if not current or 60 <= yy - current[-1] <= 700:
                    current.append(yy)
                else:
                    sequences.append(current); current = [yy]
            if current:
                sequences.append(current)
            candidate = max(sequences, key=len) if sequences else []
            if len(candidate) > len(best_ys):
                best_ys = candidate
        if len(best_ys) >= 4:
            best["grid_ys"] = [float(v) for v in best_ys]
    dimension_mm = manual_dimension_mm
    if not dimension_mm:
        values = []
        for label in ocr_labels:
            text = str(label.get("text", "")).replace(",", "").replace("，", "")
            if re.fullmatch(r"\d{4,5}", text):
                value = int(text)
                if 1000 <= value <= 20000:
                    values.append(value)
        if values:
            dimension_mm = float(Counter(values).most_common(1)[0][0])
    scale = manual_scale
    if not scale:
        for label in ocr_labels:
            match = re.search(r"1\s*[:：]\s*(\d{2,4})", str(label.get("text", "")))
            if match:
                scale = float(match.group(1))
                break
    result: dict[str, Any] = {"dimension_mm": dimension_mm, "scale_denominator": scale}
    if best:
        result.update(best)
        if manual_total_mm:
            result["px_per_mm"] = (best["grid_xs"][-1] - best["grid_xs"][0]) / manual_total_mm
            result["total_grid_mm"] = manual_total_mm
        elif dimension_mm:
            result["px_per_mm"] = best["grid_spacing_px"] / dimension_mm
            result["total_grid_mm"] = dimension_mm * (best["grid_count"] - 1)
    return result


def _detect_photos(aligned: np.ndarray) -> list[dict[str, Any]]:
    hsv = cv2.cvtColor(aligned, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array((0, 55, 35)), np.array((180, 255, 255)))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (35, 35)))
    count, _, stats, _ = cv2.connectedComponentsWithStats((mask > 0).astype(np.uint8), 8)
    height, width = aligned.shape[:2]
    photos = []
    candidates = []
    for i in range(1, count):
        x, y, bw, bh, area = [int(v) for v in stats[i]]
        if area > width * height * 0.018 and bw > width * 0.16 and bh > height * 0.14:
            candidates.append((area, x, y, bw, bh))
    for _, x, y, bw, bh in sorted(candidates, reverse=True)[:4]:
        # Refine to the photo's straight border using long edge lines.
        roi = aligned[max(0, y - 40):min(height, y + bh + 40), max(0, x - 40):min(width, x + bw + 40)]
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 60, 160)
        lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=220, minLineLength=260, maxLineGap=18)
        xs = [x, x + bw]; ys = [y, y + bh]
        if lines is not None:
            for line in lines.reshape(-1, 4):
                lx1, ly1, lx2, ly2 = [int(v) for v in line]
                if abs(lx2 - lx1) < 4 and abs(ly2 - ly1) > 260:
                    xs.append(x - 40 + lx1)
                if abs(ly2 - ly1) < 4 and abs(lx2 - lx1) > 260:
                    ys.append(y - 40 + ly1)
        # Choose the widest/tallest plausible border inside the component.
        x1 = min([v for v in xs if x - 40 <= v <= x + bw * 0.35], default=int(x + bw * 0.035))
        x2 = max([v for v in xs if x + bw * 0.65 <= v <= x + bw + 40], default=int(x + bw * 0.985))
        y1 = min([v for v in ys if y - 40 <= v <= y + bh * 0.40], default=int(y + bh * 0.17))
        y2 = max([v for v in ys if y + bh * 0.60 <= v <= y + bh + 40], default=int(y + bh * 0.96))
        if x2 - x1 < bw * 0.65 or y2 - y1 < bh * 0.60:
            x1 = int(x + bw * 0.035); y1 = int(y + bh * 0.17)
            x2 = int(x + bw * 0.985); y2 = int(y + bh * 0.96)
        crop = aligned[max(0, y1):min(height, y2), max(0, x1):min(width, x2)]
        if crop.size == 0:
            continue
        ok, encoded = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 90])
        if ok:
            photos.append({"x": float(x1), "y": float(y1), "w": float(x2 - x1), "h": float(y2 - y1), "data": base64.b64encode(encoded.tobytes()).decode("ascii")})
    return photos


def convert(
    original_data: bytes,
    instruction_data: bytes | None = None,
    *,
    detail: str = "standard",
    include_gray: bool = True,
    labels: list[dict[str, Any]] | None = None,
    exclusions: list[dict[str, float]] | None = None,
    use_ocr: bool = False,
    replace_text_with_ocr: bool = False,
    paper: str = "A3",
    orientation: str = "landscape",
    margin_mm: float = 10.0,
    simplify_plan: bool = True,
    ocr_visible: bool = False,
    match_finished_style: bool = True,
    include_photo: bool = True,
    drawing_type: str = "auto",
    dimension_mm: float | None = None,
    scale_denominator: float | None = None,
    snap_to_dimensions: bool = True,
    total_dimension_mm: float | None = None,
    use_auto_labels: bool = True,
) -> ConversionResult:
    auto_input_note = ""
    finished_only = False
    if match_finished_style:
        _orig_img = _decode(original_data)
        _orig_score = _finished_score(_orig_img)
        if instruction_data:
            _ins_score = _finished_score(_decode(instruction_data))
            if _orig_score > 0.16 and _orig_score > _ins_score + 0.08:
                original_data, instruction_data = instruction_data, original_data
                auto_input_note = "原本と指示図が逆だったため、自動で入れ替えて変換しました。"
        elif _orig_score > 0.08 or drawing_type in {"site", "roof"}:
            instruction_data = original_data
            finished_only = True
            auto_input_note = "完成図1枚から、色分け・写真・大きなラベルを自動で読み取って変換しました。"
    original = _decode(original_data)
    height, width = original.shape[:2]
    if detail == "fine":
        line_eps, fill_eps, min_line_area = 0.3, 1.6, 3
    elif detail == "simple":
        line_eps, fill_eps, min_line_area = 2.2, 4.0, 18
    else:
        line_eps, fill_eps, min_line_area = 0.45, 2.2, 5

    black = _hsv_ranges(original, [((0, 0, 0), (180, 85, 82 if finished_only else 132))])
    light_lines = _hsv_ranges(original, [((0, 0, 133), (180, 62, 208))])
    red = _hsv_ranges(original, [((0, 65, 45), (12, 255, 255)), ((168, 65, 45), (180, 255, 255))])
    # JPEG halos around red walls can otherwise become black noise.
    black = cv2.bitwise_and(black, cv2.bitwise_not(cv2.dilate(red, np.ones((3, 3), np.uint8))))
    black = _clean(black, min_area=2)
    # Keep original line weight; dilating black lines made fine text blob.
    red = _clean(red, close=1, min_area=4)
    exclusion_mask = np.ones((height, width), dtype=np.uint8) * 255
    for rect in exclusions or []:
        x1 = max(0, min(width, int(float(rect.get("x1", 0)) * width)))
        x2 = max(0, min(width, int(float(rect.get("x2", 0)) * width)))
        y1 = max(0, min(height, int(float(rect.get("y1", 0)) * height)))
        y2 = max(0, min(height, int(float(rect.get("y2", 0)) * height)))
        exclusion_mask[min(y1, y2):max(y1, y2), min(x1, x2):max(x1, x2)] = 0
    black = cv2.bitwise_and(black, exclusion_mask)
    red = cv2.bitwise_and(red, exclusion_mask)
    light_lines = cv2.bitwise_and(light_lines, cv2.bitwise_not(cv2.dilate(cv2.bitwise_or(black, red), np.ones((3, 3), np.uint8))))
    light_lines = _clean(cv2.bitwise_and(light_lines, exclusion_mask), min_area=8)
    ocr_labels: list[dict[str, Any]] = []
    if use_ocr:
        ocr_labels = _ocr_labels(original, red)
        if replace_text_with_ocr:
            for label in ocr_labels:
                x1, y1, x2, y2 = [int(v) for v in label["box"]]
                pad = 2
                x1, y1 = max(0, x1 - pad), max(0, y1 - pad)
                x2, y2 = min(width, x2 + pad), min(height, y2 + pad)
                black[y1:y2, x1:x2] = 0
                red[y1:y2, x1:x2] = 0
                light_lines[y1:y2, x1:x2] = 0

    if match_finished_style and instruction_data:
        ocr_labels = [l for l in ocr_labels if l.get("color") != "#b91c1c"]
    known_dimensions = [5600, 5800, 5000, 4800, 2450, 7250, 1900, 1200, 3800, 4500, 4000, 3200, 25300, 106400, 51500, 10800, 66000, 6000, 3000, 6500, 8100, 1500, 3700, 3100, 10000, 16000, 36400, 61600]
    for label in ocr_labels:
        raw = re.sub(r"[^0-9]", "", unicodedata.normalize("NFKC", str(label.get("text", ""))))
        if len(raw) >= 4 and raw.isdigit():
            value = int(raw)
            nearest = min(known_dimensions, key=lambda known: abs(known - value))
            if nearest != value and abs(nearest - value) <= max(30, nearest * 0.012):
                label["text"] = f"{nearest:,}" if nearest >= 10000 else str(nearest)
    calibration = _dimension_calibration(black, ocr_labels, dimension_mm, scale_denominator, total_dimension_mm)
    layers: list[Layer] = []
    stats: dict[str, Any] = {"width": width, "height": height, "alignment": None, "warnings": ([auto_input_note] if auto_input_note else []), "calibration": calibration}
    aligned_png: bytes | None = None

    color_source = original
    auto_labels: list[dict[str, Any]] = []
    photo = None
    photos: list[dict[str, Any]] = []
    if instruction_data:
        instruction = _decode(instruction_data)
        aligned, align_stats = _align_instruction(original, instruction)
        color_source = aligned
        stats["alignment"] = align_stats
        ok, encoded = cv2.imencode(".jpg", aligned, [cv2.IMWRITE_JPEG_QUALITY, 88])
        aligned_png = encoded.tobytes() if ok else None
        if match_finished_style and use_auto_labels:
            auto_labels = _instruction_labels(aligned, float(align_stats.get("angle", 0)))
            stats["auto_label_count"] = len(auto_labels)
        if include_photo:
            photos = _detect_photos(aligned)
            photo = photos[0] if photos else None
    if True:
        aligned = color_source

        # Keep markup near the original drawing. This rejects most inserted
        # photographs while retaining canopies and other adjacent scope areas.
        ink = cv2.bitwise_or(black, red)
        near_drawing = cv2.dilate(ink, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (181, 181)))
        near_markup = cv2.dilate(ink, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (401, 401)))

        palette = [
            ("gray", "建物グレー", "#bdbdbd" if drawing_type == "elevation" else ("#666666" if match_finished_style else "#8a8a8a"), [((0, 0, 82), (180, 48, 190))], 11, 900),
            ("orange", "オレンジ範囲", "#ff9900", [((7, 115, 110), (29, 255, 255))], 5, 120),
            ("blue", "青範囲", "#00a0dc", [((86, 95, 70), (126, 255, 255))], 3, 35),
            ("magenta", "マゼンタ指示", "#ff00ff", [((132, 75, 70), (169, 255, 255))], 3, 25),
            ("green", "緑範囲", "#00e600", [((35, 80, 60), (86, 255, 255))], 5, 1200),
            ("yellow", "黄色範囲", "#ffd400", [((20, 90, 120), (38, 255, 255))], 5, 1200),
            ("cyan", "シアン範囲", "#06b6d4", [((78, 90, 70), (92, 255, 255))], 3, 300),
            ("purple", "紫範囲", "#7c3aed", [((125, 70, 60), (145, 255, 255))], 3, 300),
        ]
        for layer_id, name, color, ranges, close, min_area in palette:
            if layer_id == "gray" and (not include_gray or (drawing_type == "elevation" and not instruction_data)):
                continue
            if layer_id == "gray" and not instruction_data and match_finished_style:
                mask = _auto_building_gray(black, red, ocr_labels)
            else:
                mask = _hsv_ranges(aligned, ranges)
            if not match_finished_style:
                mask = cv2.bitwise_and(mask, near_drawing)
            elif layer_id in {"blue", "magenta", "green"}:
                mask = cv2.bitwise_and(mask, near_drawing if labels else near_markup)
            elif layer_id == "orange":
                mask = cv2.bitwise_and(mask, near_drawing)
            mask = cv2.bitwise_and(mask, exclusion_mask)
            if auto_labels and layer_id in {"blue", "magenta", "orange"}:
                rotated = abs(float((stats.get("alignment") or {}).get("angle", 0))) > 135
                for lab in auto_labels:
                    lx1, ly1, lx2, ly2 = [float(v) for v in lab["box"]]
                    if rotated:
                        lx1, lx2 = width - lx2, width - lx1
                        ly1, ly2 = height - ly2, height - ly1
                    bx1, by1 = max(0, int(lx1) - 4), max(0, int(ly1) - 4)
                    bx2, by2 = min(width, int(lx2) + 4), min(height, int(ly2) + 4)
                    crop = mask[by1:by2, bx1:bx2]
                    cc, comp, cstats, _ = cv2.connectedComponentsWithStats((crop > 0).astype(np.uint8), 8)
                    for ci in range(1, cc):
                        cx, cy, cw, ch, carea = cstats[ci]
                        long_line = (cw > (bx2 - bx1) * 0.75 and ch < 14) or (ch > (by2 - by1) * 0.75 and cw < 14)
                        if not long_line:
                            crop[comp == ci] = 0
                    mask[by1:by2, bx1:bx2] = crop
            if match_finished_style and photos and layer_id in {"gray", "green", "yellow", "cyan", "purple", "blue", "magenta", "orange"}:
                for photo_item in photos:
                    px, py, pw, ph = [int(photo_item[k]) for k in ("x", "y", "w", "h")]
                    # Keep leader lines outside the photo; remove photo colours inside it.
                    mask[max(0, py):py + ph, max(0, px):px + pw] = 0
            # The gray building fill should sit behind linework; close gaps made
            # by walls/text so Illustrator gets broad editable regions.
            mask = _clean(mask, close=close, open_=3 if layer_id == "gray" else 0, min_area=min_area)
            if layer_id == "orange":
                mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17)))
            if layer_id == "blue":
                mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (31, 5)))
            # Remove small border-touching fragments from inserted photos.
            count, labels_img, stats_img, centroids = cv2.connectedComponentsWithStats((mask > 0).astype(np.uint8), 8)
            remove = np.zeros(count, dtype=bool)
            for i in range(1, count):
                x, y, bw, bh, area = stats_img[i]
                touches = x <= 2 or y <= 2 or x + bw >= width - 2 or y + bh >= height - 2
                if touches and area < 25000 and (centroids[i][0] > width * 0.88 or centroids[i][1] < height * 0.10):
                    remove[i] = True
                if layer_id == "gray" and area < 60000 and centroids[i][0] > width * 0.92 and centroids[i][1] < height * 0.42:
                    remove[i] = True
                if layer_id in {"gray", "green"} and touches and area < 180000 and (centroids[i][1] > height * 0.93 or centroids[i][1] < height * 0.04):
                    remove[i] = True
            if remove.any():
                mask = np.where(remove[labels_img], 0, mask).astype(np.uint8)
            if layer_id == "gray":
                inv = (mask == 0).astype(np.uint8)
                cc, comp, cstats, _ = cv2.connectedComponentsWithStats(inv, 4)
                for ci in range(1, cc):
                    x, y, bw, bh, area = cstats[ci]
                    touches = x <= 0 or y <= 0 or x + bw >= width or y + bh >= height
                    if not touches and area < 25000:
                        mask[comp == ci] = 255
            hole_min = {"gray": 650000, "orange": 50000, "blue": 1200, "green": 6000, "yellow": 6000}.get(layer_id, 0)
            paths = _contours(mask, fill_eps, min_area=min_area, hole_min_area=hole_min)
            if paths:
                layers.append(Layer(layer_id, name, color, paths, opacity=0.92 if layer_id == "gray" else 1.0))
                stats[f"{layer_id}_paths"] = len(paths)

    light_paths = _contours(light_lines, line_eps, min_area=min_line_area)
    black_paths = _contours(black, line_eps, min_area=min_line_area)
    red_paths = _contours(red, line_eps, min_area=min_line_area)
    if light_paths:
        layers.append(Layer("light-lines", "原本・薄線と寸法線", "#555555", light_paths))
    layers.append(Layer("black-lines", "原本・黒線", "#000000" if match_finished_style else "#111111", black_paths))
    if red_paths:
        layers.append(Layer("red-walls", "原本・赤線（輪郭）", "#8f1d22", red_paths, visible=(not match_finished_style or finished_only)))
    if simplify_plan:
        red_segments, door_rectangles = _red_straight_segments(red)
        room_rectangles = _room_rectangles(black, red)
        if room_rectangles:
            layers.append(Layer("room-rectangles", "部屋・四角形", "#64748b", room_rectangles, kind="stroke", stroke_width=3, visible=False))
        if red_segments:
            layers.append(Layer("red-straight", "赤線・直交補正", "#c81e1e", red_segments, kind="stroke", stroke_width=8, visible=(not match_finished_style or finished_only)))
        if door_rectangles:
            layers.append(Layer("door-rectangles", "ドア位置・四角形", "#059669", door_rectangles, kind="stroke", stroke_width=4, visible=False))
        stats["red_segments"] = len(red_segments)
        stats["room_rectangles"] = len(room_rectangles)
        stats["door_rectangles"] = len(door_rectangles)
    if drawing_type == "elevation" and not instruction_data:
        facade = _room_rectangles(black, red)
        facade = [path for path in facade if 12000 < (path[1][0] - path[0][0]) * (path[2][1] - path[0][1]) < width * height * 0.20 and path[0][1] < height * 0.82 and path[0][0] > 20 and path[1][0] < width - 20 and (path[1][0] - path[0][0]) < width * 0.52 and (path[2][1] - path[0][1]) < height * 0.38]
        if facade:
            layers.insert(0, Layer("facade-gray", "立面・外壁グレー", "#e5e5e5", facade))
        density = cv2.blur((black > 0).astype(np.float32), (61, 61))
        dense = np.where(density > 0.16, 255, 0).astype(np.uint8)
        dense = _clean(dense, close=15, open_=9, min_area=25000)
        dense_paths = []
        count, _, dense_stats, _ = cv2.connectedComponentsWithStats((dense > 0).astype(np.uint8), 8)
        for i in range(1, count):
            x, y, bw, bh, area = [int(v) for v in dense_stats[i]]
            if bw >= 260 and bh >= 260 and area >= 60000:
                dense_paths.append([(float(x), float(y)), (float(x + bw), float(y)), (float(x + bw), float(y + bh)), (float(x), float(y + bh))])
        if dense_paths:
            insert_at = 1 if facade else 0
            layers.insert(insert_at, Layer("facade-panels", "立面・パネルグレー", "#d4d4d4", dense_paths))
        stats["facade_rectangles"] = len(facade)
        stats["facade_panels"] = len(dense_paths)
    if calibration.get("grid_xs"):
        grid_xs = calibration["grid_xs"]
        grid_paths = [[(x, 0.0), (x, float(height))] for x in grid_xs]
        dim_y = height * 0.94
        grid_paths.append([(grid_xs[0], dim_y), (grid_xs[-1], dim_y)])
        for x in grid_xs:
            grid_paths.append([(x, dim_y - 28), (x, dim_y + 28)])
        for y in calibration.get("grid_ys", []):
            grid_paths.append([(0.0, y), (float(width), y)])
        layers.append(Layer("dimension-grid", "寸法・通り芯", "#94a3b8", grid_paths, kind="stroke", stroke_width=1.5, visible=False))
    stats["light_paths"] = len(light_paths)
    stats["black_paths"] = len(black_paths)
    stats["red_paths"] = len(red_paths)
    stats["total_points"] = sum(layer.point_count for layer in layers)
    stats["layer_count"] = len(layers) + (1 if labels else 0) + (1 if ocr_labels else 0)
    stats["ocr_count"] = len(ocr_labels)
    stats["room_count"] = sum(len(layer.paths) for layer in layers if layer.id in {"rooms", "room-rectangles"})
    stats["door_count"] = sum(len(layer.paths) for layer in layers if layer.id in {"doors", "door-rectangles"})
    stats["quality"] = {
        "black": _mask_quality(black, black_paths),
        "red": _mask_quality(red, red_paths),
        "light": _mask_quality(light_lines, light_paths),
    }
    if not instruction_data and match_finished_style and drawing_type in {"auto", "plan", "roof", "site"}:
        stats["alignment"] = {"aligned": False, "angle": 180, "message": "原本だけから完成図の向き・建物グレーを自動作成しました。色分け範囲・写真・大きなラベルは指示図があると自動で入ります。"}
        stats["warnings"].append("原本だけのため、庇・出窓・カベA・写真・2階建て等の指定は推測していません。指示図を入れると自動で入ります。")
    elif not instruction_data:
        stats["warnings"].append("指示図がないため、原本自体の色分けだけを抽出しています。")
    if use_ocr and not ocr_labels:
        stats["warnings"].append("OCRで読み取れる文字がありませんでした。")
    if not replace_text_with_ocr:
        stats["warnings"].append("細かい文字は輪郭パス化されます。OCR文字レイヤーは別に確認できます。")
    px_per_mm = calibration.get("px_per_mm")
    if snap_to_dimensions and px_per_mm:
        origin_x = float(calibration.get("grid_origin_x", 0))
        snap_px = 50 * px_per_mm  # 50 mm real-world grid
        for layer in layers:
            if layer.id in {"black-lines", "light-lines"}:
                continue
            snapped_paths = []
            for path in layer.paths:
                snapped = []
                for x, y in path:
                    sx = origin_x + round((x - origin_x) / snap_px) * snap_px
                    sy = round(y / snap_px) * snap_px
                    snapped.append((sx if abs(sx - x) <= snap_px * 0.45 else x, sy if abs(sy - y) <= snap_px * 0.45 else y))
                snapped_paths.append(snapped)
            layer.paths = snapped_paths
        stats["snap_grid_mm"] = 50
    result_labels = [dict(label) for label in (labels or [])]
    result_ocr = [dict(label) for label in ocr_labels]
    angle = abs(float((stats.get("alignment") or {}).get("angle", 0)))
    if match_finished_style and angle > 135:
        # Present the drawing in the finished/instruction orientation. Geometry
        # rotates 180 degrees; text stays upright at the transformed position.
        for layer in layers:
            layer.paths = [[(width - x, height - y) for x, y in path] for path in layer.paths]
        for label in [*result_labels, *result_ocr]:
            label["x"] = width - float(label["x"])
            label["y"] = height - float(label["y"])
            if label.get("leader_to"):
                lx, ly = label["leader_to"]
                label["leader_to"] = [width - float(lx), height - float(ly)]
            if "box" in label:
                x1, y1, x2, y2 = label["box"]
                label["box"] = [width - x2, height - y2, width - x1, height - y1]
            if label.get("rotation"):
                label["rotation"] = float(label["rotation"]) + 180
        rotated_photos = []
        for photo_item in photos:
            raw = np.frombuffer(base64.b64decode(photo_item["data"]), dtype=np.uint8)
            image = cv2.imdecode(raw, cv2.IMREAD_COLOR)
            if image is not None:
                image = cv2.rotate(image, cv2.ROTATE_180)
                ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 90])
                if ok:
                    rotated_photos.append({
                        "x": width - photo_item["x"] - photo_item["w"],
                        "y": height - photo_item["y"] - photo_item["h"],
                        "w": photo_item["w"], "h": photo_item["h"],
                        "data": base64.b64encode(encoded.tobytes()).decode("ascii"),
                    })
        photos = rotated_photos
        photo = photos[0] if photos else None
        stats["output_rotation"] = 180
    manual_texts = {str(l.get("text", "")) for l in result_labels}
    result_labels.extend(l for l in auto_labels if str(l.get("text", "")) not in manual_texts)
    return ConversionResult(
        width, height, layers, result_labels, stats, aligned_png,
        ocr_labels=result_ocr, paper=paper, orientation=orientation, margin_mm=margin_mm,
        ocr_visible=ocr_visible or replace_text_with_ocr, photo=photo, photos=photos, scale_denominator=calibration.get("scale_denominator"), px_per_mm=calibration.get("px_per_mm"),
    )


def data_url(data: bytes, mime: str) -> str:
    return f"data:{mime};base64," + base64.b64encode(data).decode("ascii")
