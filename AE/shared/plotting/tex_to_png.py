#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import re
import struct
import subprocess
import tempfile
from pathlib import Path


PDF_DATE = re.compile(rb"/(CreationDate|ModDate) \([^)]*\)")
PDF_ID = re.compile(rb"/ID\s*\[\s*<[^>]*>\s*<[^>]*>\s*\]")
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def normalize_pdf(data: bytes) -> bytes:
    data = PDF_DATE.sub(br"/\1 ()", data)
    return PDF_ID.sub(b"/ID []", data)


def normalize_png(data: bytes) -> bytes:
    if not data.startswith(PNG_SIGNATURE):
        return data
    result = bytearray(PNG_SIGNATURE)
    offset = len(PNG_SIGNATURE)
    while offset + 12 <= len(data):
        length = struct.unpack(">I", data[offset : offset + 4])[0]
        end = offset + 12 + length
        if end > len(data):
            return data
        chunk_type = data[offset + 4 : offset + 8]
        if chunk_type != b"tIME":
            result.extend(data[offset:end])
        offset = end
    return bytes(result) if offset == len(data) else data


def digest(path: Path, kind: str) -> str:
    data = path.read_bytes()
    normalized = normalize_pdf(data) if kind == "pdf" else normalize_png(data)
    return hashlib.sha256(normalized).hexdigest()


def replace_if_changed(source: Path, destination: Path, kind: str) -> bool:
    destination.parent.mkdir(parents=True, exist_ok=True)
    source_digest = digest(source, kind)
    if destination.exists() and digest(destination, kind) == source_digest:
        print(f"[skip] {destination} unchanged ({source_digest})")
        return False
    source.replace(destination)
    print(f"[write] {destination} ({source_digest})")
    return True


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Compile a standalone LaTeX asset to stable PDF and PNG outputs.\n"
            "\n"
            "The PDF is compiled with pdfLaTeX and rasterized with MuPDF.  Existing\n"
            "outputs are replaced only when their content digest changes: PDF date metadata\n"
            "and PNG tIME chunks are ignored before computing SHA-256.\n"
        )
    )
    parser.add_argument("tex", type=Path, help="standalone .tex file")
    parser.add_argument("--pdf", type=Path, help="destination PDF")
    parser.add_argument("--png", type=Path, help="destination PNG")
    parser.add_argument(
        "--dpi",
        type=int,
        default=458,
        help="PNG rasterization DPI (maximizes content in the legacy canvas)",
    )
    parser.add_argument("--crop", action="store_true", help="crop PDF to its visible content before rasterizing")
    parser.add_argument("--trim-png", action="store_true", help="trim raster margins before centering on the canvas")
    parser.add_argument("--png-density", type=float, default=56.69, help="canvas density in pixels per centimeter")
    parser.add_argument(
        "--png-size",
        metavar="WIDTHxHEIGHT",
        help="optional final PNG canvas size in pixels",
    )
    parser.add_argument(
        "--png-padding",
        metavar="LEFTxTOPxRIGHTxBOTTOM",
        default="0x0x0x0",
        help="white padding applied inside --png-size (default: 0x0x0x0)",
    )
    args = parser.parse_args()

    project_root = Path.cwd()
    tex_path = args.tex.resolve()
    if tex_path.suffix != ".tex":
        raise ValueError(f"expected a .tex source, got {tex_path}")

    pdf_destination = args.pdf or Path("exp-figs") / f"{tex_path.stem}.pdf"
    png_destination = args.png or Path("exp-figs") / f"{tex_path.stem}.png"
    if not pdf_destination.is_absolute():
        pdf_destination = project_root / pdf_destination
    if not png_destination.is_absolute():
        png_destination = project_root / png_destination

    with tempfile.TemporaryDirectory(prefix="tex-to-png-") as build_dir:
        build = Path(build_dir)
        command = [
            "pdflatex",
            "-interaction=nonstopmode",
            "-file-line-error",
            "-halt-on-error",
            f"-output-directory={build}",
            str(tex_path),
        ]
        subprocess.run(command, cwd=project_root, check=True)
        generated_pdf = build / f"{tex_path.stem}.pdf"
        if args.crop:
            cropped_pdf = build / f"{tex_path.stem}-cropped.pdf"
            subprocess.run(
                ["pdfcrop", "--margins", "0.5 0.5 0.5 0.5", str(generated_pdf), str(cropped_pdf)],
                check=True,
                stdout=subprocess.DEVNULL,
            )
            generated_pdf = cropped_pdf
        generated_png_prefix = build / tex_path.stem
        subprocess.run(
            [
                "mutool",
                "draw",
                "-q",
                "-F",
                "png",
                "-r",
                str(args.dpi),
                "-A",
                "8",
                "-l",
                "3",
                "-o",
                f"{generated_png_prefix}.png",
                str(generated_pdf),
                "1",
            ],
            check=True,
        )
        generated_png = generated_png_prefix.with_suffix(".png")

        if args.png_size:
            match = re.fullmatch(r"(\d+)x(\d+)", args.png_size)
            if not match or int(match.group(1)) <= 0 or int(match.group(2)) <= 0:
                raise ValueError("--png-size must be a positive WIDTHxHEIGHT value")
            padding_match = re.fullmatch(r"(\d+)x(\d+)x(\d+)x(\d+)", args.png_padding)
            if not padding_match:
                raise ValueError("--png-padding must be LEFTxTOPxRIGHTxBOTTOM")
            width, height = (int(match.group(1)), int(match.group(2)))
            left, top, right, bottom = (int(value) for value in padding_match.groups())
            inner_width = width - left - right
            inner_height = height - top - bottom
            if inner_width <= 0 or inner_height <= 0:
                raise ValueError("--png-padding must leave a positive image area")
            trim = ["-trim", "+repage"] if args.trim_png else []
            source_size = subprocess.check_output(
                ["convert", str(generated_png), *trim, "-format", "%w %h", "info:"], text=True
            ).strip().split()
            source_width, source_height = map(int, source_size)
            if source_width > inner_width or source_height > inner_height:
                raise ValueError(
                    f"source PNG {source_width}x{source_height} exceeds "
                    f"available canvas {inner_width}x{inner_height}; increase DPI/canvas"
                )
            resized_png = build / f"{tex_path.stem}-resized.png"
            subprocess.run(
                [
                    "convert",
                    str(generated_png),
                    *trim,
                    "-bordercolor",
                    "white",
                    "-gravity", "center",
                    "-extent", f"{inner_width}x{inner_height}",
                    "-gravity", "northwest",
                    "-border", f"{left}x{top}",
                    "-gravity", "northwest", "-extent", f"{width}x{height}",
                    "-units",
                    "PixelsPerCentimeter",
                    "-density",
                    str(args.png_density),
                    "-define", "png:exclude-chunk=tIME,tEXt",
                    str(resized_png),
                ],
                check=True,
            )
            generated_png = resized_png

        pdf_digest = digest(generated_pdf, "pdf")
        png_digest = digest(generated_png, "png")
        print(f"pdf sha256 (metadata-normalized): {pdf_digest}")
        print(f"png sha256 (tIME-normalized):      {png_digest}")
        replace_if_changed(generated_pdf, pdf_destination, "pdf")
        replace_if_changed(generated_png, png_destination, "png")


if __name__ == "__main__":
    main()
