"""PDF and PPTX whole-page PNG rendering with isolated LibreOffice profile & temp PDF caching."""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import pymupdf as fitz
from PIL import Image


class PageRenderer:
    """Renders PDF pages directly via PyMuPDF, and PPTX via single-pass LibreOffice -> temp PDF -> PyMuPDF."""

    def __init__(self, libreoffice_bin: str = "auto", convert_timeout_sec: float = 300.0) -> None:
        self.libreoffice_bin = self._resolve_soffice(libreoffice_bin)
        self.convert_timeout_sec = convert_timeout_sec

    @staticmethod
    def _resolve_soffice(configured: str) -> str:
        env_bin = os.getenv("LIBREOFFICE_BIN", "").strip()
        raw = (configured or "").strip()
        if env_bin and (not raw or raw.lower() == "auto"):
            raw = env_bin

        if raw and raw.lower() != "auto":
            if Path(raw).is_file():
                return raw
            found_explicit = shutil.which(raw)
            if found_explicit:
                return found_explicit

        found = shutil.which("soffice") or shutil.which("libreoffice")
        if found:
            return found

        candidates = (
            (
                r"C:\Program Files\LibreOffice\program\soffice.exe",
                r"C:\Program Files (x86)\LibreOffice\program\soffice.exe",
            )
            if os.name == "nt"
            else (
                "/usr/bin/soffice",
                "/usr/bin/libreoffice",
                "/usr/local/bin/soffice",
                "/Applications/LibreOffice.app/Contents/MacOS/soffice",
            )
        )
        for candidate in candidates:
            if Path(candidate).is_file():
                return candidate
        return "soffice" if not raw or raw.lower() == "auto" else raw

    def convert_pptx_to_temp_pdf(self, pptx_path: Path, temp_dir: Path) -> Path:
        """Convert an entire PPTX to a cached temporary PDF using an isolated LibreOffice profile."""
        profile_dir = temp_dir / f"lo_profile_{os.getpid()}"
        profile_dir.mkdir(parents=True, exist_ok=True)
        # Convert to file:/// URI for LibreOffice -env:UserInstallation
        profile_uri = profile_dir.resolve().as_uri()

        cmd = [
            self.libreoffice_bin,
            "--headless",
            "--norestore",
            "--nolockcheck",
            f"-env:UserInstallation={profile_uri}",
            "--convert-to",
            "pdf",
            "--outdir",
            str(temp_dir),
            str(pptx_path),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=self.convert_timeout_sec)
        if res.returncode != 0:
            raise RuntimeError(f"LibreOffice PPTX->PDF failed ({res.returncode}): {res.stderr or res.stdout}")

        out_pdf = temp_dir / f"{pptx_path.stem}.pdf"
        if not out_pdf.exists():
            pdfs = list(temp_dir.glob("*.pdf"))
            if not pdfs:
                raise RuntimeError(f"LibreOffice produced no PDF for {pptx_path.name}")
            out_pdf = pdfs[0]
        return out_pdf

    def render_pdf_pages(
        self,
        pdf_path: Path,
        page_numbers: list[int],
        out_dir: Path,
        hd_dpi: int = 160,
        thumb_max_side: int = 640,
    ) -> dict[int, tuple[Path, Path]]:
        """Render requested 1-based page numbers to (hd_png, thumb_png)."""
        out_dir.mkdir(parents=True, exist_ok=True)
        rendered: dict[int, tuple[Path, Path]] = {}
        doc = fitz.open(str(pdf_path))
        try:
            scale = hd_dpi / 72.0
            mat = fitz.Matrix(scale, scale)
            for pno in sorted(set(page_numbers)):
                if pno < 1 or pno > len(doc):
                    continue
                page = doc[pno - 1]
                pix = page.get_pixmap(matrix=mat, alpha=False)
                hd_path = out_dir / f"p{pno:04d}.png"
                pix.save(str(hd_path))

                # Build compact thumbnail for low-cost VLM Triage
                thumb_path = out_dir / f"p{pno:04d}_thumb.jpg"
                with Image.open(hd_path) as im:
                    im.thumbnail((thumb_max_side, thumb_max_side))
                    im.convert("RGB").save(thumb_path, format="JPEG", quality=75)

                rendered[pno] = (hd_path, thumb_path)
        finally:
            doc.close()
        return rendered

    def convert_office_to_pdf(self, src_path: Path, dest_pdf: Path) -> Path:
        """Convert PPTX/DOCX to a cached PDF atomically using an isolated LibreOffice profile."""
        dest_pdf.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="mesrag_lo_") as td:
            temp_pdf = self.convert_pptx_to_temp_pdf(src_path, Path(td))
            tmp_target = dest_pdf.with_suffix(".pdf.tmp")
            shutil.copy2(temp_pdf, tmp_target)
            tmp_target.replace(dest_pdf)
        return dest_pdf

    def render_document_pages(
        self,
        file_path: Path,
        page_numbers: list[int],
        out_dir: Path,
        hd_dpi: int = 160,
        cached_pdf: Path | None = None,
    ) -> dict[int, tuple[Path, Path]]:
        if not page_numbers:
            return {}
        ext = file_path.suffix.lower()
        if ext == ".pdf":
            return self.render_pdf_pages(file_path, page_numbers, out_dir, hd_dpi=hd_dpi)
        if ext in (".pptx", ".docx"):
            if cached_pdf and cached_pdf.is_file() and cached_pdf.stat().st_size > 0:
                return self.render_pdf_pages(cached_pdf, page_numbers, out_dir, hd_dpi=hd_dpi)
            with tempfile.TemporaryDirectory(prefix="mesrag_lo_") as td:
                temp_pdf = self.convert_pptx_to_temp_pdf(file_path, Path(td))
                return self.render_pdf_pages(temp_pdf, page_numbers, out_dir, hd_dpi=hd_dpi)
        return {}
