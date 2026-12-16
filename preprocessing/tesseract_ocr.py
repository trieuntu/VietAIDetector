"""Vietnamese Tesseract OCR for single-column printed pages."""
import os
import re
import subprocess
from pathlib import Path

from preprocessing.scan_quality import ScanReviewRequired, check_page


def join_lines(pages: list[str]) -> str:
    """Restore paragraphs before the normalizer filters short lines."""
    return "\n".join(" ".join(p.splitlines()) for page in pages
                     for p in re.split(r"\n\s*\n", page.strip()))


def page_image(page):
    """Use the original raster for simple full-page images, otherwise render the page."""
    import fitz
    images = page.get_images()
    if len(images) == 1 and not page.rotation and not page.first_annot and not page.first_widget:
        xref, mask, w, h, *_ = images[0]
        # Only a single, unmasked, unrotated image draw. Never extract a hidden
        # image from underneath vector overlays or redactions.
        stream = page.read_contents()
        if not mask and re.fullmatch(rb"\s*q\s+[\d.]+\s+[-+]?0\s+[-+]?0\s+[\d.]+\s+[-.\d]+\s+[-.\d]+\s+cm\s+/\w+\s+Do\s+Q\s*", stream):
            info = page.get_image_info()
            if len(info) == 1 and all(abs(x-y) < 1 for x,y in zip(info[0]["bbox"],page.rect)):
                dpi = round(72*h/page.rect.height)
                if 70 <= dpi <= 600 and abs(72*w/page.rect.width - dpi) <= 1:
                    return page.parent.extract_image(xref)["image"], dpi
    return page.get_pixmap(dpi=300, colorspace=fitz.csGRAY, alpha=False).tobytes("png"), 300


class TesseractOCR:
    def __init__(self, tessdata_dir=None):
        self.tessdata_dir = tessdata_dir or os.environ.get("VIETAIDETECTOR_TESSDATA")
        local = Path(__file__).resolve().parents[1] / ".local" / "tessdata"
        if not self.tessdata_dir and (local / "vie.traineddata").is_file():
            self.tessdata_dir = local

    def transcribe(self, image: bytes, dpi: int) -> str:
        cmd = ["tesseract", "stdin", "stdout"]
        if self.tessdata_dir:
            cmd.extend(["--tessdata-dir", str(self.tessdata_dir)])
        cmd.extend(["--dpi", str(dpi), "-l", "vie", "--psm", "6", "--oem", "1"])
        result = subprocess.run(cmd, input=image, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                check=True, timeout=120, env=dict(os.environ, OMP_THREAD_LIMIT="1"))
        return result.stdout.decode("utf-8").strip()

    def extract_from_pdf(self, pdf_bytes: bytes) -> str:
        import fitz
        pages = []
        with fitz.open(stream=pdf_bytes, filetype="pdf") as pdf:
            for number, page in enumerate(pdf, 1):
                try:
                    text = self.transcribe(*page_image(page))
                except (OSError, subprocess.SubprocessError) as exc:
                    raise ScanReviewRequired(
                        f"OCR failed on page {number}. Check Tesseract and the Vietnamese "
                        "vie.traineddata file, or provide a verified transcription."
                    ) from exc
                check_page(text, number)
                pages.append(text)
        return join_lines(pages)
