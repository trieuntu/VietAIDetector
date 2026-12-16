"""VietAIDetector — Document Reader"""

from io import BytesIO
from typing import Optional

from preprocessing.scan_quality import MixedPDFReviewRequired


class UnsupportedFormatError(Exception):
    """Raised when the input file format cannot be processed."""
    pass


def _image_union_ratio(page) -> float:
    """Return the exact fraction of page area covered by the union of raster images."""
    # Image and text boxes use the unrotated page coordinate system.
    rect = page.rect * page.derotation_matrix
    page_area = rect.width * rect.height
    if page_area <= 0:
        return 0.0

    boxes: list[tuple[float, float, float, float]] = []
    for info in page.get_image_info():
        bx0, by0, bx1, by1 = info.get("bbox", (0.0, 0.0, 0.0, 0.0))
        x0, y0 = max(rect.x0, bx0), max(rect.y0, by0)
        x1, y1 = min(rect.x1, bx1), min(rect.y1, by1)
        if x1 > x0 and y1 > y0:
            boxes.append((x0, y0, x1, y1))

    if not boxes:
        return 0.0

    xs = sorted({x for b in boxes for x in (b[0], b[2])})
    union_area = 0.0
    for x_left, x_right in zip(xs, xs[1:]):
        ys = sorted((b[1], b[3]) for b in boxes if b[0] <= x_left and b[2] >= x_right)
        cur_y0 = cur_y1 = None
        covered_y = 0.0
        for y0, y1 in ys:
            if cur_y0 is None:
                cur_y0, cur_y1 = y0, y1
            elif y0 <= cur_y1:
                cur_y1 = max(cur_y1, y1)
            else:
                covered_y += cur_y1 - cur_y0
                cur_y0, cur_y1 = y0, y1
        if cur_y0 is not None:
            covered_y += cur_y1 - cur_y0
        union_area += (x_right - x_left) * covered_y

    return union_area / page_area


class DocumentReader:
    """Extracts raw text from various document formats."""

    @staticmethod
    def detect_format(filename: str) -> str:
        """Classify the document format based on file extension."""
        lower = filename.lower()
        if lower.endswith(".docx"):
            return "docx"
        if lower.endswith(".pdf"):
            return "pdf"
        return "plain"

    @staticmethod
    def extract_from_docx(content: bytes) -> str:
        """Extract text from a DOCX file."""
        from docx import Document

        doc = Document(BytesIO(content))
        paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
        return "\n".join(paragraphs)

    @staticmethod
    def extract_from_pdf(content: bytes) -> tuple[str, str]:
        """Extract text from a native PDF file and detect scanned or mixed PDFs."""
        import fitz  # PyMuPDF

        all_text_parts: list[str] = []
        native_text_pages: list[int] = []
        scan_like_pages: list[int] = []

        with fitz.open(stream=content, filetype="pdf") as pdf:
            for page_num, page in enumerate(pdf, start=1):
                bounds = page.rect * page.derotation_matrix
                header_threshold = bounds.y0 + bounds.height * 0.10
                footer_threshold = bounds.y0 + bounds.height * 0.90

                page_parts: list[str] = []
                blocks = page.get_text("blocks")
                for block in blocks:
                    # block format: (x0, y0, x1, y1, text, block_no, block_type)
                    if len(block) < 5:
                        continue
                    if len(block) >= 7 and block[6] != 0:
                        continue
                    y0, y1, text = block[1], block[3], block[4]
                    if not isinstance(text, str) or not text.strip():
                        continue
                    # Skip header and footer regions
                    if y1 < header_threshold or y0 > footer_threshold:
                        continue
                    page_parts.append(text.strip())

                page_body = "\n".join(page_parts)
                alpha_words = [
                    word for word in page_body.split() if any(ch.isalpha() for ch in word)
                ]
                img_ratio = _image_union_ratio(page)

                # Two-tier heuristic for image-dominated pages lacking sufficient body text:
                # 1) >=50% raster union coverage with zero alphabetic body words (catches scans,
                #    multi-strip scans, and scans with stamped digital page numbers);
                # 2) >=85% full-bleed raster coverage with <15 alphabetic body words (catches
                #    full-page scans bearing a short digital stamp or watermark while avoiding
                #    false positives on native figure/diagram pages with captions).
                is_scan_like = (
                    (img_ratio >= 0.50 and len(alpha_words) == 0)
                    or (img_ratio >= 0.85 and len(alpha_words) < 15)
                )

                if is_scan_like:
                    scan_like_pages.append(page_num)
                elif page_body.strip():
                    native_text_pages.append(page_num)
                    all_text_parts.append(page_body)

        if not native_text_pages:
            # No native text pages found — route the full PDF to OCR
            return "", "pdf_scanned"

        if scan_like_pages:
            pages_str = ", ".join(str(p) for p in scan_like_pages)
            raise MixedPDFReviewRequired(
                f"Mixed native and scanned/image-only content detected on page(s) {pages_str}. "
                "Verify document completeness or provide a single-format digital or verified text file."
            )

        return "\n".join(all_text_parts), "pdf_native"

    def read(
        self, filename: str, content: bytes | str, ocr_engine=None
    ) -> tuple[str, str]:
        """Read a document and return its raw text content."""
        if isinstance(content, str):
            return content, "plain"

        fmt = self.detect_format(filename)

        if fmt == "docx":
            return self.extract_from_docx(content), "docx"
        elif fmt == "pdf":
            text, pdf_type = self.extract_from_pdf(content)
            if pdf_type == "pdf_scanned":
                if ocr_engine is None:
                    raise UnsupportedFormatError(
                        "This PDF is a scanned (image-based) PDF. "
                        "OCR engine is not available."
                    )
                ocr_text = ocr_engine.extract_from_pdf(content)
                return ocr_text, "pdf_scanned"
            return text, pdf_type
        else:
            return content.decode("utf-8", errors="replace"), "plain"
