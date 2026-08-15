"""
Core of the layout-aware OCR pipeline: layout detection runs BEFORE OCR,
not after, so a multi-column newspaper page never gets OCR'd as one wide
raster scan. Each detected layout region is cropped out of the page image
individually and OCR'd on its own -- the recognition model's input for any
one call is pixels from exactly one region, so it is structurally
impossible for text from two different columns to interleave, regardless
of how uneven the columns' lengths are.

    page image
      -> LayoutPredictor            regions: {bbox, position, label}
      -> keep text-bearing labels, sorted by `position` (= reading order)
      -> for each region, in order:
             crop image to bbox
             RecognitionPredictor + DetectionPredictor  # OCR the crop ONLY
      -> join per-region text, one record per page

Uses surya-ocr==0.17.1 specifically (pinned in ../requirements-ocr.txt) --
this is the last release with local torch/transformers inference; 0.20.0+
("Surya 2") requires a separately hosted vLLM/llama.cpp server instead.
"""

from PIL import Image

TEXT_LABELS = {
    "Text",
    "Section-header",
    "List-item",
    "Caption",
    "Table-of-contents",
    "Text-inline-math",
    "Footnote",
}


def word_count(text: str) -> int:
    return len(text.split())


class LayoutAwareOCR:
    """Loads the layout + detection + recognition models once; call
    ocr_page() per page. Model loading is the expensive part, so this is
    meant to be instantiated once and reused across many pages."""

    def __init__(self, text_labels: set[str] = TEXT_LABELS):
        from surya.foundation import FoundationPredictor
        from surya.layout import LayoutPredictor
        from surya.detection import DetectionPredictor
        from surya.recognition import RecognitionPredictor
        from surya.settings import settings

        self.text_labels = text_labels

        layout_foundation = FoundationPredictor(checkpoint=settings.LAYOUT_MODEL_CHECKPOINT)
        self.layout_predictor = LayoutPredictor(layout_foundation)

        recognition_foundation = FoundationPredictor()
        self.recognition_predictor = RecognitionPredictor(recognition_foundation)
        self.detection_predictor = DetectionPredictor()

    def get_ordered_regions(self, image: Image.Image) -> list[dict]:
        """Layout detection only: text-bearing regions, sorted by reading
        order. Exposed separately so the ordering can be inspected/tested
        without paying for OCR."""
        layout_predictions = self.layout_predictor([image])
        page_layout = layout_predictions[0]

        regions = [
            box for box in page_layout.bboxes
            if box.label in self.text_labels
        ]
        regions.sort(key=lambda b: b.position)
        return regions

    def ocr_region(self, image: Image.Image, region) -> str:
        """Crop the page image to one region's bbox and OCR ONLY that
        crop -- this is the step that makes column-mixing structurally
        impossible, not just unlikely."""
        x1, y1, x2, y2 = region.bbox
        crop = image.crop((x1, y1, x2, y2))

        predictions = self.recognition_predictor(
            [crop], det_predictor=self.detection_predictor, sort_lines=True,
        )
        text_lines = predictions[0].text_lines
        return "\n".join(line.text for line in text_lines).strip()

    def ocr_page(self, image: Image.Image, source: str, url: str = "") -> dict:
        """Full pipeline for one page image. Returns a record matching the
        {source, url, text, words} schema already used for
        dataset/collected/WebScrape/*.jsonl."""
        regions = self.get_ordered_regions(image)

        parts = []
        for region in regions:
            text = self.ocr_region(image, region)
            if text:
                parts.append(text)

        full_text = "\n\n".join(parts)
        return {
            "source": source,
            "url": url,
            "text": full_text,
            "words": word_count(full_text),
        }
