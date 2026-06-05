from pathlib import Path
from pdf_oxide import PdfDocument
from markitdown import MarkItDown
# 使用 marker-pdf
from marker.converters.pdf import PdfConverter
from marker.models import create_model_dict
from marker.output import text_from_rendered

current_dir = Path(__file__).resolve().parent

converter = PdfConverter(
    artifact_dict=create_model_dict(),
)
rendered = converter("future_info.pdf")
text, _, images = text_from_rendered(rendered)

# 传统解析方案 - 全军覆没

# doc = PdfDocument("future_info.pdf")
#
# text = doc.extract_text(0)
# chars = doc.extract_chars(0)
# markdown = doc.to_markdown(0, detect_headings=True)
# print("markdown", markdown)


# md = MarkItDown()
# result = md.convert("future_info.pdf")
# print(result.text_content)
