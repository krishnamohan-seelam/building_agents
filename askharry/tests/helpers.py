"""Test helpers. The PDFs they generate hold no copyrighted text."""

import pymupdf

BOOK_ONE = "Harry Potter and the Test Stone"
BOOK_TWO = "Harry Potter and the Second Fixture"


def make_pdf(path, pages, toc=None):
    doc = pymupdf.open()
    for text in pages:
        page = doc.new_page()
        if text:
            page.insert_text((72, 72), text)
    if toc:
        doc.set_toc(toc)
    doc.save(path)
    doc.close()
    return path
