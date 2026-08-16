from pypdf import PdfReader


class PDFLoader:
    """
    A class to load and extract text from PDF files.
    """

    def __init__(self, file_path):
        self.file_path = file_path

    def extract_text(self):
        """
        Reads the PDF and returns all extracted text.
        """

        reader = PdfReader(self.file_path)

        full_text = ""

        for page in reader.pages:

            page_text = page.extract_text()

            if page_text:
                full_text += page_text + "\n"

        return full_text