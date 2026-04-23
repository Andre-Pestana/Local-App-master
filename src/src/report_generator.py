from fpdf import FPDF
import os
from config import logger_process

class ReportGenerator:
    def __init__(self, output_dir="reports"):
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)
        logger_process.debug(f"ReportGenerator initialized with output directory: {self.output_dir}")

    def generate_report(self):
        pdf = FPDF()
        pdf.add_page()
        pdf.set_font("Arial", size=12)

        # Title
        pdf.cell(200, 10, txt=f"Subject Report", ln=True, align='C')

        pdf.set_font("helvetica", style="B", size=16)
        pdf.cell(40, 10, "Hello World!")

        # Save the PDF
        report_path = os.path.join(self.output_dir, "report.pdf")
        pdf.output(report_path)
        return report_path