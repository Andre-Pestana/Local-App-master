from fpdf import FPDF
import os

class ReportGenerator:
    def __init__(self, output_dir="reports"):
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)

    def generate_report(self, subject_id, features_data):
        pdf = FPDF()
        pdf.add_page()
        pdf.set_font("Arial", size=12)

        # Title
        pdf.cell(200, 10, txt=f"Subject {subject_id} Report", ln=True, align='C')

        # Add features data
        for feature_name, feature_value in features_data.items():
            pdf.cell(200, 10, txt=f"{feature_name}: {feature_value}", ln=True)

        # Save the PDF
        report_path = os.path.join(self.output_dir, f"subject_{subject_id}_report.pdf")
        pdf.output(report_path)
        return report_path