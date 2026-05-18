from fpdf import FPDF
import os
from config import logger_process
import matplotlib.pyplot as plt
import datetime as dt
import pandas as pd


class ReportGenerator:
    def __init__(self, output_dir="reports"):
        self.output_dir = output_dir
        self.temp_dir = os.path.join(output_dir, "temp_plots")
        os.makedirs(self.output_dir, exist_ok=True)
        os.makedirs(self.temp_dir, exist_ok=True)
        logger_process.debug(f"ReportGenerator initialized with output directory: {self.output_dir}")
        logger_process.debug(f"Temporary plots will be saved in: {self.temp_dir}")

    def generate_report(self, report_data):
        pdf = CustomPDF()
        pdf.add_page()
        pdf.set_font("Arial", size=12)

       # Section 1: Informações do Sujeito e Sessão
        subject_info = report_data["subject_info"].iloc[0]
        name=subject_info["name"] if "name" in subject_info else "Anónimo"
        subject_id=subject_info["subject_id"] if "subject_id" in subject_info else "Não Atribuído"
        session_info = report_data["session_info"]
        date=session_info["date"].iloc[-1] if "session_date" in session_info else "--/--/----"
        days=pd.to_datetime(date).strftime('%d/%m/%Y') if date != "--/--/----" else date
        hours=pd.to_datetime(date).strftime('%H:%M') if date != "--/--/----" else date

        pdf.set_font("Arial", 'B', 20)
        pdf.cell(0, 15, f"Relatório de Sessão: {name}   (ID: {subject_id})", ln=True, align='L')
        pdf.set_font("Arial", size=10)
        pdf.cell(0, 5, f"Data: {days} às {hours}", ln=True)
        pdf.ln(10)

        # Section 2: Estado da Sessão Mais Recente
        pdf.add_section_title(pdf, "Estado da Sessao Mais Recente")
        data_df = report_data["raw_values"]
        latest_sid = data_df["session_id"].max()
        latest_metrics = data_df[data_df["session_id"] == latest_sid]

        all_metrics = report_data["biomarker_values"]
        biomarker_list=list(all_metrics.keys())
        


        summary_data = {}
        for _, row in latest_metrics.iterrows():
            # Find the name for this ID
            b_id = row["biomarker_id"]
            b_name=biomarker_list[b_id-1] if b_id <= len(biomarker_list) else f"ID Desconecido {b_id}"
            summary_data[f"Metric ID {b_id}"] = row["mean_value"]

        pdf.add_summary_table(pdf, summary_data)
        

        # Guardar
        report_path = os.path.join(self.output_dir, f"Relatorio_{subject_id}.pdf")
        pdf.output(report_path)
        return report_path
    
class CustomPDF(FPDF):
    def header(self):
        self.set_font('Arial', 'B', 10)
        self.cell(0, 10, 'Plataforma de Biomarcadores - ISR', 0, 1, 'R')
        self.ln(5)

    def footer(self):
        self.set_y(-15)
        self.set_font('Arial', 'I', 8)
        self.cell(0, 10, f'Página {self.page_no()}', 0, 0, 'C')

    def add_section_title(self, pdf, title):
        pdf.set_font("Arial", 'B', 14)
        pdf.set_fill_color(230, 230, 230) # Cinza claro
        pdf.cell(0, 10, f"  {title}", ln=True, fill=True)
        pdf.ln(5)

    def add_summary_table(self, pdf, data_dict):
        pdf.set_font("Arial", 'B', 10)
        pdf.cell(95, 7, "Métrica", 1)
        pdf.cell(95, 7, "Valor Médio", 1, 1)
        
        pdf.set_font("Arial", '', 10)
        for metric, value in data_dict.items():
            pdf.cell(95, 7, str(metric), 1)
            pdf.cell(95, 7, str(value), 1, 1)
        pdf.ln(10)

    def generate_plot(self, output_dir, dates, values, metric_name):
        plt.figure(figsize=(6, 3))
        plt.plot(dates, values, marker='o', color='#1f77b4')
        plt.title(f"Evolução de {metric_name}")
        plt.grid(True, linestyle='--', alpha=0.6)
        
        img_path = os.path.join(output_dir, f"temp_{metric_name}.png")
        plt.savefig(img_path, bbox_inches='tight', dpi=150)
        plt.close()
        return img_path