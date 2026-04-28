from fpdf import FPDF
import os
from config import logger_process
import matplotlib.pyplot as plt
import datetime as dt


class ReportGenerator:
    def __init__(self, output_dir="reports"):
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)
        logger_process.debug(f"ReportGenerator initialized with output directory: {self.output_dir}")

    def generate_report(self, subject_id, metrics_summary, evolution_data):
        pdf = CustomPDF()
        pdf.add_page()
        pdf.set_font("Arial", size=12)

       # 1. Cabeçalho Principal
        pdf.set_font("Arial", 'B', 20)
        pdf.cell(0, 15, f"Relatório de Sessão: {subject_id}", ln=True, align='L')
        pdf.set_font("Arial", size=10)
        pdf.cell(0, 5, f"Data: {dt.datetime.now().strftime('%Y-%m-%d %H:%M')}", ln=True)
        pdf.ln(10)

        # 2. Tabela de Resumo
        pdf.add_section_title(pdf, "Resumo da Sessão Atual")
        pdf.add_summary_table(pdf, metrics_summary)

        # 3. Gráfico de Evolução
        pdf.add_section_title(pdf, "Análise de Evolução Histórica")
        
        if 'hrv' in evolution_data:
            img_path = pdf.generate_plot(self.output_dir,evolution_data['dates'], evolution_data['hrv'], "HRV")
            pdf.image(img_path, x=15, w=180) # Ajusta largura para caber na página
            pdf.ln(5)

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