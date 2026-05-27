"""
Filename: report_generator.py
Authors: André Pestana

Copyright (C) 2026 André Pestana

This software is the property of André Pestana. Use, distribution, and modification of this code are exclusively permitted 
to individuals affiliated with the Institute of Systems and Robotics. All other use, distribution, or modification is 
prohibited without written permission from the author.

Unauthorized use, distribution, or modification of this software is a violation of applicable laws.
"""

from fpdf import FPDF
import os
from config import logger_process
import matplotlib.pyplot as plt
import datetime as dt
import pandas as pd
import numpy as np
import numbers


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
        date=session_info["date"].iloc[-1] if "date" in session_info else "--/--/----"
        logger_process.debug(f"Generating report for subject: {name} (ID: {subject_id}) with session date: {date}")
        days=pd.to_datetime(date).strftime('%d/%m/%Y') if date != "--/--/----" else date
        hours=pd.to_datetime(date).strftime('%H:%M') if date != "--/--/----" else date
        session_id=session_info["session_id"].iloc[-1]-session_info["session_id"].iloc[0] if "session_id" in session_info else "Não Atribuído"

        pdf.set_font("Arial", 'B', 20)
        pdf.cell(0, 15, f"Relatório de Sessão: {name}   (ID: {subject_id})", ln=True, align='L')
        pdf.set_font("Arial", size=10)
        pdf.cell(0, 5, f"Data: {days} às {hours}", ln=True)
        pdf.ln(10)

        # Section 2: Estado da Sessão Mais Recente
        pdf.add_section_title(pdf, "Estado da Sessão Mais Recente")
        data_df = report_data["raw_values"]
        latest_sid = data_df["session_id"].max()

        def is_numeric_string(val):
            try:
                float(val)
                return True
            except (ValueError, TypeError):
                return False

        latest_metrics = data_df[data_df["session_id"] == latest_sid]
        historical_metrics = data_df[data_df["session_id"] < latest_sid]

        nomes=report_data["biomarker_names"]
        
        summary_data = []
        for _, row in latest_metrics.iterrows():
            # Find the name for this ID
            b_id = row["biomarker_id"]
            b_name=nomes[nomes["biomarker_id"] == b_id]["biomarker_name"].iloc[0] if not nomes[nomes["biomarker_id"] == b_id].empty else f"ID Desconhecido {b_id}"
            if row["mean_value"] == "NA" or not is_numeric_string(row["mean_value"]):
                logger_process.warning(f"Mean value for biomarker '{b_name}' (ID: {b_id}) is invalid. Skipping this biomarker in the report.")
                continue
            current_mean=float(row["mean_value"])
            hist_subset = historical_metrics[historical_metrics["biomarker_id"] == b_id]

            status = "Estável"
            alert_level = 0
            if not hist_subset.empty and len(hist_subset) >= 2:
                hist_values = hist_subset["mean_value"].astype(float).to_numpy()
                #logger_process.debug(f"Historical values for biomarker '{b_name}' (ID: {b_id}): {hist_values}")
                hist_mean = float(np.mean(hist_values))
                #logger_process.debug(f"Historical mean for biomarker '{b_name}' (ID: {b_id}): {hist_mean}")
                hist_std = float(np.std(hist_values))
                #logger_process.debug(f"Historical values calculated for biomarker '{b_name}' (ID: {b_id}): mean={hist_mean}, std={hist_std}")

                try:
                    if hist_std > 0:
                        z_score = abs(float(current_mean) - hist_mean) / hist_std
                        if z_score >= 2.0:
                            status = "Desvio Crítico"
                            alert_level = 2
                        elif z_score >= 1.5:
                            status = "Alerta Ligeiro"
                            alert_level = 1
                except Exception as e:
                    logger_process.error(f"Error calculating Z-score for biomarker '{b_name}' (ID: {b_id}): {e}")

            elif hist_subset.empty:
                logger_process.info(f"No historical data for biomarker '{b_name}' (ID: {b_id}). Marking as 'Primeira Linha de Base'.")
                status = "Primeira Linha de Base"

            summary_data.append({
            "metric": b_name,
            "value": round(current_mean, 2),
            "status": status,
            "alert_level": alert_level
        })
        pdf.add_summary_table(pdf, summary_data)
        # Guardar
        report_path = os.path.join(self.output_dir, f"Relatorio_{name}_session_{session_id}.pdf")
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
        for item in data_dict:
            pdf.cell(95, 7, str(item["metric"]), 1)
            pdf.cell(95, 7, str(item["value"]), 1, 1)
            pdf.set_fill_color(255, 200, 200) if item["alert_level"] == 2 else pdf.set_fill_color(255, 255, 200) if item["alert_level"] == 1 else pdf.set_fill_color(200, 255, 200)
            pdf.cell(190, 7, f"Status: {item['status']}", 1, 1, fill=True)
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