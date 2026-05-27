"""
Filename: dataprep_report.py
Authors: André Pestana

Copyright (C) 2026 André Pestana

This software is the property of André Pestana. Use, distribution, and modification of this code are exclusively permitted 
to individuals affiliated with the Institute of Systems and Robotics. All other use, distribution, or modification is 
prohibited without written permission from the author.

Unauthorized use, distribution, or modification of this software is a violation of applicable laws.
"""

import os
import sqlite3
import pandas as pd

class DataPrep:
    def __init__(self):

        self.full_df = {}
        self.subject_df = pd.DataFrame()
        self.biomarkers_df = pd.DataFrame()

        # directory of this script
        script_dir = os.path.dirname(os.path.abspath(__file__))
        # full path to the database
        relative_path = "src/static/biomarkers.db"
        self.full_path = os.path.abspath(os.path.join(script_dir, relative_path))
        
        print("Looking for database at:", self.full_path)

        if not os.path.exists(self.full_path):
            print("Error: File NOT found at this location.")
            return # Stop here if file is missing

        print("Success: File found!")
        
        self.full_df = self.extract_full_db(self.full_path)
        # Pre-load the main lists so other functions don't crash
        self.get_subject_list()
        self.get_biomarker_list()

        # ## Debugging and verification steps
        # print(f"Tables found: {list(self.full_df.keys())}")
        # #print(f"Biomarker keys: {list(self.full_df['biomarker_values'].columns)}")
        # #print("Biomarker Values:" , self.full_df.get("biomarker_values", "No 'biomarker_values' table found"))
        # subjects=self.get_subject_list()
        # print("Subjects:", subjects)
        # target=subjects["subject_id"].iloc[-3]  # Get the last subject_id
        # print("Target subject_id:", target)
        # biomarker_values=self.get_biomarker_values(target)
        # print("Subject's Sessions:", self.subject_sessions)
        # print("Biomarker values for target subject:", biomarker_values)
        # print("Dictionary keys:", biomarker_values.keys())
        # org_evolution=self.organize_evolution_data(target)
        # print("Organized Evolution Data:", org_evolution)
        # print("Organized Evolution Keys:", org_evolution.keys())
        # final_test=self.create_report_dict(target)
        # print("Final test:", final_test)

    def extract_full_db(self, path):
        print(f"Extracting data from database at: {path}")
        conn = sqlite3.connect(path)
        
        # Get names of all tables
        cursor = conn.cursor()
        cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
        tables = [row[0] for row in cursor.fetchall()]

        full_data = {}
        for table_name in tables:
            # Use Pandas to read the table directly
            full_data[table_name] = pd.read_sql_query(f"SELECT * FROM {table_name}", conn)

        conn.close()
        return full_data
    
    def get_biomarker_list(self):
        if "biomarkers" in self.full_df:
            self.biomarkers_df = self.full_df["biomarkers"][["biomarker_id", "biomarker_name"]].copy()
            return self.biomarkers_df
        else:
            print("Error: 'biomarkers' table not found in the database.")
            return pd.DataFrame()
        
    def get_subject_list(self):
        if "subjects" in self.full_df:
            self.subject_df = self.full_df["subjects"][["subject_id", "name"]].copy()
            return self.subject_df
        else:
            print("Error: 'subjects' table not found in the database.")
            return pd.DataFrame()
    
    def get_subject_id(self, name):
        matches = self.subject_df[self.subject_df["name"] == name]
        if not matches.empty:
            # .item() is safer than .values[0] for single values
            return matches["subject_id"].iloc[0]
        else:
            print("Error: Subject ID not found for name:", name)
            return None
        
    def get_subject_session_ids(self, subject_id):
        if "sessions" in self.full_df:
            sessions_df = self.full_df["sessions"]
            self.subject_sessions = sessions_df[sessions_df["subject_id"] == subject_id].copy()
            return self.subject_sessions
        else:
            print("Error: 'sessions' table not found in the database.")
            return pd.DataFrame()
        
    def get_biomarker_values(self, subject_id):
        if "biomarker_values" in self.full_df:
            values_df = self.full_df["biomarker_values"]
            sessions=self.get_subject_session_ids(subject_id)
            self.biomarker_values = values_df[values_df["session_id"].isin(sessions["session_id"])].copy()
            return self.biomarker_values
        else:
            print("Error: 'biomarker_values' table not found in the database.")
            return pd.DataFrame()
    
    def get_biomarker_evolution(self, subject_id, biomarker_id):
        values_df = self.get_biomarker_values(subject_id)
        self.evolution_data = values_df[values_df["biomarker_id"] == biomarker_id].copy()
        return self.evolution_data
    
    def organize_evolution_data(self, subject_id):
        values_df = self.get_biomarker_values(subject_id)
        self.evolution_dict = {}
        for biomarker_id in values_df["biomarker_id"].unique():
            name_match = self.biomarkers_df[self.biomarkers_df["biomarker_id"] == biomarker_id]
            if not name_match.empty:
                biomarker_name = name_match["biomarker_name"].values[0]
                self.evolution_dict[biomarker_name] = self.get_biomarker_evolution(subject_id, biomarker_id)
        return self.evolution_dict



    def create_report_dict(self, subject_id):
        subject_info = self.get_subject_list()
        biomarker_values = self.organize_evolution_data(subject_id)
        raw_values = self.get_biomarker_values(subject_id)
        session_info = self.subject_sessions

        report_dict = {
            "subject_info": subject_info[subject_info["subject_id"] == subject_id],
            "biomarker_values": biomarker_values,
            "raw_values": raw_values,
            "session_info": session_info,
            "biomarker_names": self.biomarkers_df
        }
        return report_dict
    