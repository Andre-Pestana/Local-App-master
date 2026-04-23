import sqlite3 
from datetime import datetime
from utils import round_feature
from config import logger_process

def save_session(db_path: str, subject_data: dict, session_duration: str, all_features_data: dict):
    """
    Save session data to the database.

    Parameters:
        db_path (str)            : Local path to the SQLite database.
        subject_data (dict)      : Dictionary containing subject data.
        duration (str)           : Duration of the session in the 'HH:MM:SS' format.
        all_features_data (dict) : Dictionary containing feature data.
    """

    logger_process.debug("Saving session data to database...")
    conn = None
    try:
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        cursor.execute('PRAGMA foreign_keys = ON;')

        subject_id = subject_data.get('subject_id')

        # 1. Calculate the session number
        cursor.execute("SELECT COUNT(*) FROM sessions WHERE subject_id = ?", (subject_id,))
        count_result = cursor.fetchone()
        existing_sessions_for_subject = count_result[0] if count_result else 0
        new_session_number = existing_sessions_for_subject + 1

        # 2. Create a new session entry 
        session_date = datetime.now().isoformat()
        cursor.execute("""
                        INSERT INTO sessions (subject_id, subject_session_nr, date, session_duration) 
                        VALUES (?, ?, ?, ?)
                        """, (subject_id,new_session_number,session_date, session_duration))
        current_session_id = cursor.lastrowid  # Get the global session_id

        # 3. Save biomarkers to the database
        for biomarker_name, value in all_features_data.items():
            # Get the biomarker_id assumming the biomarker_name is unique per module
            cursor.execute("SELECT biomarker_id FROM biomarkers WHERE biomarker_name = ?",
                            (biomarker_name,))
            biomarker_id = cursor.fetchone()[0]

            # Get the mean, min, and max values
            mean_val  = str(round_feature(value.get('mean', 'NA'), 2))
            sd_val    = str(round_feature(value.get('sd', 'NA'), 2))
            min_val   = str(round_feature(value.get('min', 'NA'), 2))
            max_val   = str(round_feature(value.get('max', 'NA'), 2))
            total_val = str(round_feature(value.get('total', 'NA'), 2))
            if mean_val is not None:
                cursor.execute("""
                    INSERT INTO biomarker_values (session_id, biomarker_id, mean_value, sd_value, min_value, max_value, total_value)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                """, (current_session_id, biomarker_id, mean_val, sd_val, min_val, max_val, total_val))
        
        conn.commit()
        logger_process.debug("Session data saved successfully to database.")

    except sqlite3.Error as e:
        logger_process.error(f"Database error during session save: {e}")
        if conn:
            conn.rollback()
    except Exception as e:
        logger_process.error(f"An unexpected error occurred during database save: {e}")
        if conn:
            conn.rollback()
    finally:
        if conn:
            conn.close()

