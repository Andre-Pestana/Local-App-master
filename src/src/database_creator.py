import sqlite3

# Connect to create the database
conn = sqlite3.connect('biomarkers.db')
cursor = conn.cursor()

# Enable foreign key constraints (SQLite)
cursor.execute('PRAGMA foreign_keys = ON;')

# Create subjects table
cursor.execute('''
    CREATE TABLE IF NOT EXISTS subjects (
        subject_id INTEGER PRIMARY KEY,
        name TEXT
    )
''')

# Create sessions table
cursor.execute('''
    CREATE TABLE IF NOT EXISTS sessions (
        session_id INTEGER PRIMARY KEY AUTOINCREMENT,
        subject_id INTEGER,
        subject_session_nr INTEGER, 
        date TEXT,
        session_duration TEXT,
        FOREIGN KEY (subject_id) REFERENCES subjects(subject_id)
    )
''')

# Create modalities (e.g., video vs audio) table
cursor.execute('''
    CREATE TABLE IF NOT EXISTS modalities (
        modality_id INTEGER PRIMARY KEY AUTOINCREMENT,
        modality_name TEXT UNIQUE
    )
''')

# Create modules table
cursor.execute("""
CREATE TABLE IF NOT EXISTS modules (
    module_id INTEGER PRIMARY KEY AUTOINCREMENT,
    module_name TEXT NOT NULL UNIQUE,
    modality_id INTEGER NOT NULL, 
    FOREIGN KEY (modality_id) REFERENCES modalities(modality_id) 
)
""")

# Create biomarkers table
cursor.execute("""
CREATE TABLE biomarkers (
    module_id INTEGER,
    biomarker_id INTEGER PRIMARY KEY AUTOINCREMENT,
    biomarker_name TEXT NOT NULL UNIQUE, 
    FOREIGN KEY (module_id) REFERENCES modules(module_id)
);
""")

# Create biomarker_values table
cursor.execute('''
    CREATE TABLE IF NOT EXISTS biomarker_values (
        session_id INTEGER,
        biomarker_id INTEGER,
        mean_value REAL,
        sd_value REAL,
        min_value REAL,
        max_value REAL,
        FOREIGN KEY (session_id) REFERENCES sessions(session_id),
        FOREIGN KEY (biomarker_id) REFERENCES biomarkers(biomarker_id)
    )
''')

conn.commit()
conn.close()
