-- CHECK LAST SESSION
SELECT s.*
FROM  sessions s 
LEFT JOIN subjects sub on s.subject_id = sub.subject_id
WHERE sub.name = 'Susana Medeiros'

-- SEE SUBJECT DATA FROM SESSION
SELECT sub.name, s.date, m.module_name, b.biomarker_name, bv.mean_value, bv.sd_value, bv.min_value, bv.max_value, bv.total_value
FROM subjects sub
LEFT JOIN sessions s on s.subject_id = sub.subject_id
LEFT JOIN biomarker_values bv on bv.session_id = s.session_id
LEFT JOIN biomarkers b on b.biomarker_id = bv.biomarker_id
LEFT JOIN modules m on b.module_id = m.module_id
WHERE s.session_id = (SELECT max(session_id) FROM  sessions)
AND m.module_name = "BLINK_ANALYSIS"

-- SEE MEAN VALUES FROM SESSION
SELECT b.biomarker_name, bv.mean_value
FROM biomarker_values bv
JOIN biomarkers b ON bv.biomarker_id = b.biomarker_id
WHERE bv.session_id = "33"