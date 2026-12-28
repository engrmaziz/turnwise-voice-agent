CREATE TABLE IF NOT EXISTS patients (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    phone TEXT,
    dob TEXT
);

CREATE INDEX IF NOT EXISTS patients_phone ON patients(phone);

CREATE TABLE IF NOT EXISTS doctors (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS slots (
    id TEXT PRIMARY KEY,
    doctor_id TEXT NOT NULL,
    start_iso TEXT NOT NULL,
    version INTEGER NOT NULL DEFAULT 1,
    taken INTEGER NOT NULL DEFAULT 0,
    UNIQUE (doctor_id, start_iso),
    FOREIGN KEY (doctor_id) REFERENCES doctors(id)
);

CREATE TABLE IF NOT EXISTS appointments (
    id TEXT PRIMARY KEY,
    patient_id TEXT NOT NULL,
    doctor_id TEXT NOT NULL,
    start_iso TEXT NOT NULL,
    status TEXT NOT NULL,
    slots_json TEXT NOT NULL,
    FOREIGN KEY (patient_id) REFERENCES patients(id),
    FOREIGN KEY (doctor_id) REFERENCES doctors(id)
);

CREATE INDEX IF NOT EXISTS appointments_patient ON appointments(patient_id, status);

CREATE TABLE IF NOT EXISTS idempotency (
    key TEXT PRIMARY KEY,
    appointment_id TEXT NOT NULL,
    FOREIGN KEY (appointment_id) REFERENCES appointments(id)
);

CREATE TABLE IF NOT EXISTS handoffs (
    call_id TEXT PRIMARY KEY,
    created_iso TEXT NOT NULL,
    reason TEXT NOT NULL,
    urgent INTEGER NOT NULL DEFAULT 0,
    patient_name TEXT NOT NULL DEFAULT '',
    phone TEXT NOT NULL DEFAULT '',
    request TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT 'open'
);
