#!/usr/bin/env python3
"""
Create snapshots for new HRRR files in the cache directory.
This allows adding new data without deleting existing processed snapshots.
"""

import sqlite3
import re
import sys
import os
from pathlib import Path
from datetime import datetime

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import paths
from core.hrrr_files import training_files

DB_PATH = paths.DB_PATH

def get_date_from_filename(filename):
    """Extract YYYY-MM-DD from HRRR filename like 'hrrr_20260127_12z_f04-15.nc'"""
    match = re.search(r'hrrr_(\d{8})_', filename)
    if match:
        date_str = match.group(1)
        return f"{date_str[:4]}-{date_str[4:6]}-{date_str[6:]}"
    return None

def create_snapshots_from_hrrr():
    """Create snapshots for HRRR files that don't exist in database yet."""

    # Connect to database
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    # Ensure snapshots table exists
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS snapshots (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            snapshot_date TEXT NOT NULL UNIQUE,
            hrrr_filename TEXT,
            is_processed INTEGER DEFAULT 0,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    ''')

    # Get existing snapshot dates
    cursor.execute("SELECT snapshot_date FROM snapshots")
    existing_dates = {row[0] for row in cursor.fetchall()}

    # Scan HRRR cache directory
    hrrr_dir = paths.CACHE_HRRR_DIR
    if not hrrr_dir.exists():
        print("❌ HRRR cache directory not found")
        conn.close()
        return

    # One snapshot per DATE, and always the same kind of file (12z f04-15). A day can also have the server's 09z f05-18
    # file or a reference grid in the cache; making a snapshot per FILE used to crash on the table's one-per-date rule.
    chosen, ignored = training_files(hrrr_dir)
    if ignored:
        print(f"ℹ️  Ignoring {len(ignored)} HRRR file(s) that are not the 12z f04-15 training files "
              f"(other runs / lead ranges / reference grids), e.g. {ignored[0]}")
    new_snapshots = [(date_str, path.name) for date_str, path in sorted(chosen.items()) if date_str not in existing_dates]

    if not new_snapshots:
        print("✅ No new HRRR files found to create snapshots for")
        conn.close()
        return

    # Insert new snapshots
    cursor.executemany(
        "INSERT INTO snapshots (snapshot_date, hrrr_filename) VALUES (?, ?)",
        new_snapshots
    )

    conn.commit()
    conn.close()

    print(f"✅ Created {len(new_snapshots)} new snapshots:")
    for date_str, filename in new_snapshots:
        print(f"   - {date_str}: {filename}")

if __name__ == "__main__":
    create_snapshots_from_hrrr()