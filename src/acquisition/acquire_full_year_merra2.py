"""
Acquires full-year 2023 authentic NASA MERRA-2 reanalysis spatial subsets for Delhi NCT.
Coverage: 365 calendar days (2023-01-01 to 2023-12-31).
Resolution: 24 hourly timesteps per day, 3x3 spatial grid.
Storage footprint: ~23 KB per day (~8.4 MB total for entire year).
"""

import sys
import time
import hashlib
import concurrent.futures
from pathlib import Path
from datetime import datetime, timedelta

sys.path.append(str(Path(__file__).resolve().parent.parent))
from acquisition.acquire_authentic_merra2 import acquire_merra2_date, get_earthdata_session
from config import AUTHENTIC_MERRA2_DIR

def run_full_year_merra2():
    AUTHENTIC_MERRA2_DIR.mkdir(parents=True, exist_ok=True)
    session = get_earthdata_session()

    # Generate all 365 dates of 2023
    all_dates = []
    dt = datetime(2023, 1, 1)
    while dt <= datetime(2023, 12, 31):
        all_dates.append(dt.strftime("%Y%m%d"))
        dt += timedelta(days=1)

    # Check already acquired dates
    existing = set()
    for f in AUTHENTIC_MERRA2_DIR.glob("MERRA2_delhi_authentic_*.nc"):
        d = f.stem.split("_")[-1]
        if len(d) == 8 and f.stat().st_size > 1000:
            existing.add(d)

    missing = [d for d in all_dates if d not in existing]
    print(f"Total 2023 dates: {len(all_dates)}")
    print(f"Already acquired: {len(existing)}")
    print(f"Dates to acquire: {len(missing)}")

    if not missing:
        print("All 365 dates of MERRA-2 are already acquired!")
        return

    def fetch_worker(d_str):
        try:
            nc_path, status = acquire_merra2_date(d_str, session, AUTHENTIC_MERRA2_DIR)
            return d_str, status, nc_path.stat().st_size, None
        except Exception as e:
            return d_str, "ERROR", 0, str(e)

    # Concurrently acquire missing dates using 4 workers
    completed = len(existing)
    start_time = time.time()
    
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
        future_to_date = {executor.submit(fetch_worker, d): d for d in missing}
        for future in concurrent.futures.as_completed(future_to_date):
            d_str, status, size, err = future.result()
            completed += 1
            if err:
                print(f"[{completed}/{len(all_dates)}] {d_str} FAILED: {err}")
            else:
                if completed % 25 == 0 or completed == len(all_dates):
                    elapsed = time.time() - start_time
                    print(f"[{completed}/{len(all_dates)}] Date {d_str} ({status}) | Elapsed: {elapsed:.1f}s")

    # Final count check
    final_files = list(AUTHENTIC_MERRA2_DIR.glob("MERRA2_delhi_authentic_*.nc"))
    total_bytes = sum(f.stat().st_size for f in final_files)
    print(f"\nMERRA-2 Acquisition Finished: {len(final_files)}/365 daily files present.")
    print(f"Total storage consumed: {total_bytes / 1024 / 1024:.2f} MB.")

if __name__ == "__main__":
    run_full_year_merra2()
