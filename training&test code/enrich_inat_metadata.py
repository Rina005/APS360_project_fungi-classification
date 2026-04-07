"""
Enrich iNaturalist metadata.csv with month info from observation IDs.
Queries the iNaturalist API in batches to get observed_on dates.

Usage:
  python enrich_inat_metadata.py
"""

import csv
import json
import os
import time
import urllib.request
import urllib.error

API_BASE = 'https://api.inaturalist.org/v1'
HEADERS = {'User-Agent': 'MushroomProject/1.0 (academic research)'}


def get_observations_batch(obs_ids):
    """Fetch observation details for a batch of IDs."""
    ids_str = ','.join(str(i) for i in obs_ids)
    url = f'{API_BASE}/observations/{ids_str}'
    req = urllib.request.Request(url, headers=HEADERS)
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read().decode())
        return data.get('results', [])
    except (urllib.error.URLError, json.JSONDecodeError, TimeoutError) as e:
        print(f"  Batch fetch failed: {e}")
        return []


def main():
    inat_dir = 'inat_eval_data'
    input_csv = os.path.join(inat_dir, 'metadata.csv')
    output_csv = os.path.join(inat_dir, 'metadata_enriched.csv')

    # Read existing metadata
    rows = []
    with open(input_csv, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)

    print(f"Loaded {len(rows)} entries from metadata.csv")

    # Extract observation IDs from filenames (format: species_name/obs_id.jpg)
    for row in rows:
        fname = os.path.basename(row['filename'])
        obs_id = fname.replace('.jpg', '').replace('.jpeg', '').replace('.png', '')
        try:
            row['obs_id'] = int(obs_id)
        except ValueError:
            row['obs_id'] = None
            row['month'] = ''

    # Fetch month info in batches
    valid_rows = [r for r in rows if r['obs_id'] is not None]
    batch_size = 30  # iNaturalist allows up to 200 IDs per request
    obs_month_map = {}

    print(f"Fetching month info for {len(valid_rows)} observations...")
    for i in range(0, len(valid_rows), batch_size):
        batch = valid_rows[i:i+batch_size]
        obs_ids = [r['obs_id'] for r in batch]
        print(f"  Batch {i//batch_size + 1}/{(len(valid_rows)-1)//batch_size + 1} "
              f"({len(obs_ids)} IDs)")

        results = get_observations_batch(obs_ids)
        for obs in results:
            obs_id = obs.get('id')
            observed_on = obs.get('observed_on_details', {})
            month = observed_on.get('month')
            if obs_id and month:
                obs_month_map[obs_id] = month

        time.sleep(1.0)  # rate limit

    # Fill in month data
    found = 0
    for row in rows:
        obs_id = row.get('obs_id')
        if obs_id and obs_id in obs_month_map:
            row['month'] = obs_month_map[obs_id]
            found += 1
        else:
            row['month'] = ''

    print(f"\nMonth info found for {found}/{len(rows)} observations")

    # Write enriched CSV
    with open(output_csv, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f,
                                fieldnames=['species', 'filename', 'source', 'month'])
        writer.writeheader()
        for row in rows:
            writer.writerow({
                'species': row['species'],
                'filename': row['filename'],
                'source': row['source'],
                'month': row['month'],
            })

    print(f"Saved to {output_csv}")


if __name__ == '__main__':
    main()
