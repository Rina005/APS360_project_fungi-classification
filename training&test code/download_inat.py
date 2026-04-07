"""
Download mushroom images from iNaturalist for external evaluation.

Uses the iNaturalist API to search for research-grade observations
with photos for each of the 210 species in our dataset.

Usage:
  python download_inat.py                      # default: 5 images per species
  python download_inat.py --per_species 10     # 10 images per species
  python download_inat.py --resume             # skip species already downloaded
"""

import argparse
import json
import os
import time
import urllib.request
import urllib.error
import csv
from pathlib import Path

import pandas as pd


API_BASE = 'https://api.inaturalist.org/v1'
HEADERS = {'User-Agent': 'MushroomProject/1.0 (academic research)'}


def get_species_list(train_csv):
    """Get sorted list of 210 species from training data."""
    df = pd.read_csv(train_csv)
    return sorted(df['species'].unique().tolist())


def search_taxon_id(species_name):
    """Search iNaturalist for the taxon ID of a species."""
    url = (f'{API_BASE}/taxa?q={urllib.parse.quote(species_name)}'
           f'&rank=species&per_page=5')
    req = urllib.request.Request(url, headers=HEADERS)
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            data = json.loads(resp.read().decode())
        for result in data.get('results', []):
            if result.get('name', '').lower() == species_name.lower():
                return result['id']
        # If exact match not found, return first result
        if data.get('results'):
            return data['results'][0]['id']
    except (urllib.error.URLError, json.JSONDecodeError, TimeoutError) as e:
        print(f"  Taxon search failed for {species_name}: {e}")
    return None


def search_observations(taxon_id, per_page=10):
    """Search for research-grade observations with photos."""
    url = (f'{API_BASE}/observations?taxon_id={taxon_id}'
           f'&quality_grade=research&photos=true'
           f'&per_page={per_page}&order=desc&order_by=votes')
    req = urllib.request.Request(url, headers=HEADERS)
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            data = json.loads(resp.read().decode())
        return data.get('results', [])
    except (urllib.error.URLError, json.JSONDecodeError, TimeoutError) as e:
        print(f"  Observation search failed for taxon {taxon_id}: {e}")
    return []


def download_image(url, filepath):
    """Download a single image."""
    req = urllib.request.Request(url, headers=HEADERS)
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            with open(filepath, 'wb') as f:
                f.write(resp.read())
        return True
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        print(f"  Download failed: {e}")
        return False


def download_species_images(species_name, taxon_id, output_dir, per_species=5):
    """Download images for one species."""
    species_dir = os.path.join(output_dir, species_name.replace(' ', '_'))
    os.makedirs(species_dir, exist_ok=True)

    # Check if already have enough images
    existing = [f for f in os.listdir(species_dir)
                if f.endswith(('.jpg', '.jpeg', '.png'))]
    if len(existing) >= per_species:
        return existing

    observations = search_observations(taxon_id, per_page=per_species * 2)
    downloaded = list(existing)

    for obs in observations:
        if len(downloaded) >= per_species:
            break

        photos = obs.get('photos', [])
        if not photos:
            continue

        photo = photos[0]
        # Get medium-sized image (500px wide)
        photo_url = photo.get('url', '')
        if not photo_url:
            continue
        # iNaturalist URL pattern: replace 'square' with 'medium'
        photo_url = photo_url.replace('/square.', '/medium.')

        obs_id = obs.get('id', 'unknown')
        filename = f"{obs_id}.jpg"

        if filename in downloaded:
            continue

        filepath = os.path.join(species_dir, filename)
        if download_image(photo_url, filepath):
            downloaded.append(filename)

    return downloaded


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--per_species', type=int, default=5,
                        help='Number of images per species (default: 5)')
    parser.add_argument('--resume', action='store_true',
                        help='Skip species that already have enough images')
    parser.add_argument('--output_dir', type=str, default='inat_eval_data',
                        help='Output directory for downloaded images')
    args = parser.parse_args()

    train_csv = 'FungiTastic/metadata/FungiTastic-Mini/FungiTastic-Mini-Train.csv'
    species_list = get_species_list(train_csv)
    print(f"Found {len(species_list)} species")
    print(f"Target: {args.per_species} images per species "
          f"(~{len(species_list) * args.per_species} total)")

    output_dir = args.output_dir
    os.makedirs(output_dir, exist_ok=True)

    # Track metadata for evaluation
    metadata_rows = []
    stats = {'success': 0, 'partial': 0, 'failed': 0, 'skipped': 0}

    import urllib.parse  # needed for URL encoding

    for i, species in enumerate(species_list):
        print(f"\n[{i+1}/{len(species_list)}] {species}")

        # Check if already done
        species_dir = os.path.join(output_dir, species.replace(' ', '_'))
        if args.resume and os.path.exists(species_dir):
            existing = [f for f in os.listdir(species_dir)
                        if f.endswith(('.jpg', '.jpeg', '.png'))]
            if len(existing) >= args.per_species:
                print(f"  Already have {len(existing)} images, skipping")
                for fname in existing:
                    metadata_rows.append({
                        'species': species,
                        'filename': f"{species.replace(' ', '_')}/{fname}",
                        'source': 'iNaturalist'
                    })
                stats['skipped'] += 1
                continue

        # Search for taxon ID
        taxon_id = search_taxon_id(species)
        if taxon_id is None:
            print(f"  Could not find taxon ID, skipping")
            stats['failed'] += 1
            continue

        print(f"  Taxon ID: {taxon_id}")

        # Download images
        downloaded = download_species_images(
            species, taxon_id, output_dir, args.per_species)

        print(f"  Downloaded: {len(downloaded)} images")

        for fname in downloaded:
            metadata_rows.append({
                'species': species,
                'filename': f"{species.replace(' ', '_')}/{fname}",
                'source': 'iNaturalist'
            })

        if len(downloaded) >= args.per_species:
            stats['success'] += 1
        elif len(downloaded) > 0:
            stats['partial'] += 1
        else:
            stats['failed'] += 1

        # Rate limiting: be polite to iNaturalist API
        time.sleep(1.0)

    # Save metadata CSV
    metadata_csv = os.path.join(output_dir, 'metadata.csv')
    with open(metadata_csv, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=['species', 'filename', 'source'])
        writer.writeheader()
        writer.writerows(metadata_rows)

    print(f"\n{'=' * 50}")
    print(f"Download complete!")
    print(f"  Success ({args.per_species} images): {stats['success']}")
    print(f"  Partial (< {args.per_species} images): {stats['partial']}")
    print(f"  Failed (0 images): {stats['failed']}")
    print(f"  Skipped (already done): {stats['skipped']}")
    print(f"  Total images: {len(metadata_rows)}")
    print(f"  Metadata saved to: {metadata_csv}")


if __name__ == '__main__':
    # Import here to avoid import error at top level
    import urllib.parse
    main()
