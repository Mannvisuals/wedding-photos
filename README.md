# Manmeet & Inderpreet: Find Your Photos

Guests open the website, enter the access code, take a selfie, and see every photo
they're in across all the events (Engagement, Jaago, Mehandi, Wedding, Reception).

**Website:** https://mannvisuals.github.io/wedding-photos/

## How it works
- The photos stay in Google Drive. The website shows them straight from there.
- A one-time scan recorded a face "fingerprint" for every face in every photo.
- Face matching runs **on the guest's phone**. Selfies are never uploaded anywhere.
- All face data in this repo is **encrypted** with the access code. Without the code it's unreadable.
- Hosting is free (GitHub Pages), with no server to maintain or pay for.

## What's in this repo
| Folder | What it is |
|---|---|
| `site/` | The website (published to the `gh-pages` branch) |
| `site/data/` | Encrypted face index |
| `site/models/` | Face detection + recognition models that run in the browser |
| `indexer/` | Scripts that scan the Drive folder and build `site/data/` |

## Updating after new photos are added to Drive
```bash
cd indexer
pip install -r requirements.txt
python scan_drive.py <drive_folder_id> --db faces.db --relist
python build_site.py --db faces.db --out ../site --code <access code>
```
Then commit `site/` and publish it to the `gh-pages` branch.

## Tuning
In `build_site.py`, `--threshold` (default 0.48) and `--maybe` (default 0.37) controls how strict matching is.
Lower it to show more photos, raise it if guests see photos of other people.

Face models: [InsightFace](https://github.com/deepinsight/insightface) (non-commercial use).
