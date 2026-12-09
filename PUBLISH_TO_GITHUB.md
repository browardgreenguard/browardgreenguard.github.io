# Updating the Broward Green Guard website

The website is the GitHub repo https://github.com/browardgreenguard/browardgreenguard.github.io
(in the free `browardgreenguard` organization), published with GitHub Pages at:

    https://browardgreenguard.github.io/

Check a plant from a phone: https://browardgreenguard.github.io/identify.html

The site's files sit at the top level of the repo (not in a `docs` folder): `index.html`,
`identify.html`, `identify.js`, `app.js`, `style.css`, `species.json`, `results.json`,
`plant_model.json` and `plant_model_1.bin`, `_2.bin`, `_3.bin`. On this computer they are kept in `docs/`.

## Upload changed files (in the browser, no git needed)

1. Sign in to GitHub with an account that belongs to the browardgreenguard organization and open the repo.
2. Click **Add file > Upload files**.
3. Drag the changed files onto the page (the files themselves, not a folder). Files with the
   same name replace the old ones. Each file must be under 25 MB.
4. Type a short message and click **Commit changes**. The site updates in 2-3 minutes.

## After retraining

1. `python train.py ... --site` writes `docs/results.json`.
2. `python export_onnx.py` converts the model for the website and writes `docs/plant_model.json`
   and `docs/plant_model_*.bin`.
3. Upload `results.json`, `plant_model.json` and all the `plant_model_*.bin` files.
   Phones download the new model automatically on their next visit.

## GitHub Pages settings (only needed once)

Repo **Settings > Pages**: Source **Deploy from a branch**, branch **main**, folder **/ (root)**, **Save**.
Because the repo is named `browardgreenguard.github.io`, the site is served at the bare address with no path.
