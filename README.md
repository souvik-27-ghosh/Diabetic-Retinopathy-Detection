# Retinal Fundus Image Analysis for Diabetic Retinopathy Detection

Image Processing project (Semester 7). Classical image-processing pipeline, no deep learning.

## Pipeline

| Step | Technique | Purpose |
|------|-----------|---------|
| 1. Pre-processing | FOV mask, green channel, CLAHE, median background (shade) correction | Enhance contrast, remove uneven illumination |
| 2. Optic disc | Brightest large blob (Gaussian blur + max) | Exclude from lesion detection |
| 3. Lesion detection | White top-hat (exudates); black-hat at two scales (microaneurysms, haemorrhages); shape filters (area, solidity, eccentricity, circularity) | Find bright and dark lesions, reject vessel fragments |
| 4. Vessel segmentation | Inpaint lesions, multi-scale Frangi vesselness, percentile threshold, small-object removal | Extract blood-vessel tree |
| 5. Severity indication | Rule-based score from lesion counts | Educational DR indication (Mild / Moderate / Severe) |
| 6. Evaluation | Sensitivity, specificity, accuracy, Dice vs DRIVE ground truth | Quantify vessel segmentation |

## Install

    pip install -r requirements.txt

## Run

    # 1. Demo on a built-in synthetic fundus image (no dataset needed)
    python dr_pipeline.py demo

    # 2. Analyse your own images (APTOS / Messidor): a file or a folder
    python dr_pipeline.py analyze --input path/to/images --out results

    # 3. Evaluate vessel segmentation on DRIVE
    python dr_pipeline.py evaluate --images DRIVE/test/images \
        --gt DRIVE/test/1st_manual --masks DRIVE/test/mask --out results_drive

DRIVE file names look like `01_test.tif` / `01_manual1.gif` / `01_test_mask.gif`; the script pairs them by the leading number.

## Datasets
- DRIVE (vessel ground truth, use for evaluation)
- APTOS 2019 (DR grades 0-4, use for lesion analysis and comparing the indication with labels)
- Messidor

## Limitations (mention in your report)
- Thresholds are heuristic; tune the percentiles per dataset.
- The optic disc is found as the brightest blob, which can fail on poor-quality images.
- Microaneurysm detection is the hardest part; real images need tuning.
- The severity rule is a simple demonstration, not a clinical grading.
- Educational use only. Not a medical device or a diagnosis.

## Ideas to extend
- Compare the severity indication with APTOS labels (confusion matrix, accuracy).
- Add a U-Net for vessels and compare it with Frangi.
- Add a small GUI (Streamlit or Tkinter).
