# ImageGuard 4

For the local Windows application, open START_IMAGEGUARD.md. The release is a single local detector. The weights and evaluation evidence are included. RESEARCH_REPORT.md describes the measurements and limits.

## How it works

A ViT-S/16 encoder with 12 transformer blocks extracts one 384-dimensional representation. A binary linear classifier produces an AI score. Its calibrated weights and bias are folded into a single checkpoint. RGB input uses EXIF orientation, bilinear resizing of the short edge to 440 pixels, a 384 × 384 center crop, and ImageNet channel normalization. File names and metadata claims about the image creator are not classifier inputs.

The app reports **Likely real** below 0.25, **Likely AI-generated** above 0.75, and **Inconclusive** between those boundaries. Nearly uniform inputs and files with a side below 96 pixels also return Inconclusive. Only still JPEG, PNG and WebP images up to 10 MiB and 32 megapixels are accepted. The score is a model signal, not a verified probability of origin. Edits confined to the edges may lie outside the crop. A photo, drawing, photo of a screen or AI-assisted edit can be misclassified.

The server binds to localhost. POST a file as multipart field `image` to `/api/predict`. GET `/api/release` exposes the release ID and the checkpoint digest. File uploads do not leave the local app. The saved report includes the original filename. The app has no automatic retraining or telemetry.

## Research reproduction

Use a separate copy of the application and a clean Python 3.12 research environment. Fitting replaces the checkpoint and evaluation files in that copy. Install the CPU build of PyTorch 2.6.0, then requirements-training.txt. PyArrow is only required for research. The desktop launcher uses a smaller environment. The raw datasets are not included. The project was developed for non-commercial academic evaluation. Review the original model and dataset terms before reuse.

Place these inputs **one level above** the project folder. File names in the code are relative to that parent folder.

- [Thermostatic model](https://huggingface.co/Thermostatic/community-forensics-low-quality-detector-2026-08/tree/6fca3e7f4365363ee5c0fdb1a17d73917d54413d) supplies model.safetensors and reproduction/manifests/combined_manifest_inventory.csv.gz. Save as low/model.safetensors and low/manifest.gz. See models/NOTICE.txt for the parent models and attribution.
- [Tiny GenImage](https://huggingface.co/datasets/TheKernel01/Tiny-GenImage) supplies the first train and validation shards. Save as tiny.parquet and validation.parquet.
- [Cash Bowman](https://www.kaggle.com/datasets/cashbowman/ai-generated-images-vs-real-images) supplies cashbowman.zip.
- [AI Detection Dataset v2](https://huggingface.co/datasets/Shanmuk4622/ai-detection-dataset-v2) supplies data/sdxl/sdxl-192230fd-00000.parquet through 00004. Save as sdxl/0.parquet through sdxl/4.parquet. Place real/real-70beac4d-00017.parquet and 00018 in that subfolder as real17.parquet and real18.parquet. From the parent folder run the supplied training/paired.py to create matched, sdtrain and reserve parquet files. Also from that folder run training/prepare_flux.py to download the FLUX and real image shards and build modern.parquet.
- [OpenFakeTiny](https://huggingface.co/datasets/ComplexDataLab/OpenFakeTiny/tree/9a7f5a7b37490f1b7d557c285eef52b09a90d0c2) supplies core/train shards 00000 and 00001, core/test and reddit/test. Save in bench/ as opentrain.parquet, opentrain2.parquet, open.parquet and reddit.parquet respectively. Check training/openfake_sha256.txt.
- [OpenFake](https://huggingface.co/datasets/ComplexDataLab/OpenFake/tree/d55c35d7425ae688a161c5026000352e0e91d331) supplies core/test-00000-of-00013.parquet and reddit/test-00000-of-00005.parquet. Save as bench/final_core.parquet and bench/final_reddit.parquet. The holdout uses only the first eligible examples from each shard. The complete files total about 10 GB. OpenFake is a Complex Data Lab research dataset. See the linked dataset card for the original authors, CC BY-NC 4.0 terms and additional source-specific restrictions.

From the application folder, use these commands with an empty cache directory.

```text
python -m training.features cashbowman sdtrain modern tiny reserve matched validation
python -m training.openfake open opentrain reddit opentrain2
python -m training.audit cashbowman open tiny modern matched reserve sdtrain validation reddit opentrain opentrain2
python -m training.fit
python -m training.holdout
python -m pytest tests -q
```

training/previous.csv fixes the previous split assignments. training/baseline.csv records the old detector's predictions for paired comparisons. Neither file supplies prediction features. Check hashes and row counts before comparing results. Different decoders and numerical libraries may produce small differences. Remove the derived cache in your research copy before changing inputs or preprocessing. The independent evaluation code verifies the saved checkpoint digest before scoring.
