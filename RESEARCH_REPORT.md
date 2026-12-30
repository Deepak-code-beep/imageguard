# ImageGuard 4 | Detection results

## Final test after freezing the checkpoint

ImageGuard 4 made 714 correct binary predictions on 800 images (89.25%). The previous ImageGuard Single detector made 615 correct predictions (76.88%) on exactly the same decoded images. The difference was 99 correct predictions. The new detector caught 107 more generated images and flagged 8 more real images incorrectly. This is a result for this sample, not a guarantee on an individual upload.

| Test | Previous | ImageGuard 4 |
|---|---:|---:|
| OpenFake core, 400 files | 299/400 (74.75%) | 374/400 (93.50%) |
| OpenFake Reddit, 400 files | 316/400 (79.00%) | 340/400 (85.00%) |
| Real photos identified | 364/400 (91.00%) | 356/400 (89.00%) |
| AI images identified | 251/400 (62.75%) | 358/400 (89.50%) |
| All images | 615/800 (76.88%) | 714/800 (89.25%) |

This table uses a fixed 0.50 threshold and counts all 800 files. Each source contributed 200 images per class. The benchmark contains photographs, synthetic scenes, illustrations and generated video frames. The core synthetic examples include Z-Image Turbo, FLUX.2 Klein, GPT Image 1.5 and Midjourney 7. The online test uses dataset labels from photography and generation communities. These labels may contain errors.

The weights were frozen before the final test. The first eligible examples per class were taken in file order from the first core and Reddit test shards. Candidates matching the local inventory or the published adaptation inventory were screened out by file SHA-256 or a 64-bit perceptual hash within four bits. Local decoded pixel SHA-256 was also checked. This screen reduces duplication. It cannot guarantee that earlier foundation-model training never included a similar image. The final files were new to the local run. Their source families also appear in development. Scores are not an estimate for every generator, website or photo collection.

## What users actually see

The interface uses a confidence band. It only makes a definite call below 25% or above 75%. On the 800 final images it gave 672 definite answers (84% coverage), of which 634 were correct (94.35%). There were 38 definite errors and 128 inconclusive answers. Reporting only the accuracy on definite calls would omit 16% of the sample.

| Dataset label | Likely real | Inconclusive | Likely AI-generated |
|---|---:|---:|---:|
| Real | 315 | 64 | 21 |
| AI-generated | 17 | 64 | 319 |

On a crop of the picnic preview from the supplied screenshot, the previous model produced a 28.1% AI score. The new browser application produced 87.5% and labeled it Likely AI-generated. The original screenshot showed 5.5% for the original upload. The cropped preview has been resized and re-encoded, so this test cannot establish the new detector's score on the original file. The preview was excluded from training and benchmark totals.

## Development and limitations

The CPU workspace did not train a new vision transformer from scratch on 1–2 million files. The project uses transfer learning from Thermostatic's low-quality detector, derived from its frontier detector and the OwensLab Community Forensics ViT-S/16. The Community Forensics project describes a dataset of 2.7 million generated images from 4,803 models. This is the scale of the source research dataset. It is not an audited count of files seen by this particular checkpoint.

The local experiment froze the encoder and adapted the binary head with 2,791 training images (1,407 AI and 1,384 real) and 548 validation images. Training rows comprised 1,010 OpenFakeTiny, 574 FLUX/real, 526 Tiny GenImage, 468 SDXL/real and 213 Cash Bowman files. Some local training examples also appear in the inherited model's training inventory. The split audit records these. No other detector is loaded for predictions.

The objective regularizes the head toward its inherited weights. The first version adapted too strongly to local data. On 2,461 screened OpenFakeTiny development images, it achieved 80.54% accuracy and 74.29% AI recall. The final procedure limits the root-mean-square change in training logits to 0.35 and adjusts temperature without shifting the decision midpoint. Validation log loss selected the regularization strength. The resulting development accuracy was 84.64%, balanced accuracy 85.57%, AI recall 82.40% and real recall 88.74%. The 2,461 examples informed the design and are not the final holdout.

| Additional comparisons at 0.50 | Previous | ImageGuard 4 |
|---|---:|---:|
| All 2,374 historical images | 90.44% | 90.19% |
| Historical 400-image web subset | 77.00% | 73.25% |
| Historical 400-image matched SDXL subset | 93.50% | 98.75% |

The earlier detector still performs better on some sources. On the 400 web examples the new model caught 164 of 200 AI images, up from 152, but incorrectly flagged 71 real images, up from 44. The 2,355 historical files that passed the additional screening gave both models 2,131 correct predictions each. Compression, screenshots, unfamiliar generators, edits and image content can all affect predictions. A detector can learn dataset-specific clues. Treat results as a reason to check provenance, not grounds for an accusation.

## Evidence included

- results/final_holdout.csv and .json contain the final scores, confusion matrices and checkpoint digest. results/previous_holdout.csv and .json contain the prior model results for the same digests.
- results/manifest.csv records development and historical assignments. The files results/metrics.json, results/selection.json and results/predictions.csv cover the development run. In those files, external denotes the earlier OpenFakeTiny test, subsequently used for development.
- Class 0 means real. Class 1 means generated. Confusion matrices use true classes as rows and predicted classes as columns.
- The training code and README.md document inputs and reproduction. Model attribution is in models/NOTICE.txt. The packaged checkpoint contains one decision head. The prior detector and raw datasets are excluded.
