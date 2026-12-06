CGF frozen generalization analysis
Source: nine generalization CSV files, seeds 42, 43, 44.
CGF = V1; CGF_Rank = V2. Metrics in exported tables are percent; paired differences are percentage points.
Standard deviations are sample SD across training seeds. Macro average weights datasets equally before seed aggregation.
ROC figures use ID as positive and average interpolated TPR across seeds; legend AUROC is the mean of original per-seed AUROC.
FPR95 in original CSV uses the linear 5th percentile of ID test scores and accepts scores >= threshold.
Histograms average per-seed normalized bin probabilities. DTD is the additional dataset; CIFAR-100 and SVHN are exploratory.
Figures are PDF vectors and 300 dpi PNG. No inference latency measurements are available.
