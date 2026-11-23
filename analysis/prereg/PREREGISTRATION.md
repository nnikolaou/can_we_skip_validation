# Pre-registration: external validation on 18 unseen PMLB datasets

Frozen: 2026-10-29 01:17 UTC. No model had been trained on any of the datasets below when this file and the artefacts were written.

## Datasets (selection rule fixed in gm/data.py, EXTERNAL_NAMES)
agaricus_lepiota, analcatdata_authorship, ann_thyroid, banana, chess, credit_approval_australia, Hill_Valley_with_noise, krkopt, led24, letter, mfeat_fourier, monk2, parity5+5, texture, tic_tac_toe, tokyo1, vehicle, vowel

## Protocol
`python -m gm.run --collection external --mode full --families logreg,svm,knn,krr,tree,rf,gbm,mlp` with the same
configuration sampler, n_train = min(1000, n/2), test <= 5000. Artefacts below are applied unchanged.

## Frozen artefacts (SHA-256)
- `rule_cross-family.joblib`: `c9f9773c0d865eea5b96ed6d9a2d75537a8d6cc2e52edcc9c15dbcf5e0b6c6bc`
- `meta_cross-family.joblib`: `1baa1f1c96cfdfe48fc411efd60dd5af0867776d04485b436a444f7c03642cd5`
- `rule_logreg.joblib`: `2cd0c3105c309555e3d333b5e4fecf8ac1825a9046ae798d223123005bd37f43`
- `meta_logreg.joblib`: `8e1ed63cefc89e76b453d6422b989bccdbaee87bc7c369ed18f94aec5a364b64`
- `rule_svm.joblib`: `954a023610f38edbc62f91b62b4b814c218f61b21f01de9df26cca32264b9674`
- `meta_svm.joblib`: `af0ebb0671521566f9e3d5bf4baee60b7163e7294a8664d52262ecb10712ffc7`
- `rule_knn.joblib`: `21786d943f6c26daedb9b3fcddaac2fd4918ba2d9e632553e567abb1da0a9d7d`
- `meta_knn.joblib`: `0070edea8359f5cebec3f1e6e80a46e278d23bca4c1fbe3f16d96c5b714079f3`
- `rule_krr.joblib`: `ee4de3d0fdc873a0d78d7aa22e48687ee3ced3cad456836297187ef699f9f81e`
- `meta_krr.joblib`: `e3a494fc9eafe0d6e2f7f51321a390fc8681ce12a91ef87bb74cc5d40f78fb60`
- `rule_tree.joblib`: `838caa6a9edaaae954e9cdb445420a80c0ae711c8463477f728278f834e9358f`
- `meta_tree.joblib`: `6f6ed2689bd95e0827c7d060e3cc54fabef2aac3cac4122aa399469d593f40bd`
- `rule_rf.joblib`: `277307998153b64dfe0400d7515c9830d02f1a4862a21541698aac1defd00b91`
- `meta_rf.joblib`: `5473f0222ac8566081b5b0da48fc463df8da1bdddded64766a21b48187421a18`
- `rule_gbm.joblib`: `c0cbd07cc1fce05670b24922393bebac50bbb7342e4e56dc588ec58ad6910575`
- `meta_gbm.joblib`: `d2e3a8334a244f7339f1d55ae3e23f9495474458ead433ba0b56881f479113ae`
- `rule_mlp.joblib`: `15936bd1cc5a443c3f2aa48aa28aa4745639c4b195ccaad9c383f2749a4ad0f0`
- `meta_mlp.joblib`: `05a296533f4f0bd23f5fb45cbfe304b6a0e6872168375f9cbb897ae0a69efd8b`
- `detector.joblib`: `68561fe2ee80eb3f9963798d8833255ee50925691202e0e15c8ac5b089a96f1a`

## Hypotheses (internal leave-one-dataset-out estimates in brackets)
- H1. Cross-family: the printable 3-feature rule has higher mean rho than training error [0.68 vs 0.53].
- H2. Cross-family: the frozen LightGBM meta-model has higher mean rho than the best single generic measure, training NLL [0.77 vs 0.60].
- H3. 5-fold CV has higher mean rho than every generic training-data-only measure (Table 1, generic set), within and across families [within 0.81 vs <= 0.48].
- H4. Pure complexity measures (effective dof, random-label fit, parameter count) have negative mean rho within families [-0.25 to -0.51].
- H5. The validation-free detector separates gap-dominated tasks better than chance (AUROC > 0.5) [0.78], and complexity measures rank correctly more often in flagged than in unflagged tasks [43% vs 20%].
- H6. The hold-out share detector has AUROC > 0.8 [0.92].
- H7. Complexity measures rank correctly more often when the true gap-variance share exceeds one half [71% vs 10%].
- H8. Closed-form shortcuts approach CV: k-NN LOO and RF OOB are within 0.1 of CV's mean rho in their family [both within 0.05 internally].
Each hypothesis is tested by a one-sided Wilcoxon signed-rank test over tasks (H1-H4, H8: paired) or the stated statistic, alpha = 0.05.
