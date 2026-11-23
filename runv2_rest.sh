cd "$(dirname "$0")"
python3 -m gm.run --collection noise --mode old --families logreg,svm,knn,krr,tree,rf,gbm,mlp --out results_noise
python3 -m gm.run --collection fixedloss --mode old --families mlp_fixedloss --out results_fixedloss
echo "REST DONE"
