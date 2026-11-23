cd "$(dirname "$0")"
python3 -m gm.run --collection noise --mode old --families logreg,svm,knn,krr,tree,rf,gbm,mlp --shard 0/2 --out results_noise
python3 -m gm.run --collection fixedloss --mode old --families mlp_fixedloss --shard 0/2 --out results_fixedloss
echo "HELPER DONE"
