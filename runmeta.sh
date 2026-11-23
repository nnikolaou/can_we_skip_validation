cd "$(dirname "$0")"
(for p in mlp logreg knn rf shared; do python3 -m gm.metamodel $p > meta_$p.log 2>&1; done) &
(for p in svm krr tree gbm cross; do python3 -m gm.metamodel $p > meta_$p.log 2>&1; done) &
wait
