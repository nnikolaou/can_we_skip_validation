#!/bin/bash
# Downloads the external datasets into data/ (scikit-learn built-ins need no download).
set -e; mkdir -p data; cd data
FM=https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion
curl -sL -o fm_train_x.gz $FM/train-images-idx3-ubyte.gz
curl -sL -o fm_train_y.gz $FM/train-labels-idx1-ubyte.gz
B=https://raw.githubusercontent.com/jbrownlee/Datasets/master
for f in pima-indians-diabetes.data.csv sonar.csv ionosphere.csv winequality-white.csv abalone.csv; do curl -sL -o $f $B/$f; done
echo "data ready"
