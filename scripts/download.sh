#!/bin/sh
# Fetch RAGTruth at a pinned commit. The data is not redistributed in this repository.
set -eu
dir=data/ragtruth
[ -d "$dir" ] || git clone -q https://github.com/ParticleMedia/RAGTruth.git "$dir"
git -C "$dir" checkout -q c103204b9ce28d6bbad859304bf30de72b8ed8fe
(cd "$dir" && shasum -a 256 -c ../../scripts/checksums.txt)
