#!/usr/bin/env bash

benchmark="build/attention_benchmark"

nsys profile \
  --force-overwrite=true \
  --trace=cuda,nvtx \
  --output=build/attention_benchmark_nsys \
  "$benchmark"
