#!/bin/bash
# You just need to run this script for the first time when setting up the environment
# We will install the fairseq in editable mode, so we can modify its code
# without the need for reinstalling the whole library. We just need to restart the python kernel.
# Note: before running this script, you need to make sure you have activated the suitable python env.

wget https://github.com/facebookresearch/fairseq/archive/refs/heads/main.zip
unzip main.zip
rm main.zip

cd fairseq-main
pip install -e .  

pip install mosestokenizer
pip install sacremoses
pip install fastBPE 
