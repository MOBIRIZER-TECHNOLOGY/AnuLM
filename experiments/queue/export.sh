#!/usr/bin/env bash
# Phone file of one adapter, with the check that it answers as the PC model does. Uploads nothing.
#   bash experiments/queue/export.sh v25
cd "$(dirname "$0")/../.." || exit 1
m=$1; X=${ANULM_EXPORT_PY:-C:/Users/mobirizer/.venvs/et151/Scripts/python.exe}; O=mobile/out/anulm_omni_onefile_$m.pte; A=ckpt_agent_multistep_$m.pt
export ANULM_EXPORT_SRC=ckpt_omni_tools.pt CUDA_VISIBLE_DEVICES=-1
$X mobile/speech/export_omni.py --adapter $A --out $O && $X mobile/speech/export_omni.py --adapter $A --out $O --parity && { sha256sum $O; echo "EXPORT DONE"; } > logs/queue/$m.export.txt
