#!/bin/bash
# forced_logits_run.sh BIN OUT CHUNK   (env: S = work folder, M = model folder, engine settings)
: "${S:?work folder with orig/cal.eprof, runs/ and tf_text.txt}" "${M:?folder with the GGUF shards and adapters/}"
export LD_LIBRARY_PATH=/opt/rocm/lib TF_N=${TF_N:-160} TF_OUT=$S/runs/tf_$2.bin; cp $S/orig/cal.eprof $S/runs/tf.eprof
timeout 110 $1 --model "$M/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf" --lora "$M/adapters/NemoChonk-Nano-95B-A7B-Preview-hierophant-UD-Q4_K_XL.gguf" --lora-scale 1 --ctx 8192 --chunk $3 --gpus 1 --vram-reserve-gb 2.8 --promote 0 --cpu-threads 8 --expert-profile $S/runs/tf.eprof --mtp 0 --cuda-graph 0 --prompt "$(cat $S/tf_text.txt)" > $S/runs/tf_$2.log 2>&1; echo "$2 rc=$?"; grep -E "TF |moves|ERROR" $S/runs/tf_$2.log
