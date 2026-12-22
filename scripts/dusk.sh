#!/usr/bin/env bash
# A private ComfyUI instance for the Dusk workflow on the GB10.
set -euo pipefail
cd "$(dirname "$0")/.."
root="$PWD/.dusk"
comfy="$root/ComfyUI"
revision=3c786618c44d24ee483cc5a5ca9f943e10a8ee3a

if [[ ! -d "$comfy/.git" ]]; then
  git init "$comfy"
  git -C "$comfy" remote add origin https://github.com/Comfy-Org/ComfyUI.git
fi
if ! git -C "$comfy" rev-parse --verify HEAD >/dev/null 2>&1; then
  git -C "$comfy" fetch --depth=1 origin "$revision"
  git -C "$comfy" checkout --detach FETCH_HEAD
fi

if [[ ! -f "$root/installed-$revision" ]]; then
  (
    cd "$comfy"
    [[ -d .venv ]] || uv venv --python 3.13
    uv pip install torch==2.12.0 torchvision==0.27.0 --index https://download.pytorch.org/whl/cu130
    uv pip install -r requirements.txt
  )
  uv run --no-project --with huggingface-hub hf download Comfy-Org/Wan-2.2 \
    split_files/diffusion_models/wan2.2_ti2v_5B_fp16.safetensors \
    split_files/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors \
    split_files/vae/wan2.2_vae.safetensors --local-dir "$root/wan" \
    --revision 5df3a4a3ed0628002308022198249dbbbd045d09 --max-workers 3
  for model in "$root"/wan/split_files/*/*.safetensors; do
    ln -sf "$model" "$comfy/models/${model#*/split_files/}"
  done
  touch "$root/installed-$revision"
fi

mkdir -p "$comfy/user/default/workflows"
workflow="$comfy/user/default/workflows/dusk.json"
cp src/assets/dusk/field.png "$comfy/input/dusk.png"
if [[ -f "$root/field.jpg" ]]; then
  cp "$root/field.jpg" "$comfy/input/dusk.jpg"
  cp --update=none scripts/dusk.json "$workflow"
elif [[ ! -f "$workflow" ]]; then
  sed 's/"dusk.jpg"/"dusk.png"/' scripts/dusk.json > "$workflow"
fi
cd "$comfy"
exec uv run --no-project --python .venv/bin/python python main.py \
  --listen 127.0.0.1 --offline --output-directory "$root/output" --disable-dynamic-vram
