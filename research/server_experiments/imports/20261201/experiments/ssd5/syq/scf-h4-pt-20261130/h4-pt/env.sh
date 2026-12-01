source /ssd7/syq/stereo-oidn-migration/repo/tools/rtx4090_env.sh
export TMPDIR=/ssd5/syq/scf-h4-pt-20261130/h4-pt/tmp XDG_CACHE_HOME=/ssd5/syq/scf-h4-pt-20261130/h4-pt/cache
export TORCHINDUCTOR_CACHE_DIR="$XDG_CACHE_HOME/inductor" UV_CACHE_DIR="$XDG_CACHE_HOME/uv" TORCH_EXTENSIONS_DIR="$XDG_CACHE_HOME/torch_extensions"
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=GPU-2c07fc8f-ecde-59a7-2990-8a4848f10491,GPU-0d08d9a0-26aa-35c8-9ab3-3464a45a8633
