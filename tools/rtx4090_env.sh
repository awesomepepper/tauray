# Source from bash. All writable paths stay on the migration data disk.
STEREO_MIGRATION_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export STEREO_MIGRATION_ROOT
export CUDA_HOME=/usr/local/cuda-12.8
export PATH="$STEREO_MIGRATION_ROOT/environment/rtx4090/bin:$STEREO_MIGRATION_ROOT/environment/wrappers:$STEREO_MIGRATION_ROOT/environment/sysroot/usr/bin:$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$STEREO_MIGRATION_ROOT/environment/sysroot/usr/lib/x86_64-linux-gnu:$STEREO_MIGRATION_ROOT/environment/sysroot/lib/x86_64-linux-gnu:$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export TMPDIR="$STEREO_MIGRATION_ROOT/tmp"
export XDG_CACHE_HOME="$STEREO_MIGRATION_ROOT/cache"
export UV_CACHE_DIR="$STEREO_MIGRATION_ROOT/cache/uv"
export TORCHINDUCTOR_CACHE_DIR="$STEREO_MIGRATION_ROOT/cache/inductor"
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export SCF_CUDA_ARCH=89
export PYTHONPATH="$STEREO_MIGRATION_ROOT/repo/research/stereo_oidn${PYTHONPATH:+:$PYTHONPATH}"
export PKG_CONFIG_SYSROOT_DIR="$STEREO_MIGRATION_ROOT/environment/sysroot"
export PKG_CONFIG_LIBDIR="$STEREO_MIGRATION_ROOT/environment/sysroot/usr/lib/x86_64-linux-gnu/pkgconfig:$STEREO_MIGRATION_ROOT/environment/sysroot/usr/share/pkgconfig"
