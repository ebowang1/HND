import os
import sys
from importlib.metadata import distributions

import setuptools
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

current_dir = os.path.dirname(os.path.realpath(__file__))


def find_nccl_root() -> str:
    """
    Locate the NCCL installation. Environment variables win; otherwise fall back to the
    `nvidia-nccl-*` wheel installed in the current Python environment.

    NOTE: GIN requires NCCL >= 2.30. Distro packages are often older (e.g. 2.28in
    /usr/include), so point HND_NCCL_ROOT_DIR at the right tree explicitly. On TCCL-based
    images that is usually /usr/local/tccl.
    """
    for env_name in ('HND_NCCL_ROOT_DIR', 'EP_NCCL_ROOT_DIR', 'NCCL_DIR'):
        if env_name in os.environ:
            return os.environ[env_name]

    path_priority = {p: i for i, p in enumerate(sys.path)}
    best, best_priority = None, len(sys.path)
    for dist in distributions():
        name = (dist.metadata['Name'] or '').lower()
        if 'nvidia-nccl' not in name and 'nvidia_nccl' not in name:
            continue
        priority = path_priority.get(str(dist._path.parent), len(sys.path))
        if priority > best_priority:
            continue
        for f in (dist.files or []):
            if 'libnccl.so' in str(f):
                lib_dir = os.path.dirname(str(f.locate()))
                best = os.path.dirname(lib_dir) if os.path.basename(lib_dir) == 'lib' else lib_dir
                best_priority = priority
                break

    assert best is not None, (
        'Cannot find NCCL. Install it with `pip install "nvidia-nccl-cu13>=2.30.4" --no-deps`, '
        'set HND_NCCL_ROOT_DIR, or disable the GIN backend with HND_ENABLE_GIN=0.')
    return best


if __name__ == '__main__':
    # Two independent backends. Theibverbs one has no NCCL dependency at all, so it stays
    # buildable on systems whose NCCL predates GIN.
    enable_gin = int(os.getenv('HND_ENABLE_GIN', '1'))
    enable_ib = int(os.getenv('HND_ENABLE_IB', '1'))
    assert enable_gin or enable_ib, 'at least one backend must be enabled'

    # H20 is SM90
    os.environ['TORCH_CUDA_ARCH_LIST'] = os.getenv('TORCH_CUDA_ARCH_LIST', '9.0')

    cxx_flags = ['-O3', '-Wno-deprecated-declarations', '-Wno-unused-variable',
                 '-Wno-sign-compare', '-Wno-reorder', '-Wno-attributes']
    nvcc_flags = ['-O3', '-Xcompiler', '-O3', '--extended-lambda', '--diag-suppress=128,2417']
    if int(os.getenv('HND_USE_RDC', '0')):
        nvcc_flags.append('-rdc=true')

    sources = ['csrc/python_api.cpp', 'csrc/hnd/baseline.cu']
    include_dirs = [f'{current_dir}/csrc', '/usr/local/cuda/include/cccl']
    library_dirs = []
    extra_link_args = ['-lcuda']
    define_macros = []
    nccl_root_dir = None

    if enable_gin:
        nccl_root_dir = find_nccl_root()
        sources += ['csrc/hnd/context.cu', 'csrc/hnd/gather.cu']
        include_dirs.append(f'{nccl_root_dir}/include')
        library_dirs.append(f'{nccl_root_dir}/lib')
        extra_link_args += ['-l:libnccl.so', f'-Wl,-rpath,{nccl_root_dir}/lib']
        define_macros.append(('HND_ENABLE_GIN', '1'))

    if enable_ib:
        sources += ['csrc/hnd_ib/ib_loopback.cpp',
                    'csrc/hnd_ib/gpu_qp.cpp',
                    'csrc/hnd_ib/gpu_gather.cu']
        # Link against the soname: many images ship libibverbs.so.1 / libmlx5.so.1 without
        # the development .so symlink. libmlx5 is needed for mlx5dv_init_obj, which exposes
        # the doorbell path used by the GPU-initiated backend.
        extra_link_args += ['-l:libibverbs.so.1', '-l:libmlx5.so.1']
        define_macros.append(('HND_ENABLE_IB', '1'))

    print('HND build summary:')
    print(f' > GIN backend: {"on" if enable_gin else "off"}')
    print(f' > IB  backend: {"on" if enable_ib else "off"}')
    print(f' > Sources: {sources}')
    print(f' > Includes: {include_dirs}')
    print(f' > NCCL path: {nccl_root_dir}')
    print(f' > Arch list: {os.environ["TORCH_CUDA_ARCH_LIST"]}')
    print()

    setuptools.setup(
        name='hnd',
        version='0.2.0',
        packages=setuptools.find_packages(include=['hnd', 'hnd.*']),
        ext_modules=[
            CUDAExtension(name='hnd._C',
                          include_dirs=include_dirs,
                          library_dirs=library_dirs,
                          sources=sources,
                          define_macros=define_macros,
                          extra_compile_args={'cxx': cxx_flags, 'nvcc': nvcc_flags},
                          extra_link_args=extra_link_args)
        ],
        cmdclass={'build_ext': BuildExtension},
    )
