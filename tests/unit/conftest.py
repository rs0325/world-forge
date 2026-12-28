import os


# NumPy と SciPy の BLAS が CPU 数に応じて個別に作業領域を確保するため、単体テストでは直列を既定とする。
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
