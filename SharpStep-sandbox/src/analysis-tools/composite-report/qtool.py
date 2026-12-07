import ctypes, sys
lib=ctypes.CDLL('libqpdf.so.29')
args=[b'qpdf',*(a.encode() for a in sys.argv[1:]),None]
argv=(ctypes.c_char_p *len(args))(*args)
lib.qpdfjob_run_from_argv.argtypes=[ctypes.POINTER(ctypes.c_char_p)]
sys.exit(lib.qpdfjob_run_from_argv(argv))
